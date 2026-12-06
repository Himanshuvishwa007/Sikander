"""
Market Data Engine — Event Normalization, Sequence Validation & Local L2 Order Book.
Implements Binance USDT-M Futures depth sync protocol:
  1. Buffer depth diffs until REST snapshot (`lastUpdateId`) is loaded.
  2. Drop diffs where finalUpdateId (u) < lastUpdateId.
  3. First bridged diff must satisfy U <= lastUpdateId <= u (or strict continuity).
  4. Validate continuous pu == prev_u on every subsequent diff; trigger automatic resync on gap.
"""

import logging
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any, Union

log = logging.getLogger("Sikander.OrderBook")


@dataclass(frozen=True)
class TradeEvent:
    symbol: str
    timestamp_ms: int
    trade_id: int
    price: float
    qty: float
    is_buyer_maker: bool   # True -> seller-initiated aggressive sell; False -> buyer-initiated aggressive buy

    @property
    def side(self) -> str:
        return "SELL" if self.is_buyer_maker else "BUY"

    @property
    def signed_qty(self) -> float:
        return -self.qty if self.is_buyer_maker else self.qty


@dataclass(frozen=True)
class DepthUpdateEvent:
    symbol: str
    timestamp_ms: int
    first_update_id: int   # U
    final_update_id: int   # u
    prev_final_id: Optional[int]  # pu (Binance USDT-M continuous link)
    bids: List[Tuple[float, float]]
    asks: List[Tuple[float, float]]


@dataclass(frozen=True)
class BookSnapshotEvent:
    symbol: str
    timestamp_ms: int
    last_update_id: int
    bids: List[Tuple[float, float]]
    asks: List[Tuple[float, float]]


@dataclass(frozen=True)
class CandleEvent:
    symbol: str
    interval: str
    open_time_ms: int
    close_time_ms: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    is_closed: bool


NormalizedEvent = Union[TradeEvent, DepthUpdateEvent, BookSnapshotEvent, CandleEvent]


def normalize_binance_event(raw: Dict[str, Any], default_symbol: str = "ETHUSDT") -> Optional[NormalizedEvent]:
    """Converts raw Binance WebSocket / REST payloads into strongly typed domain events."""
    if not isinstance(raw, dict):
        return None
    evt_type = raw.get("e")
    sym = str(raw.get("s", default_symbol)).upper()

    if evt_type == "aggTrade" or evt_type == "trade":
        return TradeEvent(
            symbol=sym,
            timestamp_ms=int(raw.get("T", raw.get("E", 0))),
            trade_id=int(raw.get("a", raw.get("t", 0))),
            price=float(raw.get("p", 0.0)),
            qty=float(raw.get("q", 0.0)),
            is_buyer_maker=bool(raw.get("m", False)),
        )

    if evt_type == "depthUpdate":
        bids = [(float(p), float(q)) for p, q in raw.get("b", [])]
        asks = [(float(p), float(q)) for p, q in raw.get("a", [])]
        pu_raw = raw.get("pu")
        return DepthUpdateEvent(
            symbol=sym,
            timestamp_ms=int(raw.get("E", raw.get("T", 0))),
            first_update_id=int(raw.get("U", 0)),
            final_update_id=int(raw.get("u", 0)),
            prev_final_id=int(pu_raw) if pu_raw is not None else None,
            bids=bids,
            asks=asks,
        )

    if evt_type == "kline" and isinstance(raw.get("k"), dict):
        k = raw["k"]
        return CandleEvent(
            symbol=str(k.get("s", sym)).upper(),
            interval=str(k.get("i", "1m")),
            open_time_ms=int(k.get("t", 0)),
            close_time_ms=int(k.get("T", 0)),
            open=float(k.get("o", 0.0)),
            high=float(k.get("h", 0.0)),
            low=float(k.get("l", 0.0)),
            close=float(k.get("c", 0.0)),
            volume=float(k.get("v", 0.0)),
            is_closed=bool(k.get("x", False)),
        )

    if "lastUpdateId" in raw and ("bids" in raw or "asks" in raw):
        bids = [(float(p), float(q)) for p, q in raw.get("bids", [])]
        asks = [(float(p), float(q)) for p, q in raw.get("asks", [])]
        return BookSnapshotEvent(
            symbol=sym,
            timestamp_ms=int(raw.get("E", raw.get("T", 0))),
            last_update_id=int(raw["lastUpdateId"]),
            bids=bids,
            asks=asks,
        )

    return None


class LocalOrderBook:
    """
    Sequence-validated local L2 Order Book maintaining exact bid/ask price levels.
    Tracks synchronization state and flags sequence gaps automatically.
    """

    def __init__(self, symbol: str, max_levels: int = 50):
        self.symbol = symbol.upper()
        self.max_levels = max_levels
        self.bids: Dict[float, float] = {}
        self.asks: Dict[float, float] = {}
        self.last_update_id: int = 0
        self.last_event_ts_ms: int = 0
        self.synced: bool = False
        self.needs_resync: bool = False
        self._awaiting_bridge: bool = False
        self._buffer: deque = deque(maxlen=2000)
        self.updates_applied: int = 0
        self.sequence_gaps: int = 0

    def reset_for_resync(self) -> None:
        self.synced = False
        self.needs_resync = True
        self._awaiting_bridge = False
        self._buffer.clear()

    def apply_snapshot(self, snap: BookSnapshotEvent) -> int:
        """Applies an authoritative REST depth snapshot and drains valid buffered diffs."""
        self.bids.clear()
        self.asks.clear()
        for p, q in snap.bids:
            if q > 0:
                self.bids[p] = q
        for p, q in snap.asks:
            if q > 0:
                self.asks[p] = q
        self.last_update_id = snap.last_update_id
        self.last_event_ts_ms = snap.timestamp_ms or self.last_event_ts_ms
        self.synced = True
        self.needs_resync = False
        self._awaiting_bridge = True

        drained = 0
        buffered = list(self._buffer)
        self._buffer.clear()
        for upd in buffered:
            if self.process_depth_update(upd):
                drained += 1
        return drained

    def process_depth_update(self, upd: DepthUpdateEvent) -> bool:
        """
        Validates sequence continuity and applies L2 bid/ask diffs.
        Returns True if update was applied cleanly, False if buffered/dropped/gap-rejected.
        """
        if not self.synced:
            self._buffer.append(upd)
            return False

        if upd.final_update_id < self.last_update_id:
            return False

        if self._awaiting_bridge:
            # First update after REST snapshot must bracket or advance seamlessly from snapshot id
            if upd.first_update_id <= self.last_update_id + 1 <= upd.final_update_id or (
                upd.prev_final_id is not None and upd.prev_final_id == self.last_update_id
            ):
                self._awaiting_bridge = False
            elif upd.first_update_id > self.last_update_id + 1:
                self.sequence_gaps += 1
                self.needs_resync = True
                self.synced = False
                log.warning(
                    f"[{self.symbol}] Snapshot bridge gap: snap={self.last_update_id}, U={upd.first_update_id}"
                )
                return False
        else:
            if upd.prev_final_id is not None:
                if upd.prev_final_id != self.last_update_id:
                    self.sequence_gaps += 1
                    self.needs_resync = True
                    self.synced = False
                    log.warning(
                        f"[{self.symbol}] Depth pu mismatch: expected={self.last_update_id}, got pu={upd.prev_final_id}"
                    )
                    return False
            elif upd.first_update_id > self.last_update_id + 1:
                self.sequence_gaps += 1
                self.needs_resync = True
                self.synced = False
                return False

        for p, q in upd.bids:
            if q <= 0:
                self.bids.pop(p, None)
            else:
                self.bids[p] = q

        for p, q in upd.asks:
            if q <= 0:
                self.asks.pop(p, None)
            else:
                self.asks[p] = q

        # Prune crossed levels caused by out-of-order edge ticks cleanly if valid book
        self._trim_levels()
        self.last_update_id = upd.final_update_id
        self.last_event_ts_ms = upd.timestamp_ms or self.last_event_ts_ms
        self.updates_applied += 1
        return True

    def _trim_levels(self) -> None:
        if len(self.bids) > self.max_levels * 3:
            top_b = sorted(self.bids.keys(), reverse=True)[: self.max_levels * 2]
            self.bids = {p: self.bids[p] for p in top_b}
        if len(self.asks) > self.max_levels * 3:
            top_a = sorted(self.asks.keys())[: self.max_levels * 2]
            self.asks = {p: self.asks[p] for p in top_a}

    def top_levels(self, k: int = 10) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
        sorted_bids = sorted(self.bids.items(), key=lambda x: x[0], reverse=True)[:k]
        sorted_asks = sorted(self.asks.items(), key=lambda x: x[0])[:k]
        return sorted_bids, sorted_asks

    @property
    def best_bid(self) -> Optional[Tuple[float, float]]:
        if not self.bids:
            return None
        p = max(self.bids.keys())
        return (p, self.bids[p])

    @property
    def best_ask(self) -> Optional[Tuple[float, float]]:
        if not self.asks:
            return None
        p = min(self.asks.keys())
        return (p, self.asks[p])

    @property
    def mid_price(self) -> Optional[float]:
        bb, ba = self.best_bid, self.best_ask
        if bb is None or ba is None:
            return None
        return 0.5 * (bb[0] + ba[0])

    @property
    def spread(self) -> Optional[float]:
        bb, ba = self.best_bid, self.best_ask
        if bb is None or ba is None:
            return None
        return max(0.0, ba[0] - bb[0])

    @property
    def spread_bps(self) -> float:
        mid = self.mid_price
        sp = self.spread
        if not mid or mid <= 0 or sp is None:
            return 9999.0
        return (sp / mid) * 10000.0
