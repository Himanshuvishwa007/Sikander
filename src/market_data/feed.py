"""
Market Data Engine — REST Snapshot Reconciliation, Sequence-Validated L2 Book & Event Normalization.
"""

import logging
import threading
from typing import Optional, Any, Dict, List, Tuple

from src.market_data.orderbook import (
    LocalOrderBook,
    BookSnapshotEvent,
    DepthUpdateEvent,
    TradeEvent,
    CandleEvent,
    NormalizedEvent,
    normalize_binance_event,
)

log = logging.getLogger("Sikander.MarketData")


class MarketDataEngine:
    """
    Centralizes exchange event normalization, L2 order book sequence validation,
    REST snapshot reconciliation, and multi-resolution candle preloading.
    """

    def __init__(
        self,
        symbol: str,
        config: Any,
        exchange: Any,
        db: Optional[Any] = None,
    ):
        self.symbol = symbol.upper()
        self.config = config
        self.exchange = exchange
        self.db = db
        self.book = LocalOrderBook(
            symbol=self.symbol,
            max_levels=max(int(getattr(config, "depth_levels", 10)) * 5, 50),
        )
        self._sync_lock = threading.Lock()
        self.events_processed: int = 0
        self.resync_count: int = 0
        self.last_trade: Optional[TradeEvent] = None
        self.last_candle_ts: int = 0
        self._last_book_persist_ms: int = 0

    def sync_order_book_snapshot(self) -> Optional[BookSnapshotEvent]:
        """Fetches authoritative REST L2 snapshot and applies sequence-bridged diff catch-up."""
        with self._sync_lock:
            limit = int(getattr(self.config, "depth_snapshot_limit", 1000))
            raw_snap = self.exchange.fetch_order_book(symbol=self.symbol, limit=limit)
            snap = normalize_binance_event(raw_snap, default_symbol=self.symbol)
            if not isinstance(snap, BookSnapshotEvent):
                return None
            drained = self.book.apply_snapshot(snap)
            self.resync_count += 1
            log.info(
                f"[{self.symbol}] [MarketData] Book synced | lastUpdateId={snap.last_update_id} | "
                f"bid={self.book.best_bid} ask={self.book.best_ask} | drained={drained}"
            )
            if self.db is not None and getattr(self.config, "record_ticks", False):
                self._persist_book(snap.timestamp_ms or self.book.last_event_ts_ms)
            return snap

    def preload_context_klines(self) -> Dict[str, List[CandleEvent]]:
        """Preloads 1m, 5m, and 15m historical klines from Binance REST for the Context Engine."""
        intervals = getattr(self.config, "context_intervals", ("1m", "5m", "15m"))
        out: Dict[str, List[CandleEvent]] = {}
        for iv in intervals:
            try:
                raw_klines = self.exchange.fetch_klines(symbol=self.symbol, interval=iv, limit=300)
                closed_klines = raw_klines[:-1] if raw_klines and len(raw_klines) > 1 else raw_klines
                parsed: List[CandleEvent] = []
                for k in closed_klines:
                    if isinstance(k, (list, tuple)) and len(k) >= 6:
                        parsed.append(
                            CandleEvent(
                                symbol=self.symbol,
                                interval=iv,
                                open_time_ms=int(k[0]),
                                close_time_ms=int(k[6]) if len(k) > 6 else int(k[0]),
                                open=float(k[1]),
                                high=float(k[2]),
                                low=float(k[3]),
                                close=float(k[4]),
                                volume=float(k[5]),
                                is_closed=True,
                            )
                        )
                out[iv] = parsed
                if parsed:
                    self.last_candle_ts = max(self.last_candle_ts, parsed[-1].open_time_ms)
            except Exception as e:
                log.warning(f"[{self.symbol}] Context preload failed for {iv}: {e}")
                out[iv] = []
        return out

    def process_raw_event(self, raw: Dict[str, Any]) -> Optional[NormalizedEvent]:
        """Normalizes raw JSON event, updates L2 order book / trade state, and triggers resync on gap."""
        evt = normalize_binance_event(raw, default_symbol=self.symbol)
        if evt is None:
            return None

        self.events_processed += 1

        if isinstance(evt, DepthUpdateEvent):
            applied = self.book.process_depth_update(evt)
            if self.book.needs_resync and self.exchange is not None:
                log.warning(f"[{self.symbol}] [MarketData] Sequence gap detected — triggering REST snapshot resync")
                try:
                    self.sync_order_book_snapshot()
                except Exception as e:
                    log.error(f"[{self.symbol}] REST resync failed: {e}")
                return evt if self.book.synced else None
            if not applied:
                return None
            if self.db is not None and getattr(self.config, "record_ticks", False):
                self._persist_book(evt.timestamp_ms)
            return evt

        if isinstance(evt, BookSnapshotEvent):
            self.book.apply_snapshot(evt)
            if self.db is not None and getattr(self.config, "record_ticks", False):
                self._persist_book(evt.timestamp_ms)
            return evt

        if isinstance(evt, TradeEvent):
            self.last_trade = evt
            if self.db is not None and getattr(self.config, "record_ticks", False):
                self.db.record_agg_trade(
                    timestamp_ms=evt.timestamp_ms,
                    symbol=self.symbol,
                    trade_id=evt.trade_id,
                    price=evt.price,
                    qty=evt.qty,
                    is_buyer_maker=evt.is_buyer_maker,
                )
            return evt

        if isinstance(evt, CandleEvent):
            if evt.is_closed:
                self.last_candle_ts = max(self.last_candle_ts, evt.open_time_ms)
            return evt

        return evt

    def _persist_book(self, ts_ms: int) -> None:
        if self.db is None or not self.book.synced:
            return
        min_iv_ms = int(getattr(self.config, "book_persist_interval_ms", 1000))
        if min_iv_ms > 0 and self._last_book_persist_ms > 0 and (ts_ms - self._last_book_persist_ms) < min_iv_ms:
            return
        bb, ba = self.book.best_bid, self.book.best_ask
        if bb is None or ba is None:
            return
        self._last_book_persist_ms = ts_ms
        k = int(getattr(self.config, "depth_levels", 10))
        bids, asks = self.book.top_levels(k)
        self.db.record_orderbook_snapshot(
            timestamp_ms=ts_ms,
            symbol=self.symbol,
            last_update_id=self.book.last_update_id,
            best_bid=bb[0],
            best_bid_qty=bb[1],
            best_ask=ba[0],
            best_ask_qty=ba[1],
            bids=bids,
            asks=asks,
        )


# Clean alias for legacy imports
MarketDataPlatform = MarketDataEngine
