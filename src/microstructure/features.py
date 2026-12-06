"""
Microstructure Feature Engine (Event-Driven: 100ms, 500ms, 1s Resolutions).
Computes institutional order-book and trade-flow signals on every valid exchange update:
  - OBI (Order Book Imbalance L1 & Top-K)
  - OFI (Cont-Kukanov-Stoikov Order Flow Imbalance over 100ms, 500ms, 1s)
  - Microprice & Microprice Tilt (bps)
  - Bid-Ask Spread (bps)
  - Depth Imbalance (weighted across L1..L10 levels)
  - Book Slope (Bid vs Ask liquidity gradient vs price distance)
  - Multi-resolution Trade Flow Imbalance, Intensity, Return & Tick Volatility (100ms / 500ms / 1s)
"""

import math
import statistics
from collections import deque
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

from src.market_data.orderbook import LocalOrderBook, TradeEvent

MICROSTRUCTURE_FEATURE_COLUMNS: List[str] = [
    "mid_price",
    "microprice",
    "microprice_tilt_bps",
    "spread_bps",
    "obi_l1",
    "obi_l5",
    "depth_imbalance",
    "bid_slope",
    "ask_slope",
    "book_slope_imbalance",
    "ofi_100ms",
    "ofi_500ms",
    "ofi_1s",
    "ofi_zscore_1s",
    "obi_zscore_1s",
    "trade_imbalance_100ms",
    "trade_imbalance_500ms",
    "trade_imbalance_1s",
    "aggressive_flow_100ms_usdt",
    "aggressive_flow_500ms_usdt",
    "aggressive_flow_1s_usdt",
    "trade_intensity_1s",
    "ret_100ms_bps",
    "ret_500ms_bps",
    "ret_1s_bps",
    "micro_vol_1s_bps",
    "bid_depth_usdt_5",
    "ask_depth_usdt_5",
]


@dataclass(frozen=True)
class MicrostructureFeatures:
    timestamp_ms: int
    mid_price: float
    microprice: float
    microprice_tilt_bps: float
    spread_bps: float
    obi_l1: float
    obi_l5: float
    depth_imbalance: float
    bid_slope: float
    ask_slope: float
    book_slope_imbalance: float
    ofi_100ms: float
    ofi_500ms: float
    ofi_1s: float
    ofi_zscore_1s: float
    obi_zscore_1s: float
    trade_imbalance_100ms: float
    trade_imbalance_500ms: float
    trade_imbalance_1s: float
    aggressive_flow_100ms_usdt: float
    aggressive_flow_500ms_usdt: float
    aggressive_flow_1s_usdt: float
    trade_intensity_1s: float
    ret_100ms_bps: float
    ret_500ms_bps: float
    ret_1s_bps: float
    micro_vol_1s_bps: float
    bid_depth_usdt_5: float
    ask_depth_usdt_5: float

    def to_feature_dict(self) -> Dict[str, float]:
        d = asdict(self)
        d.pop("timestamp_ms", None)
        return {k: float(v) for k, v in d.items()}


class MicrostructureEngine:
    """
    Real-time stateful microstructure calculator updating on every L2 book update
    or individual aggressive trade event across 100ms, 500ms, and 1s rolling horizons.
    """

    def __init__(self, depth_levels: int = 10, zscore_history_len: int = 120):
        self.depth_levels = max(2, depth_levels)
        self._prev_best_bid: Optional[Tuple[float, float]] = None
        self._prev_best_ask: Optional[Tuple[float, float]] = None

        # Sliding event-time queues: (timestamp_ms, value)
        self._ofi_events: deque = deque()
        self._trade_events: deque = deque()     # (ts_ms, price, signed_qty, notional_usdt, signed_usdt)
        self._mid_events: deque = deque()       # (ts_ms, mid_price)

        # Rolling statistical baselines for OBI/OFI z-scores
        self._ofi_1s_hist: deque = deque(maxlen=zscore_history_len)
        self._obi_1s_hist: deque = deque(maxlen=zscore_history_len)
        self.latest_features: Optional[MicrostructureFeatures] = None

    def _prune_window(self, q: deque, now_ms: int, max_age_ms: int = 1000) -> None:
        cutoff = now_ms - max_age_ms
        while q and q[0][0] < cutoff:
            q.popleft()

    @staticmethod
    def _compute_book_slope(levels: List[Tuple[float, float]], ref_price: float) -> float:
        """
        Measures how rapidly cumulative liquidity expands with price distance (bps) from best quote.
        Higher slope = thicker passive liquidity concentrated near best price.
        """
        if len(levels) < 2 or ref_price <= 0:
            return 0.0
        cum_qty = 0.0
        slopes: List[float] = []
        for p, q in levels:
            cum_qty += q
            dist_bps = abs(p - ref_price) / ref_price * 10000.0
            if dist_bps > 0.05:
                slopes.append(cum_qty / dist_bps)
        return sum(slopes) / len(slopes) if slopes else cum_qty

    def on_trade(self, trade: TradeEvent, book: Optional[LocalOrderBook] = None) -> Optional[MicrostructureFeatures]:
        """Records an individual trade event and refreshes microstructure snapshot if book is synced."""
        notional = trade.price * trade.qty
        signed_usdt = notional if trade.side == "BUY" else -notional
        self._trade_events.append((trade.timestamp_ms, trade.price, trade.signed_qty, notional, signed_usdt))
        self._prune_window(self._trade_events, trade.timestamp_ms, 1000)

        if book is not None and book.synced:
            return self.compute(book, now_ms=trade.timestamp_ms, record_ofi=False)
        return self.latest_features

    def on_book_update(self, book: LocalOrderBook, now_ms: Optional[int] = None) -> Optional[MicrostructureFeatures]:
        """Updates OFI state and recomputes all L2 + multi-horizon trade-flow features."""
        ts = now_ms if now_ms is not None else book.last_event_ts_ms
        return self.compute(book, now_ms=ts, record_ofi=True)

    def compute(self, book: LocalOrderBook, now_ms: Optional[int] = None, record_ofi: bool = True) -> Optional[MicrostructureFeatures]:
        if not book.synced:
            return None
        bb = book.best_bid
        ba = book.best_ask
        if bb is None or ba is None:
            return None

        bid_p, bid_q = bb
        ask_p, ask_q = ba
        if bid_p <= 0 or ask_p <= 0 or ask_p < bid_p:
            return None

        ts = int(now_ms if now_ms is not None else book.last_event_ts_ms)
        mid = 0.5 * (bid_p + ask_p)
        spread = ask_p - bid_p
        spread_bps = (spread / mid) * 10000.0

        # Microprice & tilt vs mid
        total_l1 = bid_q + ask_q
        microprice = ((bid_p * ask_q) + (ask_p * bid_q)) / total_l1 if total_l1 > 0 else mid
        microprice_tilt_bps = ((microprice - mid) / mid) * 10000.0

        # OFI (Cont-Kukanov-Stoikov 2014)
        if record_ofi and self._prev_best_bid is not None and self._prev_best_ask is not None:
            p_b0, q_b0 = self._prev_best_bid
            p_a0, q_a0 = self._prev_best_ask

            if bid_p > p_b0:
                eb = bid_q
            elif bid_p == p_b0:
                eb = bid_q - q_b0
            else:
                eb = -q_b0

            if ask_p > p_a0:
                ea = -q_a0
            elif ask_p == p_a0:
                ea = ask_q - q_a0
            else:
                ea = ask_q

            ofi_delta = eb - ea
            self._ofi_events.append((ts, ofi_delta))
        if record_ofi:
            self._prev_best_bid = (bid_p, bid_q)
            self._prev_best_ask = (ask_p, ask_q)

        self._mid_events.append((ts, mid))
        self._prune_window(self._ofi_events, ts, 1000)
        self._prune_window(self._trade_events, ts, 1000)
        self._prune_window(self._mid_events, ts, 1000)

        # Top-K L2 depth metrics
        bids, asks = book.top_levels(self.depth_levels)
        obi_l1 = (bid_q - ask_q) / total_l1 if total_l1 > 0 else 0.0

        b5_qty = sum(q for _, q in bids[:5])
        a5_qty = sum(q for _, q in asks[:5])
        obi_l5 = (b5_qty - a5_qty) / max(b5_qty + a5_qty, 1e-9)

        bid_depth_usdt_5 = sum(p * q for p, q in bids[:self.depth_levels])
        ask_depth_usdt_5 = sum(p * q for p, q in asks[:self.depth_levels])

        # Weighted Depth Imbalance across L1..L10 (exponentially higher weight near touch)
        w_bid = sum(q / (idx + 1.0) for idx, (_, q) in enumerate(bids))
        w_ask = sum(q / (idx + 1.0) for idx, (_, q) in enumerate(asks))
        depth_imbalance = (w_bid - w_ask) / max(w_bid + w_ask, 1e-9)

        bid_slope = self._compute_book_slope(bids, bid_p)
        ask_slope = self._compute_book_slope(asks, ask_p)
        book_slope_imbalance = (bid_slope - ask_slope) / max(bid_slope + ask_slope, 1e-9)

        # Multi-window OFI aggregations (100ms, 500ms, 1s)
        ofi_100 = sum(v for t, v in self._ofi_events if t >= ts - 100)
        ofi_500 = sum(v for t, v in self._ofi_events if t >= ts - 500)
        ofi_1s = sum(v for _, v in self._ofi_events)

        # Multi-window Trade Flow aggregations (100ms, 500ms, 1s)
        def _trade_stats(win_ms: int) -> Tuple[float, float, int]:
            cutoff = ts - win_ms
            tot_qty = 0.0
            net_qty = 0.0
            net_usdt = 0.0
            cnt = 0
            for t, _p, sq, _not, susdt in self._trade_events:
                if t >= cutoff:
                    tot_qty += abs(sq)
                    net_qty += sq
                    net_usdt += susdt
                    cnt += 1
            imb = net_qty / tot_qty if tot_qty > 0 else 0.0
            return imb, net_usdt, cnt

        timb_100, flow_100, _ = _trade_stats(100)
        timb_500, flow_500, _ = _trade_stats(500)
        timb_1s, flow_1s, cnt_1s = _trade_stats(1000)

        # Multi-window Micro-returns & realized tick volatility
        def _ret_bps(win_ms: int) -> float:
            cutoff = ts - win_ms
            ref = mid
            for t, m in self._mid_events:
                if t >= cutoff:
                    ref = m
                    break
            return ((mid - ref) / ref) * 10000.0 if ref > 0 else 0.0

        ret_100 = _ret_bps(100)
        ret_500 = _ret_bps(500)
        ret_1s = _ret_bps(1000)

        micro_vol_1s = 0.0
        if len(self._mid_events) >= 3:
            mids = [m for _, m in self._mid_events]
            step_rets = [((mids[i] - mids[i - 1]) / mids[i - 1]) * 10000.0 for i in range(1, len(mids)) if mids[i - 1] > 0]
            if len(step_rets) >= 2:
                micro_vol_1s = math.sqrt(sum(r * r for r in step_rets) / len(step_rets))

        # Statistical Z-scores over rolling 1s baseline
        self._ofi_1s_hist.append(ofi_1s)
        self._obi_1s_hist.append(obi_l5)

        def _zscore(hist: deque, val: float) -> float:
            if len(hist) < 10:
                return 0.0
            mu = sum(hist) / len(hist)
            sd = statistics.pstdev(hist)
            return (val - mu) / sd if sd > 1e-9 else 0.0

        ofi_z = _zscore(self._ofi_1s_hist, ofi_1s)
        obi_z = _zscore(self._obi_1s_hist, obi_l5)

        feats = MicrostructureFeatures(
            timestamp_ms=ts,
            mid_price=mid,
            microprice=microprice,
            microprice_tilt_bps=microprice_tilt_bps,
            spread_bps=spread_bps,
            obi_l1=obi_l1,
            obi_l5=obi_l5,
            depth_imbalance=depth_imbalance,
            bid_slope=bid_slope,
            ask_slope=ask_slope,
            book_slope_imbalance=book_slope_imbalance,
            ofi_100ms=ofi_100,
            ofi_500ms=ofi_500,
            ofi_1s=ofi_1s,
            ofi_zscore_1s=ofi_z,
            obi_zscore_1s=obi_z,
            trade_imbalance_100ms=timb_100,
            trade_imbalance_500ms=timb_500,
            trade_imbalance_1s=timb_1s,
            aggressive_flow_100ms_usdt=flow_100,
            aggressive_flow_500ms_usdt=flow_500,
            aggressive_flow_1s_usdt=flow_1s,
            trade_intensity_1s=float(cnt_1s),
            ret_100ms_bps=ret_100,
            ret_500ms_bps=ret_500,
            ret_1s_bps=ret_1s,
            micro_vol_1s_bps=micro_vol_1s,
            bid_depth_usdt_5=bid_depth_usdt_5,
            ask_depth_usdt_5=ask_depth_usdt_5,
        )
        self.latest_features = feats
        return feats
