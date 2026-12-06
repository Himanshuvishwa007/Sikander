"""
Context Engine — Multi-Resolution Higher-Timeframe State (1m, 5m, 15m, Volatility, VWAP).
Provides directional momentum (1m), structural market regime (5m), broader bias (15m),
volatility normalization (ATR bps), and institutional VWAP z-score to contextualize
sub-second microstructure alpha without slowing down event-driven entries.
"""

import math
from collections import deque
from dataclasses import dataclass, asdict
from enum import Enum
from typing import Dict, List, Optional

from src.indicators import IndicatorTracker
from src.market_data.orderbook import CandleEvent, TradeEvent


class MarketRegimeState(Enum):
    TRENDING_UP = "TRENDING_UP"
    TRENDING_DOWN = "TRENDING_DOWN"
    RANGING = "RANGING"
    HIGH_VOLATILITY = "HIGH_VOLATILITY"
    NEUTRAL = "NEUTRAL"


@dataclass(frozen=True)
class ContextSnapshot:
    momentum_1m_bps: float
    rsi_1m: float
    ema_bias_1m_bps: float
    adx_5m: float
    atr_5m_bps: float
    realized_vol_5m_bps: float
    regime_5m: MarketRegimeState
    trend_15m_bias: float        # +1 bull, -1 bear, 0 neutral
    vwap_15m: float
    vwap_zscore_15m: float

    def to_feature_dict(self) -> Dict[str, float]:
        d = asdict(self)
        reg = d.pop("regime_5m")
        regime_map = {
            MarketRegimeState.NEUTRAL: 0.0,
            MarketRegimeState.RANGING: 1.0,
            MarketRegimeState.TRENDING_UP: 2.0,
            MarketRegimeState.TRENDING_DOWN: 3.0,
            MarketRegimeState.HIGH_VOLATILITY: 4.0,
        }
        d["regime_5m_code"] = regime_map.get(reg, 0.0)
        return {k: float(v) for k, v in d.items()}


class ContextEngine:
    """Tracks synchronized 1m, 5m, and 15m candle contexts + VWAP + volatility."""

    def __init__(self):
        self.trackers: Dict[str, IndicatorTracker] = {
            "1m": IndicatorTracker(vwap_period=60, ema_period=21, ema_fast_period=9, ema_macro_period=60),
            "5m": IndicatorTracker(vwap_period=60, ema_period=50, ema_fast_period=12, ema_macro_period=120),
            "15m": IndicatorTracker(vwap_period=48, ema_period=40, ema_fast_period=10, ema_macro_period=96),
        }
        self._closes: Dict[str, deque] = {
            "1m": deque(maxlen=120),
            "5m": deque(maxlen=120),
            "15m": deque(maxlen=96),
        }
        self._last_vals: Dict[str, object] = {}
        self._open_buckets: Dict[str, Dict[str, float]] = {}
        self.latest_context: ContextSnapshot = ContextSnapshot(
            momentum_1m_bps=0.0,
            rsi_1m=50.0,
            ema_bias_1m_bps=0.0,
            adx_5m=20.0,
            atr_5m_bps=12.0,
            realized_vol_5m_bps=10.0,
            regime_5m=MarketRegimeState.NEUTRAL,
            trend_15m_bias=0.0,
            vwap_15m=0.0,
            vwap_zscore_15m=0.0,
        )

    def preload(self, candles_by_interval: Dict[str, List[CandleEvent]]) -> ContextSnapshot:
        for iv in ("1m", "5m", "15m"):
            for ce in candles_by_interval.get(iv, []):
                self.on_candle(ce)
        return self._recompute_context()

    def on_candle(self, candle: CandleEvent) -> ContextSnapshot:
        if not candle.is_closed:
            return self.latest_context
        iv = candle.interval
        if iv not in self.trackers:
            return self.latest_context
        vals = self.trackers[iv].update(
            close=candle.close,
            volume=candle.volume,
            high=candle.high,
            low=candle.low,
            open_price=candle.open,
        )
        self._closes[iv].append(candle.close)
        self._last_vals[iv] = vals
        return self._recompute_context()

    def on_trade(self, trade: TradeEvent) -> ContextSnapshot:
        """Synthesizes 1m/5m/15m candle closes incrementally from live trade stream if kline events lag."""
        interval_ms = {"1m": 60_000, "5m": 300_000, "15m": 900_000}
        updated = False
        for iv, step_ms in interval_ms.items():
            bucket_ts = (trade.timestamp_ms // step_ms) * step_ms
            cur = self._open_buckets.get(iv)
            if cur is None:
                self._open_buckets[iv] = {
                    "ts": float(bucket_ts),
                    "o": trade.price,
                    "h": trade.price,
                    "l": trade.price,
                    "c": trade.price,
                    "v": trade.qty,
                }
            elif bucket_ts > int(cur["ts"]):
                self.on_candle(
                    CandleEvent(
                        symbol=trade.symbol,
                        interval=iv,
                        open_time_ms=int(cur["ts"]),
                        close_time_ms=int(cur["ts"]) + step_ms - 1,
                        open=cur["o"],
                        high=cur["h"],
                        low=cur["l"],
                        close=cur["c"],
                        volume=cur["v"],
                        is_closed=True,
                    )
                )
                updated = True
                self._open_buckets[iv] = {
                    "ts": float(bucket_ts),
                    "o": trade.price,
                    "h": trade.price,
                    "l": trade.price,
                    "c": trade.price,
                    "v": trade.qty,
                }
            else:
                cur["h"] = max(cur["h"], trade.price)
                cur["l"] = min(cur["l"], trade.price)
                cur["c"] = trade.price
                cur["v"] += trade.qty

        return self.latest_context if not updated else self._recompute_context()

    def _recompute_context(self) -> ContextSnapshot:
        v1 = self._last_vals.get("1m")
        v5 = self._last_vals.get("5m")
        v15 = self._last_vals.get("15m")

        # 1m Momentum
        c1 = list(self._closes["1m"])
        mom_1m_bps = 0.0
        if len(c1) >= 4 and c1[-4] > 0:
            mom_1m_bps = ((c1[-1] - c1[-4]) / c1[-4]) * 10000.0
        rsi_1m = float(v1.rsi) if (v1 is not None and v1.rsi is not None) else 50.0
        ema_bias_1m_bps = 0.0
        if v1 is not None and v1.ema_fast and v1.ema and v1.ema > 0:
            ema_bias_1m_bps = ((v1.ema_fast - v1.ema) / v1.ema) * 10000.0

        # 5m Regime & Volatility
        c5 = list(self._closes["5m"])
        adx_5m = float(v5.adx) if (v5 is not None and v5.adx is not None) else 20.0
        atr_5m_bps = 12.0
        if v5 is not None and v5.atr and c5:
            atr_5m_bps = (v5.atr / max(c5[-1], 1e-9)) * 10000.0

        rvol_5m_bps = atr_5m_bps
        if len(c5) >= 12:
            rets = [((c5[i] - c5[i - 1]) / c5[i - 1]) * 10000.0 for i in range(-10, 0) if c5[i - 1] > 0]
            if rets:
                rvol_5m_bps = math.sqrt(sum(r * r for r in rets) / len(rets))

        regime_5m = MarketRegimeState.NEUTRAL
        if atr_5m_bps >= 28.0 or rvol_5m_bps >= 25.0:
            regime_5m = MarketRegimeState.HIGH_VOLATILITY
        elif adx_5m >= 25.0:
            if v5 is not None and v5.ema_fast and v5.ema:
                regime_5m = MarketRegimeState.TRENDING_UP if v5.ema_fast >= v5.ema else MarketRegimeState.TRENDING_DOWN
        elif len(c5) >= 15:
            regime_5m = MarketRegimeState.RANGING

        # 15m Broader Context & VWAP
        c15 = list(self._closes["15m"])
        trend_15m_bias = 0.0
        vwap_15m = c15[-1] if c15 else 0.0
        vwap_z_15m = 0.0
        if v15 is not None:
            if v15.vwap:
                vwap_15m = float(v15.vwap)
            if v15.vwap and v15.vwap_std and v15.vwap_std > 0 and c15:
                vwap_z_15m = (c15[-1] - v15.vwap) / v15.vwap_std
            if v15.ema_fast and v15.ema:
                trend_15m_bias = 1.0 if v15.ema_fast > v15.ema else (-1.0 if v15.ema_fast < v15.ema else 0.0)

        snap = ContextSnapshot(
            momentum_1m_bps=mom_1m_bps,
            rsi_1m=rsi_1m,
            ema_bias_1m_bps=ema_bias_1m_bps,
            adx_5m=adx_5m,
            atr_5m_bps=atr_5m_bps,
            realized_vol_5m_bps=rvol_5m_bps,
            regime_5m=regime_5m,
            trend_15m_bias=trend_15m_bias,
            vwap_15m=vwap_15m,
            vwap_zscore_15m=vwap_z_15m,
        )
        self.latest_context = snap
        return snap
