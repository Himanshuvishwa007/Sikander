"""
Alpha Engine (Event-Driven Microstructure Sub-Signal Generator).
Produces directional candidate signals independently across 3 microstructure alpha families:
  1. MOMENTUM_FLOW      — Aggressive OFI + Trade Flow + Microprice + 1m Momentum alignment
  2. ORDERBOOK_MEAN_REV — Bounded-regime price stretch countered by passive L2 OBI absorption
  3. STAT_ZSCORE_MICRO  — Multi-scale OFI/OBI Z-score & Book-Slope statistical imbalance
Sub-signals are NOT merged blindly; SignalArbitrator resolves conflicts and Expected Edge.
"""

import logging
from dataclasses import dataclass
from typing import List, Optional, Any

from src.context.context_engine import ContextSnapshot, MarketRegimeState
from src.microstructure.features import MicrostructureFeatures

log = logging.getLogger("Sikander.Alpha")


@dataclass(frozen=True)
class CandidateSignal:
    source: str                 # "MOMENTUM_FLOW", "ORDERBOOK_MEAN_REV", "STAT_ZSCORE_MICRO"
    side: str                   # "BUY" or "SELL"
    raw_score: float            # Signed conviction strength (>0)
    expected_edge_bps: float    # Estimated gross edge in basis points before fee/spread
    horizon_sec: float          # Expected holding horizon in seconds
    reason: str


@dataclass
class AlphaSignal:
    signal: Optional[str]
    quant_setup: str
    regime: MarketRegimeState
    ml_probability: float
    ml_approved: bool
    confidence: float
    expected_net_edge_bps: float
    execution_mode: str
    reason: str


class AlphaEngine:
    """
    Evaluates Momentum, Mean Reversion, and Statistical Microstructure signals on live L2/trade ticks,
    and checks seconds-long order-flow reversal exit conditions.
    """

    def __init__(self, symbol: str, config: Any, db: Optional[Any] = None):
        self.symbol = symbol.upper()
        self.config = config
        self.db = db

    def generate_candidates(
        self,
        micro: MicrostructureFeatures,
        ctx: ContextSnapshot,
    ) -> List[CandidateSignal]:
        candidates: List[CandidateSignal] = []

        # Baseline volatility scaler for expected edge estimation (in bps)
        vol_scale = max(1.0, min(2.5, ctx.atr_5m_bps / 12.0))
        tp_bps = float(getattr(self.config, "tp_bps", 18.0))

        # ------------------------------------------------------------------
        # 1. Momentum Flow Alpha (100ms/500ms OFI + Trade Flow + Spread-Normalized Microprice Tilt)
        # Note: On tight 1-tick Binance ETHUSDT books ($0.01 / ~0.07bps), max |tilt| = 0.5 * spread_bps (~0.035bps),
        # while tilt / (0.5 * spread_bps) == obi_l1. Checking obi_l1 + tilt sign works across all tick sizes.
        # ------------------------------------------------------------------
        mom_buy = (
            micro.ofi_500ms > 0.0
            and micro.ofi_100ms >= 0.0
            and micro.trade_imbalance_500ms > 0.22
            and micro.obi_l1 > 0.20
            and micro.microprice_tilt_bps > 0.0
            and (ctx.momentum_1m_bps >= -3.0 or ctx.trend_15m_bias >= 0.0)
        )
        mom_sell = (
            micro.ofi_500ms < 0.0
            and micro.ofi_100ms <= 0.0
            and micro.trade_imbalance_500ms < -0.22
            and micro.obi_l1 < -0.20
            and micro.microprice_tilt_bps < 0.0
            and (ctx.momentum_1m_bps <= 3.0 or ctx.trend_15m_bias <= 0.0)
        )
        if mom_buy:
            score = min(3.0, abs(micro.trade_imbalance_500ms) * 1.4 + micro.obi_l1 * 0.6 + max(0.0, micro.obi_l5))
            edge = min(tp_bps, 6.0 + score * 4.5 * vol_scale)
            candidates.append(
                CandidateSignal(
                    source="MOMENTUM_FLOW",
                    side="BUY",
                    raw_score=score,
                    expected_edge_bps=edge,
                    horizon_sec=float(getattr(self.config, "max_hold_sec", 30.0)),
                    reason=f"OFI500={micro.ofi_500ms:.2f} TFlow500={micro.trade_imbalance_500ms:.2f} OBI1={micro.obi_l1:+.2f}",
                )
            )
        elif mom_sell:
            score = min(3.0, abs(micro.trade_imbalance_500ms) * 1.4 + (-micro.obi_l1) * 0.6 + max(0.0, -micro.obi_l5))
            edge = min(tp_bps, 6.0 + score * 4.5 * vol_scale)
            candidates.append(
                CandidateSignal(
                    source="MOMENTUM_FLOW",
                    side="SELL",
                    raw_score=score,
                    expected_edge_bps=edge,
                    horizon_sec=float(getattr(self.config, "max_hold_sec", 30.0)),
                    reason=f"OFI500={micro.ofi_500ms:.2f} TFlow500={micro.trade_imbalance_500ms:.2f} OBI1={micro.obi_l1:+.2f}",
                )
            )

        # ------------------------------------------------------------------
        # 2. Short-Term Mean Reversion (L2 Absorption + Stretched 1s/15m Deviation)
        # ------------------------------------------------------------------
        is_non_extreme_trend = (
            ctx.regime_5m in (MarketRegimeState.RANGING, MarketRegimeState.NEUTRAL, MarketRegimeState.HIGH_VOLATILITY)
            or abs(ctx.vwap_zscore_15m) > 1.2
        )
        if is_non_extreme_trend:
            mr_buy = (
                (micro.ret_1s_bps < -1.5 or ctx.vwap_zscore_15m < -1.2)
                and micro.obi_l5 > 0.22
                and micro.depth_imbalance > 0.18
                and micro.trade_imbalance_100ms > -0.25
            )
            mr_sell = (
                (micro.ret_1s_bps > 1.5 or ctx.vwap_zscore_15m > 1.2)
                and micro.obi_l5 < -0.22
                and micro.depth_imbalance < -0.18
                and micro.trade_imbalance_100ms < 0.25
            )
            if mr_buy:
                score = min(3.0, micro.obi_l5 * 1.5 + micro.depth_imbalance * 1.2 + abs(min(0.0, micro.ret_1s_bps)) * 0.15)
                edge = min(tp_bps, 5.5 + score * 4.0 * vol_scale)
                candidates.append(
                    CandidateSignal(
                        source="ORDERBOOK_MEAN_REV",
                        side="BUY",
                        raw_score=score,
                        expected_edge_bps=edge,
                        horizon_sec=float(getattr(self.config, "max_hold_sec", 30.0)),
                        reason=f"Ret1s={micro.ret_1s_bps:+.2f}bps OBI5={micro.obi_l5:+.2f} DepthImb={micro.depth_imbalance:+.2f}",
                    )
                )
            elif mr_sell:
                score = min(3.0, (-micro.obi_l5) * 1.5 + (-micro.depth_imbalance) * 1.2 + abs(max(0.0, micro.ret_1s_bps)) * 0.15)
                edge = min(tp_bps, 5.5 + score * 4.0 * vol_scale)
                candidates.append(
                    CandidateSignal(
                        source="ORDERBOOK_MEAN_REV",
                        side="SELL",
                        raw_score=score,
                        expected_edge_bps=edge,
                        horizon_sec=float(getattr(self.config, "max_hold_sec", 30.0)),
                        reason=f"Ret1s={micro.ret_1s_bps:+.2f}bps OBI5={micro.obi_l5:+.2f} DepthImb={micro.depth_imbalance:+.2f}",
                    )
                )

        # ------------------------------------------------------------------
        # 3. Statistical Z-Score Signal (Multi-scale OFI/OBI Z-score + Book Slope)
        # ------------------------------------------------------------------
        stat_buy = (
            micro.ofi_zscore_1s > 1.3
            and micro.obi_zscore_1s > 0.8
            and micro.book_slope_imbalance > 0.05
            and micro.trade_intensity_1s >= 1.0
        )
        stat_sell = (
            micro.ofi_zscore_1s < -1.3
            and micro.obi_zscore_1s < -0.8
            and micro.book_slope_imbalance < -0.05
            and micro.trade_intensity_1s >= 1.0
        )
        if stat_buy:
            score = min(3.0, (micro.ofi_zscore_1s + micro.obi_zscore_1s) * 0.5 + micro.book_slope_imbalance)
            edge = min(tp_bps, 6.5 + score * 4.2 * vol_scale)
            candidates.append(
                CandidateSignal(
                    source="STAT_ZSCORE_MICRO",
                    side="BUY",
                    raw_score=score,
                    expected_edge_bps=edge,
                    horizon_sec=float(getattr(self.config, "max_hold_sec", 30.0)),
                    reason=f"OFI_Z={micro.ofi_zscore_1s:+.2f} OBI_Z={micro.obi_zscore_1s:+.2f} SlopeImb={micro.book_slope_imbalance:+.2f}",
                )
            )
        elif stat_sell:
            score = min(3.0, abs(micro.ofi_zscore_1s + micro.obi_zscore_1s) * 0.5 + abs(micro.book_slope_imbalance))
            edge = min(tp_bps, 6.5 + score * 4.2 * vol_scale)
            candidates.append(
                CandidateSignal(
                    source="STAT_ZSCORE_MICRO",
                    side="SELL",
                    raw_score=score,
                    expected_edge_bps=edge,
                    horizon_sec=float(getattr(self.config, "max_hold_sec", 30.0)),
                    reason=f"OFI_Z={micro.ofi_zscore_1s:+.2f} OBI_Z={micro.obi_zscore_1s:+.2f} SlopeImb={micro.book_slope_imbalance:+.2f}",
                )
            )

        return candidates

    def check_microstructure_exit(
        self,
        side: str,
        micro: MicrostructureFeatures,
        held_sec: float,
        entry_price: float,
        peak_unr_bps: float = 0.0,
    ) -> Optional[str]:
        """
        Seconds-long exit discipline:
          1. Software Take-Profit & Stop-Loss backup (does not depend solely on exchange algo triggers).
          2. Trailing Profit-Lock once trade reaches >= 50% of TP target.
          3. Exit on max holding duration (`max_hold_sec`).
          4. Exit early if OFI + OBI + Trade Flow sharply reverse against an underwater trade.
        """
        max_hold = float(getattr(self.config, "max_hold_sec", 30.0))
        if max_hold > 0 and held_sec >= max_hold:
            return f"HORIZON_EXIT ({held_sec:.1f}s >= {max_hold:.1f}s)"

        if entry_price <= 0:
            return None

        unr_bps = (
            ((micro.mid_price - entry_price) / entry_price) * 10000.0
            if side == "BUY"
            else ((entry_price - micro.mid_price) / entry_price) * 10000.0
        )

        tp_bps = float(getattr(self.config, "tp_bps", 18.0))
        sl_bps = float(getattr(self.config, "sl_bps", 12.0))
        if tp_bps > 0 and unr_bps >= tp_bps:
            return f"TAKE_PROFIT_HIT (+{unr_bps:.1f}bps >= +{tp_bps:.1f}bps)"
        if sl_bps > 0 and unr_bps <= -sl_bps:
            return f"STOP_LOSS_HIT ({unr_bps:.1f}bps <= -{sl_bps:.1f}bps)"

        min_hold = max(0.0, float(getattr(self.config, "min_hold_sec", 2.0)))
        if held_sec < min_hold:
            return None

        trail_arm = max(8.0, tp_bps * 0.5)
        if peak_unr_bps >= trail_arm and unr_bps <= peak_unr_bps * 0.55:
            return f"TRAILING_PROFIT_LOCK (Now={unr_bps:+.1f}bps, Peak={peak_unr_bps:+.1f}bps)"

        if unr_bps > -3.0:
            return None

        if side == "BUY" and micro.ofi_500ms < 0 and micro.obi_l5 < -0.35 and micro.trade_imbalance_500ms < -0.45:
            return f"MICRO_FLOW_FLIP_BEAR (OBI5={micro.obi_l5:+.2f}, TFlow500={micro.trade_imbalance_500ms:+.2f})"
        if side == "SELL" and micro.ofi_500ms > 0 and micro.obi_l5 > 0.35 and micro.trade_imbalance_500ms > 0.45:
            return f"MICRO_FLOW_FLIP_BULL (OBI5={micro.obi_l5:+.2f}, TFlow500={micro.trade_imbalance_500ms:+.2f})"

        return None
