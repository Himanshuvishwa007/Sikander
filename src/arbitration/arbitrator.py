"""
Signal Arbitration Engine — Expected Edge, Confidence & Conflict Resolution.
Reconciles simultaneous candidate signals from Momentum, Mean Reversion, and Statistical
alphas combined with Calibrated LightGBM probabilities, computes net-of-cost Expected Edge
under Hybrid Maker GTX vs Taker Market execution, and rejects unresolved conflicts.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any

from src.alpha.alpha_engine import CandidateSignal
from src.microstructure.features import MicrostructureFeatures
from src.ml.lgbm_engine import MLPredictionResult


@dataclass(frozen=True)
class ArbitratedDecision:
    approved: bool
    side: Optional[str]
    source: str
    execution_mode: str            # "MAKER_GTX", "TAKER_MARKET", or "NONE"
    confidence: float
    gross_edge_bps: float
    expected_net_edge_bps: float
    conflict_detected: bool
    reason: str


class SignalArbitrator:
    """Evaluates conflicting signals, fee/spread impact, and picks optimal execution style."""

    def __init__(self, config: Any):
        self.config = config

    def _compute_execution_mode_and_net_edge(
        self,
        gross_edge_bps: float,
        confidence: float,
        spread_bps: float,
    ) -> Tuple[str, float]:
        pref = str(getattr(self.config, "execution_mode", "hybrid")).lower()
        maker_fee = float(getattr(self.config, "maker_fee_bps", 7.0))
        taker_fee = float(getattr(self.config, "taker_fee_bps", 10.0))
        min_edge = float(getattr(self.config, "min_net_edge_bps", 1.5))
        use_ml = bool(getattr(self.config, "use_ml_filter", True))

        net_maker = gross_edge_bps - maker_fee
        net_taker = gross_edge_bps - taker_fee - spread_bps

        if pref == "maker_gtx":
            return "MAKER_GTX", net_maker
        if pref == "taker_market":
            return "TAKER_MARKET", net_taker

        # Without ML filter, hybrid mode strictly uses maker entries only (no probability-gated taker orders)
        if not use_ml:
            return "MAKER_GTX", net_maker

        # Hybrid Edge-Gated: use TAKER_MARKET only on high-conviction urgency clearing spread+taker fees
        if confidence >= 0.65 and net_taker >= min_edge + 1.5:
            return "TAKER_MARKET", net_taker
        return "MAKER_GTX", net_maker

    def arbitrate(
        self,
        candidates: List[CandidateSignal],
        ml_results: Dict[int, MLPredictionResult],
        micro: MicrostructureFeatures,
    ) -> ArbitratedDecision:
        if not candidates:
            return ArbitratedDecision(
                approved=False, side=None, source="NONE", execution_mode="NONE",
                confidence=0.0, gross_edge_bps=0.0, expected_net_edge_bps=0.0,
                conflict_detected=False, reason="NO_CANDIDATE_SIGNALS",
            )

        min_net_edge = float(getattr(self.config, "min_net_edge_bps", 1.5))
        conflict_margin = float(getattr(self.config, "conflict_edge_margin_bps", 2.0))
        use_ml = bool(getattr(self.config, "use_ml_filter", True))

        buy_entries: List[Tuple[CandidateSignal, Optional[MLPredictionResult], str, float]] = []
        sell_entries: List[Tuple[CandidateSignal, Optional[MLPredictionResult], str, float]] = []

        for idx, cand in enumerate(candidates):
            if use_ml:
                ml_res = ml_results.get(idx)
                if ml_res is None:
                    ml_res = MLPredictionResult(0.55, cand.expected_edge_bps, True, False, "NO_ML")
                if ml_res.calibrated and not ml_res.approved:
                    continue
                gross_edge = ml_res.expected_edge_bps if ml_res.calibrated else cand.expected_edge_bps
                conf_for_mode = ml_res.probability
            else:
                ml_res = None
                gross_edge = cand.expected_edge_bps
                conf_for_mode = 0.0

            exec_mode, net_edge = self._compute_execution_mode_and_net_edge(
                gross_edge_bps=gross_edge,
                confidence=conf_for_mode,
                spread_bps=micro.spread_bps,
            )
            if net_edge < min_net_edge:
                continue

            entry = (cand, ml_res, exec_mode, net_edge)
            if cand.side == "BUY":
                buy_entries.append(entry)
            else:
                sell_entries.append(entry)

        if not buy_entries and not sell_entries:
            return ArbitratedDecision(
                approved=False, side=None, source="NONE", execution_mode="NONE",
                confidence=0.0, gross_edge_bps=0.0, expected_net_edge_bps=0.0,
                conflict_detected=False, reason="EDGE_OR_ML_BELOW_THRESHOLD",
            )

        # Aggregate weighted score per side; boost slightly on multi-alpha consensus
        def _side_best(entries: List[Tuple[CandidateSignal, Optional[MLPredictionResult], str, float]]):
            if use_ml:
                entries_sorted = sorted(entries, key=lambda x: x[3] * (x[1].probability if x[1] else 0.55), reverse=True)
            else:
                entries_sorted = sorted(entries, key=lambda x: (x[3], x[0].raw_score), reverse=True)
            top_cand, top_ml, top_mode, top_net = entries_sorted[0]
            consensus_bonus = 1.0 * (len(entries_sorted) - 1)
            return top_cand, top_ml, top_mode, top_net + consensus_bonus, "+".join(e[0].source for e in entries_sorted)

        conflict = bool(buy_entries and sell_entries)
        if conflict:
            b_best = _side_best(buy_entries)
            s_best = _side_best(sell_entries)
            edge_gap = abs(b_best[3] - s_best[3])
            if edge_gap < conflict_margin:
                return ArbitratedDecision(
                    approved=False, side=None, source="CONFLICT", execution_mode="NONE",
                    confidence=0.0, gross_edge_bps=0.0, expected_net_edge_bps=0.0,
                    conflict_detected=True,
                    reason=f"SIGNAL_CONFLICT (BUY {b_best[3]:.2f}bps vs SELL {s_best[3]:.2f}bps, gap<{conflict_margin:.1f})",
                )
            chosen = b_best if b_best[3] > s_best[3] else s_best
        else:
            chosen = _side_best(buy_entries) if buy_entries else _side_best(sell_entries)

        top_cand, top_ml, top_mode, eff_net, combined_src = chosen
        gross = top_ml.expected_edge_bps if (use_ml and top_ml and top_ml.calibrated) else top_cand.expected_edge_bps
        out_conf = top_ml.probability if (use_ml and top_ml is not None) else 0.0
        ml_tag = f"P={out_conf*100:.1f}%" if use_ml else "ML=OFF"
        return ArbitratedDecision(
            approved=True,
            side=top_cand.side,
            source=combined_src,
            execution_mode=top_mode,
            confidence=out_conf,
            gross_edge_bps=gross,
            expected_net_edge_bps=eff_net,
            conflict_detected=conflict,
            reason=f"ARB_OK ({combined_src} | {top_mode} | NetEdge={eff_net:+.2f}bps | {ml_tag})",
        )
