"""
Alpha Engine (Quant + ML Hybrid Meta-Labeling Signal Generator).
1. Quantitative Multi-Regime Strategy generates candidate setups (MeanReversion, VwapBreakout, TrendPullback).
2. ML Meta-Filter (Scikit-learn + XGBoost) evaluates P(TP 1.4% before SL 0.9%) on each Quant setup.
"""

import logging
from dataclasses import dataclass
from typing import Optional, Any

from src.indicators import IndicatorValues
from src.ml_filter import MLMetaFilter
from src.strategy import AdaptiveMultiRegimeStrategy, MarketRegime

log = logging.getLogger("Sikander.Alpha")


@dataclass
class AlphaSignal:
    signal: Optional[str]          # "BUY", "SELL", or None
    quant_setup: str               # "MEAN_REVERSION", "VWAP_BREAKOUT", "TREND_PULLBACK", or "NONE"
    regime: MarketRegime
    ml_probability: float
    ml_approved: bool
    confidence: float
    reason: str


class AlphaEngine:
    """
    Institutional Alpha Engine combining Quantitative Setup Rules with ML Meta-Labeling.
    Never relies on ML alone; Quant rules define structural edge and ML filters low-quality entries.
    """

    def __init__(
        self,
        symbol: str,
        config: Any,
        ml_filter: Optional[MLMetaFilter] = None,
        db: Optional[Any] = None,
    ):
        self.symbol = symbol.upper()
        self.config = config
        self.db = db
        self.ml_filter = ml_filter or MLMetaFilter(
            model_path=getattr(config, "ml_model_path", "models/meta_model.joblib"),
            default_threshold=getattr(config, "ml_confidence_threshold", 0.52),
        )
        self.quant_strategy = AdaptiveMultiRegimeStrategy(config=config, ml_filter=self.ml_filter)

    def detect_regime(self, indicators: IndicatorValues) -> MarketRegime:
        return self.quant_strategy.detect_regime(indicators)

    def generate_signal(
        self,
        close: float,
        indicators: IndicatorValues,
        open_price: Optional[float] = None,
        high: Optional[float] = None,
        low: Optional[float] = None,
        volume: Optional[float] = None,
    ) -> AlphaSignal:
        """
        Evaluates Quant setups and gates them via ML Meta-Filter.
        Persists candidate signal evaluations to TradingDatabase.
        """
        regime = self.quant_strategy.detect_regime(indicators)
        raw_side = self.quant_strategy.evaluate_quant_candidate(
            close=close,
            indicators=indicators,
            open_price=open_price,
            high=high,
            low=low,
            volume=volume,
        )
        setup_name = self.quant_strategy.last_setup_name

        if not raw_side:
            return AlphaSignal(
                signal=None,
                quant_setup="NONE",
                regime=regime,
                ml_probability=0.0,
                ml_approved=False,
                confidence=0.0,
                reason="NO_QUANT_SETUP",
            )

        use_ml = bool(getattr(self.config, "use_ml_filter", True))
        if use_ml and self.ml_filter is not None:
            th = float(getattr(self.config, "ml_confidence_threshold", 0.52))
            regime_code = self.quant_strategy.regime_to_code(regime)
            approved, prob, reason = self.ml_filter.evaluate_trade(
                indicators=indicators,
                close=close,
                volume=volume if volume is not None else 0.0,
                side=raw_side,
                threshold=th,
                regime_code=regime_code,
            )
        else:
            approved, prob, reason = True, 1.0, "QUANT_ONLY (ML filter disabled)"

        if self.db is not None:
            self.db.record_signal(
                symbol=self.symbol,
                quant_setup=setup_name,
                quant_side=raw_side,
                ml_probability=prob,
                approved=approved,
                reason=reason,
                close_price=close,
            )

        if approved:
            log.info(
                f"[{self.symbol}] [ALPHA] APPROVED {raw_side} | Setup={setup_name} | "
                f"Regime={regime.value} | {reason}"
            )
        else:
            log.info(
                f"[{self.symbol}] [ALPHA] VETOED {raw_side} | Setup={setup_name} | "
                f"Regime={regime.value} | {reason}"
            )

        return AlphaSignal(
            signal=raw_side if approved else None,
            quant_setup=setup_name,
            regime=regime,
            ml_probability=prob,
            ml_approved=approved,
            confidence=prob,
            reason=reason,
        )

    def check_regime_exit(
        self,
        side: str,
        setup_name: str,
        indicators: IndicatorValues,
        bars_held: int,
        entry_price: float,
        current_price: float,
    ) -> Optional[str]:
        """Delegates behavior-change / regime-invalidation exit checks to the Quant strategy."""
        return self.quant_strategy.evaluate_regime_exit(
            side=side,
            setup_name=setup_name,
            indicators=indicators,
            bars_held=bars_held,
            entry_price=entry_price,
            current_price=current_price,
        )
