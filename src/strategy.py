import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from decimal import Decimal, ROUND_UP, ROUND_DOWN
from enum import Enum
from typing import Optional, Any

from src.indicators import IndicatorValues
from src.ml_signal import MLDirectionalModel, MLPrediction

log = logging.getLogger("Sikander.Strategy")


class MarketRegime(Enum):
    # ML-Native Telemetry States (descriptive only, never blocks ML trades!)
    VOLATILE_EXPANSION = "VOLATILE_EXPANSION"
    TREND_IMPULSE = "TREND_IMPULSE"
    MEAN_REVERSION_STRETCH = "MEAN_REVERSION_STRETCH"
    NEUTRAL = "NEUTRAL"
    # Legacy Enum aliases kept only for legacy comparative backtest compatibility
    RANGING = "RANGING"
    BREAKOUT = "BREAKOUT"
    TRENDING = "TRENDING"


@dataclass
class TradeTargets:
    entry_price: float
    take_profit: float
    stop_loss: float
    risk_reward_ratio: float
    tp_pct: float = 0.015
    sl_pct: float = 0.010


class BaseStrategy(ABC):
    def __init__(self, config: Any):
        self.config = config

    @abstractmethod
    def evaluate_signal(
        self,
        close: float,
        indicators: IndicatorValues,
        open_price: Optional[float] = None,
        high: Optional[float] = None,
        low: Optional[float] = None,
        volume: Optional[float] = None
    ) -> Optional[str]:
        pass

    def calculate_quantity(
        self,
        balance: float,
        price: float,
        step_size: float,
        min_notional: float = 5.0
    ) -> float:
        if price <= 0 or balance <= 0:
            return 0.0

        fraction = getattr(self.config, "wallet_risk_fraction", 1.0)
        leverage = getattr(self.config, "leverage", 3)
        margin_to_use = balance * fraction
        notional = margin_to_use * leverage

        if notional < min_notional:
            return 0.0

        raw_qty = notional / price
        step_dec = Decimal(str(step_size))
        qty_dec = Decimal(str(raw_qty)).quantize(step_dec, rounding=ROUND_DOWN)
        return float(qty_dec)

    def calculate_targets(
        self,
        side: str,
        entry_price: float,
        tick_size: float,
        vwap_target: Optional[float] = None
    ) -> TradeTargets:
        tick_dec = Decimal(str(tick_size))
        entry_dec = Decimal(str(entry_price))
        sl_pct_val = float(getattr(self.config, "sl_pct", 0.010))
        tp_pct_val = float(getattr(self.config, "tp_pct_min", 0.015))
        sl_pct_dec = Decimal(str(sl_pct_val))
        tp_pct_dec = Decimal(str(tp_pct_val))

        if side == "BUY":
            sl_dec = (entry_dec * (Decimal("1") - sl_pct_dec)).quantize(tick_dec, rounding=ROUND_DOWN)
            tp_dec = (entry_dec * (Decimal("1") + tp_pct_dec)).quantize(tick_dec, rounding=ROUND_UP)
        else:
            sl_dec = (entry_dec * (Decimal("1") + sl_pct_dec)).quantize(tick_dec, rounding=ROUND_UP)
            tp_dec = (entry_dec * (Decimal("1") - tp_pct_dec)).quantize(tick_dec, rounding=ROUND_DOWN)

        tp = float(tp_dec)
        sl = float(sl_dec)
        potential_profit = abs(tp - entry_price)
        potential_loss = abs(entry_price - sl)
        rrr = (potential_profit / potential_loss) if potential_loss > 0 else 0.0
        eff_tp_pct = potential_profit / entry_price if entry_price > 0 else tp_pct_val
        eff_sl_pct = potential_loss / entry_price if entry_price > 0 else sl_pct_val

        return TradeTargets(
            entry_price=entry_price,
            take_profit=tp,
            stop_loss=sl,
            risk_reward_ratio=round(rrr, 2),
            tp_pct=eff_tp_pct,
            sl_pct=eff_sl_pct
        )

    def check_breakeven_trigger(
        self,
        side: str,
        entry_price: float,
        current_price: float,
        current_sl: float,
        tick_size: float
    ) -> Optional[float]:
        """2-Stage Trailing Profit Protection (Break-Even + Fee Cushion -> Profit Lock)."""
        trigger_pct = getattr(self.config, "breakeven_trigger_pct", 0.006)
        buffer_pct = getattr(self.config, "breakeven_buffer_pct", 0.0008)
        profit_lock_trigger = getattr(self.config, "profit_lock_trigger_pct", 0.010)
        profit_lock_target = getattr(self.config, "profit_lock_target_pct", 0.004)

        tick_dec = Decimal(str(tick_size))
        entry_dec = Decimal(str(entry_price))

        if side == "BUY":
            gain_pct = (current_price - entry_price) / entry_price
            if gain_pct >= profit_lock_trigger:
                target_sl = float((entry_dec * (Decimal("1") + Decimal(str(profit_lock_target)))).quantize(tick_dec, rounding=ROUND_DOWN))
                if target_sl > current_sl:
                    return target_sl
            elif gain_pct >= trigger_pct:
                target_sl = float((entry_dec * (Decimal("1") + Decimal(str(buffer_pct)))).quantize(tick_dec, rounding=ROUND_DOWN))
                if target_sl > current_sl:
                    return target_sl
        else:
            gain_pct = (entry_price - current_price) / entry_price
            if gain_pct >= profit_lock_trigger:
                target_sl = float((entry_dec * (Decimal("1") - Decimal(str(profit_lock_target)))).quantize(tick_dec, rounding=ROUND_UP))
                if target_sl < current_sl:
                    return target_sl
            elif gain_pct >= trigger_pct:
                target_sl = float((entry_dec * (Decimal("1") - Decimal(str(buffer_pct)))).quantize(tick_dec, rounding=ROUND_UP))
                if target_sl < current_sl:
                    return target_sl

        return None


class MLAlphaStrategy(BaseStrategy):
    """
    Sikander 2.0: Reframed ML-Native Quantitative Strategy.
    Completely replaces legacy rule-assembly (TouchEMA / ADX gates / narrow RSI boxes).
    Uses MLDirectionalModel directly over 28 continuous multi-timeframe features so
    high-volatility breakouts, expansions, and reversals are captured immediately.
    """
    def __init__(self, config: Any, ml_model: Optional[MLDirectionalModel] = None):
        super().__init__(config)
        if ml_model is not None:
            self.ml_model = ml_model
        else:
            model_path = getattr(config, "ml_model_path", "models/ml_alpha_model.joblib")
            threshold = getattr(config, "ml_confidence_threshold", 0.56)
            edge_margin = getattr(config, "ml_edge_margin", 0.03)
            min_atr = getattr(config, "min_atr_pct", 0.0008)
            self.ml_model = MLDirectionalModel(
                model_path=model_path,
                default_threshold=threshold,
                edge_margin=edge_margin,
                min_atr_pct=min_atr
            )
        self.last_active_regime: MarketRegime = MarketRegime.NEUTRAL
        self.last_prediction: Optional[MLPrediction] = None
        self.last_ml_confidence: Optional[float] = None

    def detect_regime(self, indicators: IndicatorValues) -> MarketRegime:
        """
        Descriptive telemetry classifier for logging/monitoring ONLY.
        Unlike the legacy strategy, this does NOT constrain which setups ML can trade.
        """
        feats = indicators.to_alpha_feature_dict() if hasattr(indicators, "to_alpha_feature_dict") else {}
        if not feats:
            return MarketRegime.NEUTRAL

        atr_ratio = feats.get("atr_ratio", 1.0)
        vwap_z = abs(feats.get("vwap_zscore", 0.0))
        adx = feats.get("adx", 20.0)

        if atr_ratio >= 1.25 or feats.get("range_atr", 1.0) >= 1.8:
            return MarketRegime.VOLATILE_EXPANSION
        elif adx >= 28.0:
            return MarketRegime.TREND_IMPULSE
        elif vwap_z >= 1.5:
            return MarketRegime.MEAN_REVERSION_STRETCH
        return MarketRegime.NEUTRAL

    def evaluate_signal(
        self,
        close: float,
        indicators: IndicatorValues,
        open_price: Optional[float] = None,
        high: Optional[float] = None,
        low: Optional[float] = None,
        volume: Optional[float] = None
    ) -> Optional[str]:
        regime = self.detect_regime(indicators)
        self.last_active_regime = regime

        th = getattr(self.config, "ml_confidence_threshold", 0.56)
        margin = getattr(self.config, "ml_edge_margin", 0.03)

        pred = self.ml_model.predict_action(
            indicators=indicators,
            threshold=th,
            edge_margin=margin
        )
        self.last_prediction = pred
        self.last_ml_confidence = pred.confidence

        if pred.signal:
            log.info(f"[ML-ALPHA] Signal={pred.signal} @ {close:.2f} | State={regime.value} | {pred.reason}")

        return pred.signal


# ==============================================================================
# Legacy Rule-Based Strategies (Retained strictly as baseline benchmark for backtest.py)
# ==============================================================================

class VwapBreakoutStrategy(BaseStrategy):
    def evaluate_signal(self, close: float, indicators: IndicatorValues, open_price: Optional[float] = None, high: Optional[float] = None, low: Optional[float] = None, volume: Optional[float] = None) -> Optional[str]:
        if not indicators.is_complete:
            return None
        open_p = open_price if open_price is not None else close
        rsi_val, vwap_val, upper_b, lower_b = indicators.rsi, indicators.vwap, indicators.upper_band, indicators.lower_band
        if rsi_val is None or vwap_val is None or upper_b is None or lower_b is None:
            return None
        if close > upper_b and close > open_p and getattr(self.config, "rsi_min", 50.0) <= rsi_val <= getattr(self.config, "rsi_max_long", 68.0) and close > vwap_val:
            return "BUY"
        if close < lower_b and close < open_p and getattr(self.config, "rsi_min_short", 32.0) <= rsi_val <= getattr(self.config, "rsi_max", 50.0) and close < vwap_val:
            return "SELL"
        return None


class MeanReversionStrategy(BaseStrategy):
    def evaluate_signal(self, close: float, indicators: IndicatorValues, open_price: Optional[float] = None, high: Optional[float] = None, low: Optional[float] = None, volume: Optional[float] = None) -> Optional[str]:
        if not indicators.is_complete:
            return None
        open_p = open_price if open_price is not None else close
        low_p = low if low is not None else close
        high_p = high if high is not None else close
        rsi_val, vwap_val, upper_b, lower_b = indicators.rsi, indicators.vwap, indicators.upper_band, indicators.lower_band
        if rsi_val is None or vwap_val is None or upper_b is None or lower_b is None:
            return None
        if (low_p <= lower_b or close <= lower_b) and close > open_p and rsi_val <= 42.0 and close < vwap_val:
            return "BUY"
        if (high_p >= upper_b or close >= upper_b) and close < open_p and rsi_val >= 58.0 and close > vwap_val:
            return "SELL"
        return None


class TrendPullbackStrategy(BaseStrategy):
    def evaluate_signal(self, close: float, indicators: IndicatorValues, open_price: Optional[float] = None, high: Optional[float] = None, low: Optional[float] = None, volume: Optional[float] = None) -> Optional[str]:
        if not indicators.is_complete:
            return None
        open_p = open_price if open_price is not None else close
        rsi_val, vwap_val, ema_val = indicators.rsi, indicators.vwap, indicators.ema
        ema_fast = indicators.ema_fast or ema_val
        macro_val = getattr(indicators, "ema_macro", None) or ema_val
        slope_val = getattr(indicators, "ema_slope", 0.0) or 0.0
        if rsi_val is None or vwap_val is None or ema_val is None:
            return None
        is_macro_bull = (ema_val >= macro_val or close >= macro_val) and (slope_val >= 0.0)
        is_macro_bear = (ema_val <= macro_val or close <= macro_val) and (slope_val <= 0.0)
        low_p = low if low is not None else close
        high_p = high if high is not None else close
        if close > ema_val and (close >= vwap_val or (ema_fast is not None and ema_fast >= ema_val)) and is_macro_bull and close > open_p and (low_p <= (ema_fast or close) or low_p <= (vwap_val or close)) and close >= vwap_val and 42.0 <= rsi_val <= 58.0:
            return "BUY"
        if close < ema_val and (close <= vwap_val or (ema_fast is not None and ema_fast <= ema_val)) and is_macro_bear and close < open_p and (high_p >= (ema_fast or close) or high_p >= (vwap_val or close)) and close <= vwap_val and 42.0 <= rsi_val <= 58.0:
            return "SELL"
        return None


class AdaptiveMultiRegimeStrategy(BaseStrategy):
    """Legacy Rules Baseline Strategy kept solely for comparative backtesting."""
    def __init__(self, config: Any, ml_filter: Optional[Any] = None):
        super().__init__(config)
        self.breakout_strategy = VwapBreakoutStrategy(config)
        self.mean_reversion_strategy = MeanReversionStrategy(config)
        self.trend_strategy = TrendPullbackStrategy(config)
        self.ml_filter = ml_filter
        self.last_active_regime: Optional[MarketRegime] = None
        self.last_ml_confidence: Optional[float] = None

    def detect_regime(self, indicators: IndicatorValues) -> MarketRegime:
        adx_val = indicators.adx if indicators.adx is not None else 22.0
        if adx_val < getattr(self.config, "adx_range_threshold", 20.0):
            return MarketRegime.RANGING
        elif adx_val >= getattr(self.config, "adx_trend_threshold", 30.0):
            return MarketRegime.TRENDING
        return MarketRegime.BREAKOUT

    def evaluate_signal(self, close: float, indicators: IndicatorValues, open_price: Optional[float] = None, high: Optional[float] = None, low: Optional[float] = None, volume: Optional[float] = None) -> Optional[str]:
        regime = self.detect_regime(indicators)
        self.last_active_regime = regime
        if regime == MarketRegime.RANGING:
            return self.mean_reversion_strategy.evaluate_signal(close, indicators, open_price, high, low)
        elif regime == MarketRegime.TRENDING:
            return self.trend_strategy.evaluate_signal(close, indicators, open_price, high, low)
        return self.breakout_strategy.evaluate_signal(close, indicators, open_price, high, low)
