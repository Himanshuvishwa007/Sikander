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
    tp_pct: float = 0.014
    sl_pct: float = 0.009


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
        sl_pct_val = float(getattr(self.config, "sl_pct", 0.009))
        tp_pct_val = float(getattr(self.config, "tp_pct_min", 0.014))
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
        trigger_pct = getattr(self.config, "breakeven_trigger_pct", 0.011)
        buffer_pct = getattr(self.config, "breakeven_buffer_pct", 0.0012)
        profit_lock_trigger = getattr(self.config, "profit_lock_trigger_pct", 0.0125)
        profit_lock_target = getattr(self.config, "profit_lock_target_pct", 0.006)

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


class VolumeExhaustionStrategy(BaseStrategy):
    """
    Quant Dimension 2: Crash-Guarded Volume & Range Exhaustion Fade.
    Fades overextended 5m liquidity spikes at 8h Donchian extremes (pos_8h < 0.14 / > 0.86)
    with RSI exhaustion, minimum ATR fee-coverage floor, and macro EMA slope guard
    so it never catches falling knives during sustained market crashes.
    """

    def evaluate_signal(self, close: float, indicators: IndicatorValues, open_price: Optional[float] = None, high: Optional[float] = None, low: Optional[float] = None, volume: Optional[float] = None) -> Optional[str]:
        if not indicators.is_alpha_ready:
            return None
        f = indicators.to_alpha_feature_dict()
        if f.get("atr_pct", 0.0) < 0.0010:
            return None
        slope = f.get("ema_slow_slope_atr", 0.0)
        if f.get("volume_ratio", 0.0) > 1.5 and f.get("range_atr", 0.0) > 1.15:
            if f.get("pos_8h", 0.5) < 0.14 and f.get("rsi", 50.0) < 38.0 and slope > -0.25:
                return "BUY"
            if f.get("pos_8h", 0.5) > 0.86 and f.get("rsi", 50.0) > 62.0 and slope < 0.25:
                return "SELL"
        return None


class TrendRallyPullbackStrategy(BaseStrategy):
    """
    Quant Dimension 1: Macro Trend Rally/Dip Pullback.
    Captures sustained downtrends by shorting 2h bounces (TREND_BEAR_RALLY)
    and sustained uptrends by buying 2h dips (TREND_BULL_DIP).
    """

    def __init__(self, config: Any):
        super().__init__(config)
        self.last_sub_setup: str = "NONE"

    def evaluate_signal(self, close: float, indicators: IndicatorValues, open_price: Optional[float] = None, high: Optional[float] = None, low: Optional[float] = None, volume: Optional[float] = None) -> Optional[str]:
        if not indicators.is_alpha_ready:
            self.last_sub_setup = "NONE"
            return None
        f = indicators.to_alpha_feature_dict()
        if f.get("atr_pct", 0.0) < 0.0009:
            self.last_sub_setup = "NONE"
            return None

        if (
            f.get("ret_96_atr", 0.0) < -1.5
            and f.get("ema_slow_slope_atr", 0.0) < -0.3
            and f.get("pos_2h", 0.5) > 0.78
            and f.get("ema_fast_dist_atr", 0.0) > 0.3
            and f.get("rsi", 50.0) > 52.0
            and f.get("body_ratio", 0.0) < -0.15
        ):
            self.last_sub_setup = "TREND_BEAR_RALLY"
            return "SELL"

        if (
            f.get("ret_96_atr", 0.0) > 1.5
            and f.get("ema_slow_slope_atr", 0.0) > 0.3
            and f.get("pos_2h", 0.5) < 0.22
            and f.get("ema_fast_dist_atr", 0.0) < -0.3
            and f.get("rsi", 50.0) < 48.0
            and f.get("body_ratio", 0.0) > 0.15
        ):
            self.last_sub_setup = "TREND_BULL_DIP"
            return "BUY"

        self.last_sub_setup = "NONE"
        return None


class VwapZMeanReversionStrategy(BaseStrategy):
    """
    Quant Setup: Statistical VWAP Z-Score Mean Reversion.
    Enters counter-trend reversals when price is stretched beyond +/-1.8 std from VWAP,
    confirmed by RSI extreme and reversal candle body.
    """

    def evaluate_signal(self, close: float, indicators: IndicatorValues, open_price: Optional[float] = None, high: Optional[float] = None, low: Optional[float] = None, volume: Optional[float] = None) -> Optional[str]:
        if not indicators.is_alpha_ready:
            return None
        f = indicators.to_alpha_feature_dict()
        if f.get("atr_pct", 0.0) < 0.0012:
            return None
        z = f.get("vwap_zscore", 0.0)
        rsi_val = f.get("rsi", 50.0)
        body = f.get("body_ratio", 0.0)
        if z < -1.8 and rsi_val < 35.0 and body > 0.10:
            return "BUY"
        if z > 1.8 and rsi_val > 65.0 and body < -0.10:
            return "SELL"
        return None


class AdaptiveMultiRegimeStrategy(BaseStrategy):
    """
    Quantitative Multi-Regime Setup Generator + Optional ML Meta-Filter.
    Routes RANGING regimes to VwapZMeanReversion and BREAKOUT/TRENDING spikes
    to VolumeExhaustionStrategy, then gates candidates through MLMetaFilter.
    """
    def __init__(self, config: Any, ml_filter: Optional[Any] = None):
        super().__init__(config)
        self.breakout_strategy = VwapBreakoutStrategy(config)
        self.mean_reversion_strategy = VwapZMeanReversionStrategy(config)
        self.exhaustion_strategy = VolumeExhaustionStrategy(config)
        self.trend_pullback_strategy = TrendRallyPullbackStrategy(config)
        self.trend_strategy = TrendPullbackStrategy(config)
        self.ml_filter = ml_filter
        self.last_active_regime: Optional[MarketRegime] = None
        self.last_setup_name: str = "NONE"
        self.last_ml_confidence: Optional[float] = None
        self.last_ml_reason: str = ""

    def detect_regime(self, indicators: IndicatorValues) -> MarketRegime:
        adx_val = indicators.adx if indicators.adx is not None else 22.0
        if adx_val < getattr(self.config, "adx_range_threshold", 20.0):
            return MarketRegime.RANGING
        elif adx_val >= getattr(self.config, "adx_trend_threshold", 30.0):
            return MarketRegime.TRENDING
        return MarketRegime.BREAKOUT

    @staticmethod
    def regime_to_code(regime: MarketRegime) -> float:
        if regime == MarketRegime.RANGING:
            return 0.0
        if regime == MarketRegime.BREAKOUT:
            return 1.0
        return 2.0

    def evaluate_quant_candidate(
        self,
        close: float,
        indicators: IndicatorValues,
        open_price: Optional[float] = None,
        high: Optional[float] = None,
        low: Optional[float] = None,
        volume: Optional[float] = None,
    ) -> Optional[str]:
        """
        Evaluates multi-dimensional market behavior setups:
          1. TrendRallyPullback (TREND_BEAR_RALLY / TREND_BULL_DIP) for sustained downtrends/uptrends
          2. VolumeExhaustion (VOLUME_EXHAUSTION_FADE) for liquidity spike capitulations
        """
        regime = self.detect_regime(indicators)
        self.last_active_regime = regime

        sig_trend = self.trend_pullback_strategy.evaluate_signal(close, indicators, open_price, high, low, volume)
        if sig_trend:
            self.last_setup_name = self.trend_pullback_strategy.last_sub_setup
            return sig_trend

        sig_exh = self.exhaustion_strategy.evaluate_signal(close, indicators, open_price, high, low, volume)
        if sig_exh:
            self.last_setup_name = "VOLUME_EXHAUSTION_FADE"
            return sig_exh

        self.last_setup_name = "NONE"
        return None

    def evaluate_regime_exit(
        self,
        side: str,
        setup_name: str,
        indicators: IndicatorValues,
        bars_held: int,
        entry_price: float,
        current_price: float,
    ) -> Optional[str]:
        """
        Behavior-change / regime-invalidation exit:
        Leaves trend-following positions when held >= 16 bars, underwater (< -0.2%),
        and macro slope + directional indicator decisively reverse against the trade.
        """
        if bars_held < 16 or entry_price <= 0 or not indicators.is_alpha_ready:
            return None
        if setup_name not in ("TREND_BEAR_RALLY", "TREND_BULL_DIP"):
            return None

        unr = (current_price - entry_price) / entry_price if side == "BUY" else (entry_price - current_price) / entry_price
        if unr > -0.002:
            return None

        f = indicators.to_alpha_feature_dict()
        if side == "SELL" and f.get("ema_slow_slope_atr", 0.0) > 0.25 and f.get("di_diff", 0.0) > 10.0:
            return f"REGIME_FLIP_BULL (slope={f.get('ema_slow_slope_atr', 0.0):.2f}, di={f.get('di_diff', 0.0):.1f})"
        if side == "BUY" and f.get("ema_slow_slope_atr", 0.0) < -0.25 and f.get("di_diff", 0.0) < -10.0:
            return f"REGIME_FLIP_BEAR (slope={f.get('ema_slow_slope_atr', 0.0):.2f}, di={f.get('di_diff', 0.0):.1f})"
        return None

    def evaluate_signal(self, close: float, indicators: IndicatorValues, open_price: Optional[float] = None, high: Optional[float] = None, low: Optional[float] = None, volume: Optional[float] = None) -> Optional[str]:
        raw_sig = self.evaluate_quant_candidate(close, indicators, open_price, high, low, volume)
        if not raw_sig:
            self.last_ml_confidence = None
            self.last_ml_reason = "NO_QUANT_SETUP"
            return None

        use_ml = getattr(self.config, "use_ml_filter", True)
        if use_ml and self.ml_filter is not None:
            th = getattr(self.config, "ml_confidence_threshold", 0.52)
            regime_code = self.regime_to_code(self.last_active_regime or MarketRegime.BREAKOUT)
            approved, conf, reason = self.ml_filter.evaluate_trade(
                indicators=indicators,
                close=close,
                volume=volume if volume is not None else 0.0,
                side=raw_sig,
                threshold=th,
                regime_code=regime_code,
            )
            self.last_ml_confidence = conf
            self.last_ml_reason = reason
            if not approved:
                return None
            return raw_sig

        self.last_ml_confidence = 1.0
        self.last_ml_reason = "QUANT_ONLY"
        return raw_sig
