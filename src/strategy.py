import logging
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from decimal import Decimal, ROUND_UP, ROUND_DOWN
from enum import Enum
from typing import Optional, Any, Dict, List, Tuple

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


class BollingerVolEngine(BaseStrategy):
    """
    Engine 1: High-Volatility 20-Bar Bollinger Band Engine (BB_VOL_ENGINE).
    Activates in expanding volatility regimes (atr_ratio >= 1.15 or bb_width_rank >= 0.65)
    and captures fast 5m Bollinger stretches with volume surge and crash protection.
    """

    def evaluate_signal(self, close: float, indicators: IndicatorValues, open_price: Optional[float] = None, high: Optional[float] = None, low: Optional[float] = None, volume: Optional[float] = None) -> Optional[str]:
        if not indicators.is_alpha_ready or indicators.bb_zscore is None:
            return None
        f = indicators.to_alpha_feature_dict()
        if f.get("atr_pct", 0.0) < 0.00095:
            return None
        bb_rank = indicators.bb_width_rank if indicators.bb_width_rank is not None else 0.5
        if not (f.get("atr_ratio", 1.0) >= 1.15 or bb_rank >= 0.65):
            return None
        bb_z = indicators.bb_zscore
        rsi = f.get("rsi", 50.0)
        vol_r = f.get("volume_ratio", 0.0)
        r288 = f.get("ret_288_atr", 0.0)
        slope = f.get("ema_slow_slope_atr", 0.0)
        if bb_z < -1.8 and rsi < 38.5 and vol_r > 1.18 and r288 > -5.0 and slope > -0.35:
            return "BUY"
        if bb_z > 1.8 and rsi > 61.5 and vol_r > 1.18 and r288 < 5.0 and slope < 0.35:
            return "SELL"
        return None


class RSIExhaustionEngine(BaseStrategy):
    """
    Engine 2: Fast 5m RSI Exhaustion Engine (RSI_EXHAUST_ENGINE).
    Captures consecutive-bar exhaustion spikes with rejection wicks without slow 2h/8h lag,
    protected by macro EMA slope filters against runaway one-way waterfalls.
    """

    def evaluate_signal(self, close: float, indicators: IndicatorValues, open_price: Optional[float] = None, high: Optional[float] = None, low: Optional[float] = None, volume: Optional[float] = None) -> Optional[str]:
        if not indicators.is_alpha_ready:
            return None
        f = indicators.to_alpha_feature_dict()
        if f.get("atr_pct", 0.0) < 0.00095:
            return None
        rsi = f.get("rsi", 50.0)
        consec = f.get("consec_bars", 0.0)
        slope = f.get("ema_slow_slope_atr", 0.0)
        if rsi < 34.0 and consec <= -3.0 and f.get("lower_wick", 0.0) > 0.17 and slope > -0.15:
            return "BUY"
        if rsi > 66.0 and consec >= 3.0 and f.get("upper_wick", 0.0) > 0.17 and slope < 0.15:
            return "SELL"
        return None


class EMAAdaptiveEngine(BaseStrategy):
    """
    Engine 3: Fast 5m EMA Adaptive Engine (EMA_STRETCH_ENGINE + EMA_TREND_ENGINE).
      - Mode A (EMA_STRETCH_ENGINE): Snapback when fast EMA20 overextends vs EMA50.
      - Mode B (EMA_TREND_ENGINE): Fast 5m pullback inside strong directional ADX/ret_48 trends,
        gated causally by the parent selector's rolling shadow performance tracker.
    """

    def evaluate_stretch(self, indicators: IndicatorValues) -> Optional[str]:
        if not indicators.is_alpha_ready or indicators.ema20_50_atr is None:
            return None
        f = indicators.to_alpha_feature_dict()
        if f.get("atr_pct", 0.0) < 0.00095:
            return None
        e20_50 = indicators.ema20_50_atr
        e_fast_d = f.get("ema_fast_dist_atr", 0.0)
        body = f.get("body_ratio", 0.0)
        rsi = f.get("rsi", 50.0)
        slope = f.get("ema_slow_slope_atr", 0.0)
        if e20_50 < -1.45 and e_fast_d < -0.95 and body > 0.14 and rsi < 38.5 and slope > -0.35:
            return "BUY"
        if e20_50 > 1.45 and e_fast_d > 0.95 and body < -0.14 and rsi > 61.5 and slope < 0.35:
            return "SELL"
        return None

    def evaluate_trend_pullback(self, indicators: IndicatorValues) -> Optional[str]:
        if not indicators.is_alpha_ready or indicators.ema20_50_atr is None:
            return None
        f = indicators.to_alpha_feature_dict()
        if f.get("atr_pct", 0.0) < 0.00095 or f.get("adx", 0.0) < 30.0:
            return None
        r48 = f.get("ret_48_atr", 0.0)
        slope = f.get("ema_slow_slope_atr", 0.0)
        e20_50 = indicators.ema20_50_atr
        e_fast_d = f.get("ema_fast_dist_atr", 0.0)
        rsi = f.get("rsi", 50.0)
        body = f.get("body_ratio", 0.0)
        if r48 > 1.5 and slope >= 0.15 and e20_50 > 0.4 and e_fast_d < -0.3 and rsi < 48.0 and body > 0.10:
            return "BUY"
        if r48 < -1.5 and slope <= -0.15 and e20_50 < -0.4 and e_fast_d > 0.3 and rsi > 52.0 and body < -0.10:
            return "SELL"
        return None

    def evaluate_signal(self, close: float, indicators: IndicatorValues, open_price: Optional[float] = None, high: Optional[float] = None, low: Optional[float] = None, volume: Optional[float] = None) -> Optional[str]:
        return self.evaluate_stretch(indicators) or self.evaluate_trend_pullback(indicators)


class MFIClimaxEngine(BaseStrategy):
    """
    Engine 4: Money Flow Index (MFI 14) Volume Climax Engine (MFI_CLIMAX_ENGINE).
    Detects volume-weighted capital exhaustion (MFI < 25 / > 75 with volume expansion),
    causally gated by rolling shadow outcome reliability.
    """

    def evaluate_signal(self, close: float, indicators: IndicatorValues, open_price: Optional[float] = None, high: Optional[float] = None, low: Optional[float] = None, volume: Optional[float] = None) -> Optional[str]:
        if not indicators.is_alpha_ready or indicators.mfi is None:
            return None
        f = indicators.to_alpha_feature_dict()
        if f.get("atr_pct", 0.0) < 0.00095:
            return None
        mfi = indicators.mfi
        vol_r = f.get("volume_ratio", 0.0)
        consec = f.get("consec_bars", 0.0)
        r288 = f.get("ret_288_atr", 0.0)
        slope = f.get("ema_slow_slope_atr", 0.0)
        if mfi < 25.0 and vol_r > 1.25 and consec <= -2.0 and r288 > -4.5 and slope > -0.15:
            return "BUY"
        if mfi > 75.0 and vol_r > 1.25 and consec >= 2.0 and r288 < 4.5 and slope < 0.15:
            return "SELL"
        return None


class StochasticMomentumEngine(BaseStrategy):
    """
    Engine 5: Stochastic (14, 3) Momentum Reversal Engine (STOCH_REV_ENGINE).
    Captures fast 5m %K/%D oversold/overbought momentum crosses inside bounded regimes,
    causally gated by rolling shadow outcome reliability.
    """

    def evaluate_signal(self, close: float, indicators: IndicatorValues, open_price: Optional[float] = None, high: Optional[float] = None, low: Optional[float] = None, volume: Optional[float] = None) -> Optional[str]:
        if not indicators.is_alpha_ready or indicators.stoch_k is None or indicators.stoch_d is None:
            return None
        f = indicators.to_alpha_feature_dict()
        if f.get("atr_pct", 0.0) < 0.00095:
            return None
        sk, sd = indicators.stoch_k, indicators.stoch_d
        rsi = f.get("rsi", 50.0)
        r288 = f.get("ret_288_atr", 0.0)
        slope = f.get("ema_slow_slope_atr", 0.0)
        if sk < 20.0 and sk > sd and rsi < 38.0 and r288 > -4.5 and slope > -0.10:
            return "BUY"
        if sk > 80.0 and sk < sd and rsi > 62.0 and r288 < 4.5 and slope < 0.10:
            return "SELL"
        return None


class AdaptiveMultiRegimeStrategy(BaseStrategy):
    """
    Adaptive 6-Dimension Multi-Engine Quant Selector + Optional ML Meta-Filter.
    Dynamically evaluates specialized 5m engines and gates secondary dimensions
    causally by rolling shadow expectancy:
      1. BollingerVolEngine       (BB_VOL_ENGINE)     — High-volatility BB stretch
      2. RSIExhaustionEngine      (RSI_EXHAUST_ENGINE) — 5m candle exhaustion reversal
      3. EMAAdaptiveEngine        (EMA_STRETCH_ENGINE / shadow-gated EMA_TREND_ENGINE)
      4. MFIClimaxEngine          (MFI_CLIMAX_ENGINE) — Shadow-gated volume-weighted MFI
      5. StochasticMomentumEngine (STOCH_REV_ENGINE)  — Shadow-gated Stoch %K/%D cross
      6. VolumeExhaustionStrategy (VOL_EXH_ENGINE)    — Shadow-gated 8h liquidity climax
    """
    SHADOW_WINDOW = 12
    SHADOW_FEE_RT = 0.0008

    def __init__(self, config: Any, ml_filter: Optional[Any] = None):
        super().__init__(config)
        self.breakout_strategy = VwapBreakoutStrategy(config)
        self.mean_reversion_strategy = VwapZMeanReversionStrategy(config)
        self.exhaustion_strategy = VolumeExhaustionStrategy(config)
        self.trend_pullback_strategy = TrendRallyPullbackStrategy(config)
        self.trend_strategy = TrendPullbackStrategy(config)
        self.bollinger_engine = BollingerVolEngine(config)
        self.rsi_engine = RSIExhaustionEngine(config)
        self.ema_engine = EMAAdaptiveEngine(config)
        self.mfi_engine = MFIClimaxEngine(config)
        self.stoch_engine = StochasticMomentumEngine(config)
        self.ml_filter = ml_filter
        self.last_active_regime: Optional[MarketRegime] = None
        self.last_setup_name: str = "NONE"
        self.last_ml_confidence: Optional[float] = None
        self.last_ml_reason: str = ""
        self._shadow_open: Dict[str, Optional[Tuple[str, float, float, float, int]]] = {}
        self._shadow_hist: Dict[str, deque] = {}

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

    def _update_shadow_trackers(self, high: float, low: float, close: float) -> None:
        """Resolves open causal shadow positions bar-by-bar using Risk Engine TP/SL."""
        max_hold = int(getattr(self.config, "max_hold_candles", 48))
        for eng_name in list(self._shadow_open.keys()):
            so = self._shadow_open[eng_name]
            if so is None:
                continue
            s_side, s_entry, s_tp, s_sl, s_bh = so
            s_bh += 1
            s_exit: Optional[float] = None
            if s_side == "BUY":
                if low <= s_sl:
                    s_exit = s_sl
                elif high >= s_tp:
                    s_exit = s_tp
            else:
                if high >= s_sl:
                    s_exit = s_sl
                elif low <= s_tp:
                    s_exit = s_tp
            if s_exit is None and max_hold > 0 and s_bh >= max_hold:
                s_exit = close
            if s_exit is not None:
                gross = (s_exit - s_entry) / s_entry if s_side == "BUY" else (s_entry - s_exit) / s_entry
                net_pct = (gross - self.SHADOW_FEE_RT) * 100.0
                self._shadow_hist.setdefault(eng_name, deque(maxlen=self.SHADOW_WINDOW)).append(net_pct)
                self._shadow_open[eng_name] = None
            else:
                self._shadow_open[eng_name] = (s_side, s_entry, s_tp, s_sl, s_bh)

    def _open_shadow_signal(self, eng_name: str, side: str, close: float) -> None:
        if self._shadow_open.get(eng_name) is not None or close <= 0:
            return
        tp_pct = float(getattr(self.config, "tp_pct_min", 0.014))
        sl_pct = float(getattr(self.config, "sl_pct", 0.009))
        s_tp = close * (1.0 + tp_pct) if side == "BUY" else close * (1.0 - tp_pct)
        s_sl = close * (1.0 - sl_pct) if side == "BUY" else close * (1.0 + sl_pct)
        self._shadow_open[eng_name] = (side, close, s_tp, s_sl, 0)

    def _evaluate_volume_climax(self, indicators: IndicatorValues) -> Optional[str]:
        if not indicators.is_alpha_ready:
            return None
        f = indicators.to_alpha_feature_dict()
        if f.get("atr_pct", 0.0) < 0.00095:
            return None
        slope = f.get("ema_slow_slope_atr", 0.0)
        if f.get("volume_ratio", 0.0) > 1.45 and f.get("range_atr", 0.0) > 1.10:
            if f.get("pos_8h", 0.5) < 0.15 and f.get("rsi", 50.0) < 38.0 and slope > -0.20:
                return "BUY"
            if f.get("pos_8h", 0.5) > 0.85 and f.get("rsi", 50.0) > 62.0 and slope < 0.20:
                return "SELL"
        return None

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
        Evaluates all 6 specialized 5m indicator dimensions (Bollinger, RSI, EMA, MFI,
        Stochastic, VolumeExhaustion), tracks causal shadow reliability, and picks
        the highest-scoring setup matched to current market behavior.
        """
        regime = self.detect_regime(indicators)
        self.last_active_regime = regime

        h_val = high if high is not None else close
        l_val = low if low is not None else close
        self._update_shadow_trackers(high=h_val, low=l_val, close=close)

        if not indicators.is_alpha_ready:
            self.last_setup_name = "NONE"
            return None

        # Ensure slow ATR (96) and BB bandwidth rank (96) buffers are warmed before trading
        min_warmup = min(int(getattr(self.config, "vwap_period", 288)), 96)
        if getattr(indicators, "candle_count", 0) > 0 and indicators.candle_count < min_warmup:
            self.last_setup_name = "NONE"
            return None

        f = indicators.to_alpha_feature_dict()
        bb_rank = indicators.bb_width_rank if indicators.bb_width_rank is not None else 0.5
        is_highvol = f.get("atr_ratio", 1.0) >= 1.15 or bb_rank >= 0.65

        candidates: List[Tuple[str, str, float]] = []

        sig_rsi = self.rsi_engine.evaluate_signal(close, indicators, open_price, high, low, volume)
        if sig_rsi:
            candidates.append(("RSI_EXHAUST_ENGINE", sig_rsi, 1.25 if not is_highvol else 0.90))

        sig_bb = self.bollinger_engine.evaluate_signal(close, indicators, open_price, high, low, volume)
        if sig_bb:
            candidates.append(("BB_VOL_ENGINE", sig_bb, 1.32))

        sig_ema_st = self.ema_engine.evaluate_stretch(indicators)
        if sig_ema_st:
            candidates.append(("EMA_STRETCH_ENGINE", sig_ema_st, 1.15))

        sig_ema_tr = self.ema_engine.evaluate_trend_pullback(indicators)
        if sig_ema_tr:
            candidates.append(("EMA_TREND_ENGINE", sig_ema_tr, 1.40))

        sig_mfi = self.mfi_engine.evaluate_signal(close, indicators, open_price, high, low, volume)
        if sig_mfi:
            candidates.append(("MFI_CLIMAX_ENGINE", sig_mfi, 1.22))

        sig_stoch = self.stoch_engine.evaluate_signal(close, indicators, open_price, high, low, volume)
        if sig_stoch:
            candidates.append(("STOCH_REV_ENGINE", sig_stoch, 1.12))

        sig_volexh = self._evaluate_volume_climax(indicators)
        if sig_volexh:
            candidates.append(("VOL_EXH_ENGINE", sig_volexh, 1.24))

        for cname, cside, _ in candidates:
            self._open_shadow_signal(cname, cside, close)

        shadow_gates = {
            "EMA_TREND_ENGINE": (8, 0.15),
            "MFI_CLIMAX_ENGINE": (5, 0.0),
            "STOCH_REV_ENGINE": (5, 0.0),
            "VOL_EXH_ENGINE": (5, 0.0),
        }

        best_name: Optional[str] = None
        best_side: Optional[str] = None
        best_score = -999.0

        for cname, cside, base_prio in candidates:
            hist = self._shadow_hist.get(cname)
            if cname in shadow_gates:
                req_n, req_avg = shadow_gates[cname]
                if not hist or len(hist) < req_n or (sum(hist) / len(hist)) < req_avg:
                    continue
            sh_bonus = ((sum(hist) / len(hist)) * 0.5) if (hist and len(hist) >= 4) else 0.0
            score = base_prio + sh_bonus
            if score > best_score:
                best_score = score
                best_name = cname
                best_side = cside

        if best_name and best_side:
            self.last_setup_name = best_name
            return best_side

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
        Leaves directional trend trades when held >= 16 bars, underwater (< -0.2%),
        and macro slope + directional indicator decisively reverse against the trade.
        """
        if bars_held < 16 or entry_price <= 0 or not indicators.is_alpha_ready:
            return None
        if setup_name not in ("EMA_TREND_ENGINE", "TREND_BEAR_RALLY", "TREND_BULL_DIP"):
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
