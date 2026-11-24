import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from decimal import Decimal, ROUND_UP, ROUND_DOWN
from enum import Enum
from typing import Optional, Tuple, Any

from src.indicators import IndicatorValues

log = logging.getLogger("Sikander.Strategy")

class MarketRegime(Enum):
    RANGING = "RANGING"       # Low volatility chop (ADX < 20) -> Mean Reversion
    BREAKOUT = "BREAKOUT"     # Volatility expansion (20 <= ADX < 30) -> VWAP Breakout
    TRENDING = "TRENDING"     # Persistent directional trend (ADX >= 30) -> Trend Pullback

@dataclass
class TradeTargets:
    entry_price: float
    take_profit: float
    stop_loss: float
    risk_reward_ratio: float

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
        low: Optional[float] = None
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
        sl_pct_dec = Decimal(str(getattr(self.config, "sl_pct", 0.009)))
        tp_pct_dec = Decimal(str(getattr(self.config, "tp_pct_min", 0.014)))

        if side == "BUY":
            sl_dec = (entry_dec * (Decimal("1") - sl_pct_dec)).quantize(tick_dec, rounding=ROUND_DOWN)
            if vwap_target and vwap_target > entry_price:
                target_diff = (vwap_target - entry_price) / entry_price
                effective_tp = max(target_diff, float(tp_pct_dec))
                tp_dec = (entry_dec * (Decimal("1") + Decimal(str(effective_tp)))).quantize(tick_dec, rounding=ROUND_UP)
            else:
                tp_dec = (entry_dec * (Decimal("1") + tp_pct_dec)).quantize(tick_dec, rounding=ROUND_UP)
        else:
            sl_dec = (entry_dec * (Decimal("1") + sl_pct_dec)).quantize(tick_dec, rounding=ROUND_UP)
            if vwap_target and vwap_target < entry_price:
                target_diff = (entry_price - vwap_target) / entry_price
                effective_tp = max(target_diff, float(tp_pct_dec))
                tp_dec = (entry_dec * (Decimal("1") - Decimal(str(effective_tp)))).quantize(tick_dec, rounding=ROUND_DOWN)
            else:
                tp_dec = (entry_dec * (Decimal("1") - tp_pct_dec)).quantize(tick_dec, rounding=ROUND_DOWN)

        tp = float(tp_dec)
        sl = float(sl_dec)
        potential_profit = abs(tp - entry_price)
        potential_loss = abs(entry_price - sl)
        rrr = (potential_profit / potential_loss) if potential_loss > 0 else 0.0

        return TradeTargets(
            entry_price=entry_price,
            take_profit=tp,
            stop_loss=sl,
            risk_reward_ratio=round(rrr, 2)
        )


class VwapBreakoutStrategy(BaseStrategy):
    """Breakout Strategy (20 <= ADX < 30)."""
    def evaluate_signal(
        self,
        close: float,
        indicators: IndicatorValues,
        open_price: Optional[float] = None,
        high: Optional[float] = None,
        low: Optional[float] = None
    ) -> Optional[str]:
        if not indicators.is_complete:
            return None

        open_p = open_price if open_price is not None else close
        rsi_val = indicators.rsi
        vwap_val = indicators.vwap
        upper_b = indicators.upper_band
        lower_b = indicators.lower_band

        if rsi_val is None or vwap_val is None or upper_b is None or lower_b is None:
            return None

        rsi_min_thresh = getattr(self.config, "rsi_min", 50.0)
        rsi_max_long_thresh = getattr(self.config, "rsi_max_long", 68.0)
        rsi_max_thresh = getattr(self.config, "rsi_max", 50.0)
        rsi_min_short_thresh = getattr(self.config, "rsi_min_short", 32.0)

        # Bullish Breakout
        is_long = (
            close > upper_b and
            close > open_p and
            rsi_val >= rsi_min_thresh and
            rsi_val <= rsi_max_long_thresh and
            close > vwap_val
        )

        # Bearish Breakdown
        is_short = (
            close < lower_b and
            close < open_p and
            rsi_val <= rsi_max_thresh and
            rsi_val >= rsi_min_short_thresh and
            close < vwap_val
        )

        if is_long:
            return "BUY"
        elif is_short:
            return "SELL"
        return None


class MeanReversionStrategy(BaseStrategy):
    """Ranging Market Strategy (ADX < 20). Fades band extremes toward VWAP."""
    def evaluate_signal(
        self,
        close: float,
        indicators: IndicatorValues,
        open_price: Optional[float] = None,
        high: Optional[float] = None,
        low: Optional[float] = None
    ) -> Optional[str]:
        if not indicators.is_complete:
            return None

        open_p = open_price if open_price is not None else close
        low_p = low if low is not None else close
        high_p = high if high is not None else close

        rsi_val = indicators.rsi
        vwap_val = indicators.vwap
        upper_b = indicators.upper_band
        lower_b = indicators.lower_band

        if rsi_val is None or vwap_val is None or upper_b is None or lower_b is None:
            return None

        is_long = (
            (low_p <= lower_b or close <= lower_b) and
            close > open_p and
            rsi_val <= 42.0 and
            close < vwap_val
        )

        is_short = (
            (high_p >= upper_b or close >= upper_b) and
            close < open_p and
            rsi_val >= 58.0 and
            close > vwap_val
        )

        if is_long:
            return "BUY"
        elif is_short:
            return "SELL"
        return None


class TrendPullbackStrategy(BaseStrategy):
    """Institutional Trend Strategy (ADX >= 30) with Macro Direction Alignment."""
    def evaluate_signal(
        self,
        close: float,
        indicators: IndicatorValues,
        open_price: Optional[float] = None,
        high: Optional[float] = None,
        low: Optional[float] = None
    ) -> Optional[str]:
        if not indicators.is_complete:
            return None

        open_p = open_price if open_price is not None else close
        rsi_val = indicators.rsi
        vwap_val = indicators.vwap
        ema_val = indicators.ema
        ema_fast = indicators.ema_fast or ema_val
        macro_val = getattr(indicators, "ema_macro", None) or ema_val
        slope_val = getattr(indicators, "ema_slope", 0.0) or 0.0

        if rsi_val is None or vwap_val is None or ema_val is None:
            return None

        # Macro Direction Gate: Prevents counter-trend dead-cat bounce traps
        is_macro_bull = (ema_val >= macro_val or close >= macro_val) and (slope_val >= 0.0)
        is_macro_bear = (ema_val <= macro_val or close <= macro_val) and (slope_val <= 0.0)

        is_bull_trend = (close > ema_val) and (close >= vwap_val or (ema_fast is not None and ema_fast >= ema_val)) and is_macro_bull
        is_bear_trend = (close < ema_val) and (close <= vwap_val or (ema_fast is not None and ema_fast <= ema_val)) and is_macro_bear

        low_p = low if low is not None else close
        high_p = high if high is not None else close

        is_long = (
            is_bull_trend and
            close > open_p and
            (low_p <= (ema_fast or close) or low_p <= (vwap_val or close)) and
            close >= vwap_val and
            42.0 <= rsi_val <= 58.0
        )

        is_short = (
            is_bear_trend and
            close < open_p and
            (high_p >= (ema_fast or close) or high_p >= (vwap_val or close)) and
            close <= vwap_val and
            42.0 <= rsi_val <= 58.0
        )

        if is_long:
            return "BUY"
        elif is_short:
            return "SELL"
        return None


class AdaptiveMultiRegimeStrategy(BaseStrategy):
    """
    Adaptive Multi-Regime Quantitative Strategy with ML Meta-Filter Integration.
    Classifies market regime and gates candidate setups through the LightGBM Meta-Model.
    """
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
        range_thresh = getattr(self.config, "adx_range_threshold", 20.0)
        trend_thresh = getattr(self.config, "adx_trend_threshold", 30.0)

        if adx_val < range_thresh:
            return MarketRegime.RANGING
        elif adx_val >= trend_thresh:
            return MarketRegime.TRENDING
        else:
            return MarketRegime.BREAKOUT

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

        candidate_signal = None
        if regime == MarketRegime.RANGING:
            candidate_signal = self.mean_reversion_strategy.evaluate_signal(close, indicators, open_price, high, low)
        elif regime == MarketRegime.TRENDING:
            candidate_signal = self.trend_strategy.evaluate_signal(close, indicators, open_price, high, low)
        else:
            candidate_signal = self.breakout_strategy.evaluate_signal(close, indicators, open_price, high, low)

        if not candidate_signal:
            return None

        # Apply Machine Learning Meta-Filter if enabled
        use_ml = getattr(self.config, "use_ml_filter", False)
        if use_ml and self.ml_filter is not None:
            vol = volume if volume is not None else 1.0
            th = getattr(self.config, "ml_confidence_threshold", 0.60)
            approved, confidence, reason = self.ml_filter.evaluate_trade(
                indicators=indicators,
                close=close,
                volume=vol,
                side=candidate_signal,
                threshold=th
            )
            self.last_ml_confidence = confidence
            if not approved:
                log.info(f"[ML META-FILTER] Filtered out {candidate_signal} @ {close:.2f} | Reason: {reason}")
                return None
            else:
                log.info(f"[ML META-FILTER] Approved {candidate_signal} @ {close:.2f} | Reason: {reason}")

        return candidate_signal

    def check_breakeven_trigger(
        self,
        side: str,
        entry_price: float,
        current_price: float,
        current_sl: float,
        tick_size: float
    ) -> Optional[float]:
        trigger_pct = getattr(self.config, "breakeven_trigger_pct", 0.006)
        buffer_pct = getattr(self.config, "breakeven_buffer_pct", 0.0005)
        profit_lock_trigger = getattr(self.config, "profit_lock_trigger_pct", 0.009)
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
