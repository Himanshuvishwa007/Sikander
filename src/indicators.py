from dataclasses import dataclass
from typing import Optional, List, Dict, Any
from collections import deque
import math

@dataclass
class IndicatorValues:
    """Calculated technical indicator values at candle close."""
    vwap: Optional[float]
    vwap_std: Optional[float]
    upper_band: Optional[float]
    lower_band: Optional[float]
    rsi: Optional[float]
    adx: Optional[float]
    atr: Optional[float]
    ema: Optional[float]            # EMA 200 (Baseline)
    ema_fast: Optional[float] = None # EMA 20 (Pullback zone)
    ema_macro: Optional[float] = None # EMA 288 (24h higher-timeframe baseline)
    ema_slope: Optional[float] = None # EMA slope over 12 candles

    @property
    def is_complete(self) -> bool:
        """Returns True if core indicators are ready."""
        return (
            self.vwap is not None and
            self.upper_band is not None and
            self.lower_band is not None and
            self.rsi is not None and
            self.adx is not None
        )

    def to_feature_dict(self, close: float, volume: float) -> Dict[str, float]:
        """
        Extracts stationary, normalized features for Machine Learning inference.
        All features are relative/ratio-based to remain invariant across price levels.
        """
        if not self.is_complete or not self.atr or self.atr <= 0:
            return {}

        vwap_delta_atr = (close - self.vwap) / self.atr if self.vwap else 0.0
        upper_dist_atr = (self.upper_band - close) / self.atr if self.upper_band else 0.0
        lower_dist_atr = (close - self.lower_band) / self.atr if self.lower_band else 0.0
        band_width_pct = ((self.upper_band - self.lower_band) / self.vwap) if (self.upper_band and self.vwap) else 0.0

        ema_fast_dist_atr = (close - self.ema_fast) / self.atr if self.ema_fast else 0.0
        ema_slow_dist_atr = (close - self.ema) / self.atr if self.ema else 0.0
        ema_macro_dist_atr = (close - self.ema_macro) / self.atr if self.ema_macro else 0.0
        ema_slope_norm = (self.ema_slope / self.atr) if self.ema_slope is not None else 0.0

        return {
            "rsi": self.rsi if self.rsi is not None else 50.0,
            "adx": self.adx if self.adx is not None else 20.0,
            "atr_pct": (self.atr / close) if close > 0 else 0.0,
            "vwap_delta_atr": vwap_delta_atr,
            "upper_dist_atr": upper_dist_atr,
            "lower_dist_atr": lower_dist_atr,
            "band_width_pct": band_width_pct,
            "ema_fast_dist_atr": ema_fast_dist_atr,
            "ema_slow_dist_atr": ema_slow_dist_atr,
            "ema_macro_dist_atr": ema_macro_dist_atr,
            "ema_slope_norm": ema_slope_norm,
        }


class IndicatorTracker:
    """Stateful, rolling technical indicator engine."""
    def __init__(
        self,
        vwap_period: int = 288,
        band_multiplier: float = 1.5,
        rsi_period: int = 14,
        adx_period: int = 14,
        ema_period: int = 200,
        ema_fast_period: int = 20,
        ema_macro_period: int = 288,
        ema_slope_lookback: int = 12
    ):
        self.vwap_period = vwap_period
        self.band_multiplier = band_multiplier
        self.rsi_period = rsi_period
        self.adx_period = adx_period
        self.ema_period = ema_period
        self.ema_fast_period = ema_fast_period
        self.ema_macro_period = ema_macro_period
        self.ema_slope_lookback = ema_slope_lookback

        # Rolling buffers
        self.vwap_queue: deque = deque(maxlen=vwap_period)
        self.close_queue: deque = deque(maxlen=vwap_period)
        self.rsi_queue: deque = deque(maxlen=rsi_period)
        self.tr_queue: deque = deque(maxlen=adx_period)
        self.plus_dm_queue: deque = deque(maxlen=adx_period)
        self.minus_dm_queue: deque = deque(maxlen=adx_period)
        self.ema_history: deque = deque(maxlen=ema_slope_lookback + 1)

        self.vwap_pv_sum: float = 0.0
        self.vwap_vol_sum: float = 0.0

        # State tracking
        self.prev_close: Optional[float] = None
        self.prev_high: Optional[float] = None
        self.prev_low: Optional[float] = None

        self.alpha_ema = 2.0 / (ema_period + 1.0)
        self.alpha_ema_fast = 2.0 / (ema_fast_period + 1.0)
        self.alpha_ema_macro = 2.0 / (ema_macro_period + 1.0)

        self.ema: Optional[float] = None
        self.ema_fast: Optional[float] = None
        self.ema_macro: Optional[float] = None
        self.candle_count = 0

    def update(
        self,
        close: float,
        volume: float,
        high: Optional[float] = None,
        low: Optional[float] = None,
        open_price: Optional[float] = None
    ) -> IndicatorValues:
        self.candle_count += 1
        high = high if high is not None else close
        low = low if low is not None else close

        self.close_queue.append(close)

        # 1. Rolling VWAP
        pv = close * volume
        if len(self.vwap_queue) == self.vwap_queue.maxlen:
            old_pv, old_vol = self.vwap_queue[0]
            self.vwap_pv_sum -= old_pv
            self.vwap_vol_sum -= old_vol

        self.vwap_queue.append((pv, volume))
        self.vwap_pv_sum += pv
        self.vwap_vol_sum += volume
        vwap = (self.vwap_pv_sum / self.vwap_vol_sum) if self.vwap_vol_sum > 0 else close

        # 2. VWAP Volatility Bands
        if len(self.close_queue) >= 20:
            mean = sum(self.close_queue) / len(self.close_queue)
            variance = sum((x - mean) ** 2 for x in self.close_queue) / len(self.close_queue)
            vwap_std = math.sqrt(variance)
            upper_band = vwap + (self.band_multiplier * vwap_std)
            lower_band = vwap - (self.band_multiplier * vwap_std)
        else:
            vwap_std = None
            upper_band = None
            lower_band = None

        # 3. RSI
        rsi: Optional[float] = None
        if self.prev_close is not None:
            change = close - self.prev_close
            self.rsi_queue.append(change)
            if len(self.rsi_queue) == self.rsi_period:
                gains = sum(x for x in self.rsi_queue if x > 0)
                losses = abs(sum(x for x in self.rsi_queue if x < 0))
                if losses == 0:
                    rsi = 100.0
                elif gains == 0:
                    rsi = 0.0
                else:
                    rsi = 100.0 - (100.0 / (1.0 + (gains / losses)))

        # 4. ADX & ATR
        adx: Optional[float] = None
        atr: Optional[float] = None
        if self.prev_close is not None and self.prev_high is not None and self.prev_low is not None:
            tr = max(
                high - low,
                abs(high - self.prev_close),
                abs(low - self.prev_close)
            )
            self.tr_queue.append(tr)
            atr = sum(self.tr_queue) / len(self.tr_queue)

            up_move = high - self.prev_high
            down_move = self.prev_low - low
            plus_dm = up_move if (up_move > down_move and up_move > 0) else 0.0
            minus_dm = down_move if (down_move > up_move and down_move > 0) else 0.0

            self.plus_dm_queue.append(plus_dm)
            self.minus_dm_queue.append(minus_dm)

            if len(self.tr_queue) == self.adx_period:
                tr_sum = sum(self.tr_queue) + 1e-9
                plus_di = 100.0 * (sum(self.plus_dm_queue) / tr_sum)
                minus_di = 100.0 * (sum(self.minus_dm_queue) / tr_sum)
                di_sum = plus_di + minus_di + 1e-9
                dx = 100.0 * abs(plus_di - minus_di) / di_sum
                adx = dx

        # 5. Incremental EMAs
        if self.ema is None:
            self.ema = close
        else:
            self.ema += self.alpha_ema * (close - self.ema)

        if self.ema_fast is None:
            self.ema_fast = close
        else:
            self.ema_fast += self.alpha_ema_fast * (close - self.ema_fast)

        if self.ema_macro is None:
            self.ema_macro = close
        else:
            self.ema_macro += self.alpha_ema_macro * (close - self.ema_macro)

        self.ema_history.append(self.ema)
        if len(self.ema_history) > self.ema_slope_lookback:
            ema_slope = self.ema - self.ema_history[0]
        else:
            ema_slope = 0.0

        self.prev_close = close
        self.prev_high = high
        self.prev_low = low

        return IndicatorValues(
            vwap=vwap,
            vwap_std=vwap_std,
            upper_band=upper_band,
            lower_band=lower_band,
            rsi=rsi,
            adx=adx,
            atr=atr,
            ema=self.ema,
            ema_fast=self.ema_fast,
            ema_macro=self.ema_macro,
            ema_slope=ema_slope
        )

    def warmup(self, klines: List[Any]) -> IndicatorValues:
        """
        Feeds historical klines to warm up indicators.
        Klines format follows Binance Futures format:
        [open_time, open, high, low, close, volume, ...] or dict format.
        """
        last_val = IndicatorValues(
            vwap=None, vwap_std=None, upper_band=None, lower_band=None,
            rsi=None, adx=None, atr=None, ema=None, ema_fast=None,
            ema_macro=None, ema_slope=None
        )
        for k in klines:
            if isinstance(k, (list, tuple)):
                open_p = float(k[1])
                high = float(k[2])
                low = float(k[3])
                close = float(k[4])
                volume = float(k[5])
            elif isinstance(k, dict):
                open_p = float(k.get("open", k.get("o", 0.0)))
                high = float(k.get("high", k.get("h", 0.0)))
                low = float(k.get("low", k.get("l", 0.0)))
                close = float(k.get("close", k.get("c", 0.0)))
                volume = float(k.get("volume", k.get("v", 0.0)))
            else:
                continue

            last_val = self.update(
                close=close,
                volume=volume,
                high=high,
                low=low,
                open_price=open_p
            )
        return last_val
