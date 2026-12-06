from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
from collections import deque
import math


ALPHA_FEATURE_COLUMNS: List[str] = [
    "atr_pct",
    "rsi",
    "rsi_slope_3",
    "adx",
    "di_diff",
    "atr_ratio",
    "atr_rank_24h",
    "range_atr",
    "body_ratio",
    "upper_wick",
    "lower_wick",
    "volume_ratio",
    "consec_bars",
    "ret_1_atr",
    "ret_3_atr",
    "ret_12_atr",
    "ret_48_atr",
    "ret_96_atr",
    "ret_288_atr",
    "vwap_zscore",
    "band_width_pct",
    "pos_2h",
    "pos_8h",
    "pos_24h",
    "ema_fast_dist_atr",
    "ema_slow_dist_atr",
    "ema_fast_slope_atr",
    "ema_slow_slope_atr",
]


@dataclass
class IndicatorValues:
    """Calculated technical and microstructure indicator values at candle close."""
    vwap: Optional[float]
    vwap_std: Optional[float]
    upper_band: Optional[float]
    lower_band: Optional[float]
    rsi: Optional[float]
    adx: Optional[float]
    atr: Optional[float]
    ema: Optional[float]             # EMA 200 (Slow Baseline)
    ema_fast: Optional[float] = None # EMA 20 (Fast Momentum)
    ema_mid: Optional[float] = None  # EMA 50 (Medium Momentum Baseline)
    ema_macro: Optional[float] = None # EMA 288 (24h Baseline)
    ema_slope: Optional[float] = None # EMA 200 slope over 12 candles
    bb_mid: Optional[float] = None
    bb_upper: Optional[float] = None
    bb_lower: Optional[float] = None
    bb_zscore: Optional[float] = None
    bb_width_rank: Optional[float] = None
    ema20_50_atr: Optional[float] = None
    ema50_slope_atr: Optional[float] = None
    stoch_k: Optional[float] = None
    stoch_d: Optional[float] = None
    mfi: Optional[float] = None
    candle_count: int = 0
    alpha_features: Dict[str, float] = field(default_factory=dict)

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

    @property
    def is_alpha_ready(self) -> bool:
        """Returns True if the full 28-feature ML Alpha vector is populated."""
        return self.is_complete and len(self.alpha_features) == len(ALPHA_FEATURE_COLUMNS)

    def to_alpha_feature_dict(self) -> Dict[str, float]:
        """Returns the 28-feature stationary multi-timeframe vector for MLAlphaStrategy."""
        return dict(self.alpha_features)

    def to_feature_dict(self, close: float, volume: float) -> Dict[str, float]:
        """
        Legacy 11-feature normalized extractor retained for comparative baseline compatibility.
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
    """
    Stateful, O(1) incremental technical & microstructure feature engine.
    Computes rolling multi-timeframe features strictly causally on every candle close.
    """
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

        # Rolling O(1) buffers
        self.vwap_queue: deque = deque(maxlen=vwap_period)
        self.close_queue: deque = deque(maxlen=vwap_period)
        self.high_queue: deque = deque(maxlen=vwap_period)
        self.low_queue: deque = deque(maxlen=vwap_period)
        self.rsi_queue: deque = deque(maxlen=rsi_period)
        self.rsi_hist: deque = deque(maxlen=4)
        self.tr_queue: deque = deque(maxlen=adx_period)
        self.tr_slow_queue: deque = deque(maxlen=96)
        self.atr_hist: deque = deque(maxlen=vwap_period)
        self.plus_dm_queue: deque = deque(maxlen=adx_period)
        self.minus_dm_queue: deque = deque(maxlen=adx_period)
        self.vol_queue: deque = deque(maxlen=20)
        self.bb_queue: deque = deque(maxlen=20)
        self.bb_width_hist: deque = deque(maxlen=96)
        self.stoch_high_q: deque = deque(maxlen=14)
        self.stoch_low_q: deque = deque(maxlen=14)
        self.stoch_k_q: deque = deque(maxlen=3)
        self.mfi_pos_q: deque = deque(maxlen=14)
        self.mfi_neg_q: deque = deque(maxlen=14)
        self.prev_tp: Optional[float] = None
        self.ema_fast_history: deque = deque(maxlen=7)
        self.ema_mid_history: deque = deque(maxlen=7)
        self.ema_history: deque = deque(maxlen=ema_slope_lookback + 1)

        # Running sums for O(1) variance/mean updates
        self.vwap_pv_sum: float = 0.0
        self.vwap_vol_sum: float = 0.0
        self.close_sum: float = 0.0
        self.close_sq_sum: float = 0.0
        self.bb_sum: float = 0.0
        self.bb_sq_sum: float = 0.0
        self.vol_sma_sum: float = 0.0
        self.tr14_sum: float = 0.0
        self.tr96_sum: float = 0.0
        self.pdm_sum: float = 0.0
        self.mdm_sum: float = 0.0

        # State tracking
        self.prev_close: Optional[float] = None
        self.prev_high: Optional[float] = None
        self.prev_low: Optional[float] = None
        self.consec_bars: int = 0

        self.alpha_ema = 2.0 / (ema_period + 1.0)
        self.alpha_ema_fast = 2.0 / (ema_fast_period + 1.0)
        self.alpha_ema_mid = 2.0 / (50.0 + 1.0)
        self.alpha_ema_macro = 2.0 / (ema_macro_period + 1.0)

        self.ema: Optional[float] = None
        self.ema_fast: Optional[float] = None
        self.ema_mid: Optional[float] = None
        self.ema_macro: Optional[float] = None
        self.candle_count: int = 0

    def update(
        self,
        close: float,
        volume: float,
        high: Optional[float] = None,
        low: Optional[float] = None,
        open_price: Optional[float] = None
    ) -> IndicatorValues:
        self.candle_count += 1
        open_p = open_price if open_price is not None else close
        high = high if high is not None else close
        low = low if low is not None else close

        # Update consecutive directional candle streak
        if close > open_p:
            self.consec_bars = self.consec_bars + 1 if self.consec_bars > 0 else 1
        elif close < open_p:
            self.consec_bars = self.consec_bars - 1 if self.consec_bars < 0 else -1
        else:
            self.consec_bars = 0

        # 1. O(1) Close & Range Buffers
        if len(self.close_queue) == self.close_queue.maxlen:
            old_c = self.close_queue[0]
            self.close_sum -= old_c
            self.close_sq_sum -= old_c * old_c
        self.close_queue.append(close)
        self.high_queue.append(high)
        self.low_queue.append(low)
        self.close_sum += close
        self.close_sq_sum += close * close

        # 2. O(1) Volume SMA
        if len(self.vol_queue) == self.vol_queue.maxlen:
            self.vol_sma_sum -= self.vol_queue[0]
        self.vol_queue.append(volume)
        self.vol_sma_sum += volume

        # 3. O(1) Rolling VWAP
        pv = close * volume
        if len(self.vwap_queue) == self.vwap_queue.maxlen:
            old_pv, old_vol = self.vwap_queue[0]
            self.vwap_pv_sum -= old_pv
            self.vwap_vol_sum -= old_vol
        self.vwap_queue.append((pv, volume))
        self.vwap_pv_sum += pv
        self.vwap_vol_sum += volume
        vwap = (self.vwap_pv_sum / self.vwap_vol_sum) if self.vwap_vol_sum > 0 else close

        # 4. O(1) VWAP Volatility Bands
        nc = len(self.close_queue)
        if nc >= 20:
            mean = self.close_sum / nc
            variance = max(0.0, (self.close_sq_sum / nc) - (mean * mean))
            vwap_std = math.sqrt(variance)
            upper_band = vwap + (self.band_multiplier * vwap_std)
            lower_band = vwap - (self.band_multiplier * vwap_std)
        else:
            vwap_std = None
            upper_band = None
            lower_band = None

        # 5. RSI & RSI Slope
        rsi: Optional[float] = None
        if self.prev_close is not None:
            self.rsi_queue.append(close - self.prev_close)
            if len(self.rsi_queue) == self.rsi_period:
                gains = sum(x for x in self.rsi_queue if x > 0)
                losses = abs(sum(x for x in self.rsi_queue if x < 0))
                if losses == 0:
                    rsi = 100.0
                elif gains == 0:
                    rsi = 0.0
                else:
                    rsi = 100.0 - (100.0 / (1.0 + (gains / losses)))
        if rsi is not None:
            self.rsi_hist.append(rsi)

        # 6. O(1) ADX, +DI/-DI Diff, Fast & Slow ATR
        adx: Optional[float] = None
        atr: Optional[float] = None
        atr_slow: Optional[float] = None
        di_diff: float = 0.0
        if self.prev_close is not None and self.prev_high is not None and self.prev_low is not None:
            tr = max(
                high - low,
                abs(high - self.prev_close),
                abs(low - self.prev_close)
            )
            if len(self.tr_queue) == self.tr_queue.maxlen:
                self.tr14_sum -= self.tr_queue[0]
            self.tr_queue.append(tr)
            self.tr14_sum += tr

            if len(self.tr_slow_queue) == self.tr_slow_queue.maxlen:
                self.tr96_sum -= self.tr_slow_queue[0]
            self.tr_slow_queue.append(tr)
            self.tr96_sum += tr

            atr = self.tr14_sum / len(self.tr_queue)
            atr_slow = self.tr96_sum / len(self.tr_slow_queue)
            if close > 0:
                self.atr_hist.append(atr / close)

            up_move = high - self.prev_high
            down_move = self.prev_low - low
            plus_dm = up_move if (up_move > down_move and up_move > 0) else 0.0
            minus_dm = down_move if (down_move > up_move and down_move > 0) else 0.0

            if len(self.plus_dm_queue) == self.plus_dm_queue.maxlen:
                self.pdm_sum -= self.plus_dm_queue[0]
                self.mdm_sum -= self.minus_dm_queue[0]
            self.plus_dm_queue.append(plus_dm)
            self.minus_dm_queue.append(minus_dm)
            self.pdm_sum += plus_dm
            self.mdm_sum += minus_dm

            if len(self.tr_queue) == self.adx_period:
                tr_sum = self.tr14_sum + 1e-9
                plus_di = 100.0 * (self.pdm_sum / tr_sum)
                minus_di = 100.0 * (self.mdm_sum / tr_sum)
                di_diff = plus_di - minus_di
                di_sum = plus_di + minus_di + 1e-9
                adx = 100.0 * abs(plus_di - minus_di) / di_sum

        # 7. Incremental EMAs & Slopes
        if self.ema is None:
            self.ema = close
        else:
            self.ema += self.alpha_ema * (close - self.ema)

        if self.ema_fast is None:
            self.ema_fast = close
        else:
            self.ema_fast += self.alpha_ema_fast * (close - self.ema_fast)

        if self.ema_mid is None:
            self.ema_mid = close
        else:
            self.ema_mid += self.alpha_ema_mid * (close - self.ema_mid)

        if self.ema_macro is None:
            self.ema_macro = close
        else:
            self.ema_macro += self.alpha_ema_macro * (close - self.ema_macro)

        # O(1) 20-bar Bollinger Bands & Bandwidth Rank
        if len(self.bb_queue) == self.bb_queue.maxlen:
            old_bb = self.bb_queue[0]
            self.bb_sum -= old_bb
            self.bb_sq_sum -= old_bb * old_bb
        self.bb_queue.append(close)
        self.bb_sum += close
        self.bb_sq_sum += close * close

        nb = len(self.bb_queue)
        bb_mid = self.bb_sum / nb
        bb_var = max(0.0, (self.bb_sq_sum / nb) - (bb_mid * bb_mid))
        bb_std = math.sqrt(bb_var)
        bb_upper = bb_mid + 2.0 * bb_std
        bb_lower = bb_mid - 2.0 * bb_std
        bb_zscore = (close - bb_mid) / bb_std if bb_std > 1e-9 else 0.0
        bb_width_pct = (4.0 * bb_std) / bb_mid if bb_mid > 0 else 0.0
        self.bb_width_hist.append(bb_width_pct)
        bb_width_rank = sum(1 for x in self.bb_width_hist if x <= bb_width_pct) / len(self.bb_width_hist)

        # O(1) Stochastic (14, 3) & Money Flow Index (14)
        self.stoch_high_q.append(high)
        self.stoch_low_q.append(low)
        hh14 = max(self.stoch_high_q)
        ll14 = min(self.stoch_low_q)
        stoch_k = 100.0 * (close - ll14) / max(hh14 - ll14, 1e-9)
        self.stoch_k_q.append(stoch_k)
        stoch_d = sum(self.stoch_k_q) / len(self.stoch_k_q)

        tp_price = (high + low + close) / 3.0
        raw_mf = tp_price * volume
        if self.prev_tp is not None:
            if tp_price > self.prev_tp:
                self.mfi_pos_q.append(raw_mf)
                self.mfi_neg_q.append(0.0)
            elif tp_price < self.prev_tp:
                self.mfi_pos_q.append(0.0)
                self.mfi_neg_q.append(raw_mf)
            else:
                self.mfi_pos_q.append(0.0)
                self.mfi_neg_q.append(0.0)
        self.prev_tp = tp_price
        mfi = 50.0
        if len(self.mfi_pos_q) == 14:
            pos_mf = sum(self.mfi_pos_q)
            neg_mf = sum(self.mfi_neg_q)
            if neg_mf == 0:
                mfi = 100.0
            elif pos_mf == 0:
                mfi = 0.0
            else:
                mfi = 100.0 - (100.0 / (1.0 + (pos_mf / neg_mf)))

        self.ema_fast_history.append(self.ema_fast)
        self.ema_mid_history.append(self.ema_mid)
        self.ema_history.append(self.ema)
        ema_slope = (self.ema - self.ema_history[0]) if len(self.ema_history) > self.ema_slope_lookback else 0.0
        ema_fast_slope = (self.ema_fast - self.ema_fast_history[0]) if len(self.ema_fast_history) >= 7 else 0.0
        ema50_slope = (self.ema_mid - self.ema_mid_history[0]) if len(self.ema_mid_history) >= 7 else 0.0
        ema20_50_atr = ((self.ema_fast - self.ema_mid) / atr) if (atr and atr > 0) else 0.0
        ema50_slope_atr = (ema50_slope / atr) if (atr and atr > 0) else 0.0

        self.prev_close = close
        self.prev_high = high
        self.prev_low = low

        # 8. Build 28-feature ML Alpha Vector when warm
        alpha_feats: Dict[str, float] = {}
        if rsi is not None and adx is not None and atr is not None and atr > 0 and vwap_std is not None and vwap_std > 0 and close > 0:
            bar_range = max(high - low, 1e-9)
            vol_sma = self.vol_sma_sum / max(len(self.vol_queue), 1)
            c_list = list(self.close_queue)
            h_list = list(self.high_queue)
            l_list = list(self.low_queue)

            hi24 = max(h_list[-24:])
            lo24 = min(l_list[-24:])
            hi96 = max(h_list[-96:])
            lo96 = min(l_list[-96:])
            hi288 = max(h_list)
            lo288 = min(l_list)

            ap = atr / close
            atr_rank = (sum(1 for x in self.atr_hist if x <= ap) / len(self.atr_hist)) if self.atr_hist else 0.5

            def _ret_atr(lookback: int) -> float:
                if len(c_list) > lookback:
                    return (close - c_list[-(lookback + 1)]) / atr
                return (close - c_list[0]) / atr if c_list else 0.0

            alpha_feats = {
                "atr_pct": ap,
                "rsi": rsi,
                "rsi_slope_3": (rsi - self.rsi_hist[0]) if len(self.rsi_hist) >= 4 else 0.0,
                "adx": adx,
                "di_diff": di_diff,
                "atr_ratio": atr / max(atr_slow or atr, 1e-9),
                "atr_rank_24h": atr_rank,
                "range_atr": bar_range / atr,
                "body_ratio": (close - open_p) / bar_range,
                "upper_wick": (high - max(open_p, close)) / bar_range,
                "lower_wick": (min(open_p, close) - low) / bar_range,
                "volume_ratio": volume / max(vol_sma, 1e-9),
                "consec_bars": float(self.consec_bars),
                "ret_1_atr": _ret_atr(1),
                "ret_3_atr": _ret_atr(3),
                "ret_12_atr": _ret_atr(12),
                "ret_48_atr": _ret_atr(48),
                "ret_96_atr": _ret_atr(96),
                "ret_288_atr": (close - c_list[0]) / atr if c_list else 0.0,
                "vwap_zscore": (close - vwap) / vwap_std,
                "band_width_pct": (3.0 * vwap_std) / vwap if vwap > 0 else 0.0,
                "pos_2h": (close - lo24) / max(hi24 - lo24, 1e-9),
                "pos_8h": (close - lo96) / max(hi96 - lo96, 1e-9),
                "pos_24h": (close - lo288) / max(hi288 - lo288, 1e-9),
                "ema_fast_dist_atr": (close - self.ema_fast) / atr,
                "ema_slow_dist_atr": (close - self.ema) / atr,
                "ema_fast_slope_atr": ema_fast_slope / atr,
                "ema_slow_slope_atr": ema_slope / atr,
            }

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
            ema_mid=self.ema_mid,
            ema_macro=self.ema_macro,
            ema_slope=ema_slope,
            bb_mid=bb_mid,
            bb_upper=bb_upper,
            bb_lower=bb_lower,
            bb_zscore=bb_zscore,
            bb_width_rank=bb_width_rank,
            ema20_50_atr=ema20_50_atr,
            ema50_slope_atr=ema50_slope_atr,
            stoch_k=stoch_k,
            stoch_d=stoch_d,
            mfi=mfi,
            candle_count=self.candle_count,
            alpha_features=alpha_feats
        )

    def warmup(self, klines: List[Any]) -> IndicatorValues:
        """
        Feeds historical klines to warm up indicator buffers.
        Supports Binance list format [open_time, open, high, low, close, volume, ...] or dict format.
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
