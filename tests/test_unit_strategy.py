import unittest
from config.base_config import BaseConfig
from src.indicators import IndicatorValues
from src.strategy import (
    AdaptiveMultiRegimeStrategy,
    MarketRegime,
    TrendPullbackStrategy,
    MeanReversionStrategy,
    VwapBreakoutStrategy
)

class TestUnitStrategy(unittest.TestCase):
    def setUp(self):
        self.cfg = BaseConfig()
        self.strat = AdaptiveMultiRegimeStrategy(self.cfg)

    def test_regime_classification(self):
        # ADX < 20 -> RANGING
        vals_range = IndicatorValues(
            vwap=100.0, vwap_std=2.0, upper_band=103.0, lower_band=97.0,
            rsi=50.0, adx=15.0, atr=1.5, ema=100.0
        )
        self.assertEqual(self.strat.detect_regime(vals_range), MarketRegime.RANGING)

        # 20 <= ADX < 30 -> BREAKOUT
        vals_breakout = IndicatorValues(
            vwap=100.0, vwap_std=2.0, upper_band=103.0, lower_band=97.0,
            rsi=55.0, adx=25.0, atr=1.5, ema=100.0
        )
        self.assertEqual(self.strat.detect_regime(vals_breakout), MarketRegime.BREAKOUT)

        # ADX >= 30 -> TRENDING
        vals_trend = IndicatorValues(
            vwap=100.0, vwap_std=2.0, upper_band=103.0, lower_band=97.0,
            rsi=60.0, adx=35.0, atr=1.5, ema=100.0
        )
        self.assertEqual(self.strat.detect_regime(vals_trend), MarketRegime.TRENDING)

    def test_macro_direction_gate_blocks_counter_trend_longs(self):
        trend_strat = TrendPullbackStrategy(self.cfg)
        # Macro bear: EMA 200 (100) < Macro EMA (110) and negative slope (-2.0)
        vals_bear = IndicatorValues(
            vwap=95.0, vwap_std=2.0, upper_band=98.0, lower_band=92.0,
            rsi=50.0, adx=35.0, atr=1.5, ema=100.0, ema_fast=98.0,
            ema_macro=110.0, ema_slope=-2.0
        )
        # Price tries to bounce above EMA200 (relief rally trap)
        sig = trend_strat.evaluate_signal(close=101.0, indicators=vals_bear, open_price=99.0, high=102.0, low=97.0)
        self.assertIsNone(sig, "Counter-trend Long relief rally must be strictly blocked by Macro Gate")

    def test_multi_stage_trailing_stops(self):
        # Entry BUY @ 1000.0
        # Trigger stage 1 (+0.6% gain -> price 1006.0): SL moves to entry + 0.05% = 1000.5
        new_sl_1 = self.strat.check_breakeven_trigger(
            side="BUY", entry_price=1000.0, current_price=1006.5, current_sl=991.0, tick_size=0.1
        )
        self.assertIsNotNone(new_sl_1)
        self.assertGreaterEqual(new_sl_1, 1000.5)

        # Trigger stage 2 (+0.9% gain -> price 1009.5): SL moves to entry + 0.40% = 1004.0
        new_sl_2 = self.strat.check_breakeven_trigger(
            side="BUY", entry_price=1000.0, current_price=1010.0, current_sl=1000.5, tick_size=0.1
        )
        self.assertIsNotNone(new_sl_2)
        self.assertGreaterEqual(new_sl_2, 1004.0)

if __name__ == "__main__":
    unittest.main()
