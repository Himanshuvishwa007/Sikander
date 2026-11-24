import unittest
import math
from src.indicators import IndicatorTracker, IndicatorValues

class TestUnitIndicators(unittest.TestCase):
    def setUp(self):
        self.tracker = IndicatorTracker(
            vwap_period=20,
            band_multiplier=1.5,
            rsi_period=14,
            adx_period=14,
            ema_period=50,
            ema_fast_period=10,
            ema_macro_period=100,
            ema_slope_lookback=6
        )

    def test_indicator_warmup_and_completeness(self):
        # Ingest 30 synthetic candles
        for i in range(30):
            vals = self.tracker.update(
                close=100.0 + i,
                volume=10.0,
                high=102.0 + i,
                low=99.0 + i,
                open_price=100.0 + i
            )
        self.assertTrue(vals.is_complete)
        self.assertIsNotNone(vals.vwap)
        self.assertIsNotNone(vals.upper_band)
        self.assertIsNotNone(vals.lower_band)
        self.assertIsNotNone(vals.rsi)
        self.assertIsNotNone(vals.adx)
        self.assertIsNotNone(vals.ema)
        self.assertIsNotNone(vals.ema_fast)
        self.assertIsNotNone(vals.ema_macro)
        self.assertIsNotNone(vals.ema_slope)

    def test_vwap_and_bands_logic(self):
        for i in range(25):
            vals = self.tracker.update(
                close=200.0 + (i % 5),
                volume=100.0,
                high=205.0,
                low=195.0,
                open_price=200.0
            )
        self.assertGreater(vals.upper_band, vals.vwap)
        self.assertLess(vals.lower_band, vals.vwap)
        self.assertAlmostEqual(vals.upper_band - vals.vwap, vals.vwap - vals.lower_band, places=3)

    def test_to_feature_dict_schema(self):
        for i in range(30):
            vals = self.tracker.update(
                close=150.0 + i,
                volume=50.0,
                high=152.0 + i,
                low=149.0 + i
            )
        feat = vals.to_feature_dict(close=179.0, volume=50.0)
        self.assertIsInstance(feat, dict)
        required_keys = [
            "rsi", "adx", "atr_pct", "vwap_delta_atr", "upper_dist_atr",
            "lower_dist_atr", "band_width_pct", "ema_fast_dist_atr",
            "ema_slow_dist_atr", "ema_macro_dist_atr", "ema_slope_norm"
        ]
        for k in required_keys:
            self.assertIn(k, feat)
            self.assertFalse(math.isnan(feat[k]))

    def test_warmup_method(self):
        tracker = IndicatorTracker(vwap_period=20, band_multiplier=1.5)
        mock_klines = [
            [1700000000000 + i * 300000, 100.0 + i, 102.0 + i, 98.0 + i, 101.0 + i, 50.0]
            for i in range(25)
        ]
        vals = tracker.warmup(mock_klines)
        self.assertTrue(vals.is_complete)
        self.assertEqual(tracker.candle_count, 25)

if __name__ == "__main__":
    unittest.main()
