import unittest
import math
from src.indicators import IndicatorTracker, IndicatorValues, ALPHA_FEATURE_COLUMNS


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
        for i in range(35):
            vals = self.tracker.update(
                close=100.0 + i * 0.5,
                volume=10.0 + i,
                high=102.0 + i * 0.5,
                low=99.0 + i * 0.5,
                open_price=100.0 + i * 0.5
            )
        self.assertTrue(vals.is_complete)
        self.assertTrue(vals.is_alpha_ready)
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

    def test_alpha_feature_vector_schema_and_causality(self):
        for i in range(40):
            vals = self.tracker.update(
                close=150.0 + i * 0.4,
                volume=50.0 + (i % 7) * 10.0,
                high=152.0 + i * 0.4,
                low=148.5 + i * 0.4,
                open_price=149.8 + i * 0.4
            )
        feats = vals.to_alpha_feature_dict()
        self.assertEqual(len(feats), len(ALPHA_FEATURE_COLUMNS))
        for col in ALPHA_FEATURE_COLUMNS:
            self.assertIn(col, feats)
            self.assertFalse(math.isnan(feats[col]))
            self.assertTrue(math.isfinite(feats[col]))
        self.assertGreater(feats["consec_bars"], 0.0)
        self.assertGreaterEqual(feats["pos_2h"], 0.0)
        self.assertLessEqual(feats["pos_2h"], 1.0)

    def test_warmup_method_list_and_dict(self):
        tracker = IndicatorTracker(vwap_period=20, band_multiplier=1.5)
        mock_klines = [
            [1700000000000 + i * 300000, 100.0 + i, 102.0 + i, 98.0 + i, 101.0 + i, 50.0]
            for i in range(25)
        ]
        vals = tracker.warmup(mock_klines)
        self.assertTrue(vals.is_complete)
        self.assertTrue(vals.is_alpha_ready)
        self.assertEqual(tracker.candle_count, 25)


if __name__ == "__main__":
    unittest.main()
