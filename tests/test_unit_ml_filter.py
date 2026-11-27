import unittest
import os
from src.ml_filter import MLMetaFilter, FEATURE_COLUMNS
from src.indicators import IndicatorTracker, IndicatorValues


class TestUnitMLFilter(unittest.TestCase):
    def setUp(self):
        self.model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "meta_model.joblib")
        self.ml_filter = MLMetaFilter(model_path=self.model_path, default_threshold=0.52)

    def test_model_loading_and_fallback(self):
        if os.path.exists(self.model_path):
            self.assertTrue(self.ml_filter.is_loaded)
        dummy_filter = MLMetaFilter(model_path="models/non_existent.joblib")
        self.assertFalse(dummy_filter.is_loaded)
        approved, conf, reason = dummy_filter.evaluate_trade(None, 100.0, 10.0, "BUY")
        self.assertTrue(approved)
        self.assertEqual(conf, 1.0)

    def test_feature_extraction_dimensions(self):
        tracker = IndicatorTracker(vwap_period=30)
        for i in range(40):
            vals = tracker.update(
                close=100.0 + (i % 4) * 0.5,
                volume=50.0 + i,
                high=102.0 + (i % 4) * 0.5,
                low=99.0 + (i % 4) * 0.5,
                open_price=100.0 + (i % 4) * 0.5,
            )
        vec = self.ml_filter.extract_features(vals, close=101.0, volume=50.0, side="BUY", regime_code=1.0)
        self.assertIsNotNone(vec)
        self.assertEqual(vec.shape[0], 1)
        self.assertEqual(vec.shape[1], len(self.ml_filter.feature_columns))

        # Also check 12-feature fallback compatibility
        dummy = MLMetaFilter(model_path="models/non_existent.joblib")
        legacy_vals = IndicatorValues(
            vwap=100.0, vwap_std=2.0, upper_band=103.0, lower_band=97.0,
            rsi=52.0, adx=28.0, atr=1.8, ema=98.0, ema_fast=99.0,
            ema_macro=95.0, ema_slope=1.2
        )
        vec_legacy = dummy.extract_features(legacy_vals, close=101.0, volume=50.0, side="SELL")
        self.assertEqual(vec_legacy.shape, (1, len(FEATURE_COLUMNS)))
        self.assertEqual(vec_legacy[0, -1], 0.0)

    def test_inference_probability_bounded(self):
        if not self.ml_filter.is_loaded:
            self.skipTest("Meta-model not loaded on disk")

        tracker = IndicatorTracker(vwap_period=30)
        for i in range(40):
            vals = tracker.update(
                close=100.0 + (i % 4) * 0.5,
                volume=50.0 + i,
                high=102.0 + (i % 4) * 0.5,
                low=99.0 + (i % 4) * 0.5,
                open_price=100.0 + (i % 4) * 0.5,
            )
        approved, conf, reason = self.ml_filter.evaluate_trade(vals, close=101.0, volume=50.0, side="BUY", threshold=0.52)
        self.assertIsInstance(approved, bool)
        self.assertGreaterEqual(conf, 0.0)
        self.assertLessEqual(conf, 1.0)


if __name__ == "__main__":
    unittest.main()
