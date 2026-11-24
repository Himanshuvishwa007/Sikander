import unittest
import os
import numpy as np
from src.ml_filter import MLMetaFilter, FEATURE_COLUMNS
from src.indicators import IndicatorValues

class TestUnitMLFilter(unittest.TestCase):
    def setUp(self):
        self.model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "meta_model.joblib")
        self.ml_filter = MLMetaFilter(model_path=self.model_path, default_threshold=0.60)

    def test_model_loading_and_fallback(self):
        # If model file exists, should load; otherwise passthrough gracefully
        if os.path.exists(self.model_path):
            self.assertTrue(self.ml_filter.is_loaded)
        else:
            # Fallback test with non-existent path
            dummy_filter = MLMetaFilter(model_path="models/non_existent.joblib")
            self.assertFalse(dummy_filter.is_loaded)
            # Passthrough should return True with 1.0 confidence
            approved, conf, reason = dummy_filter.evaluate_trade(None, 100.0, 10.0, "BUY")
            self.assertTrue(approved)
            self.assertEqual(conf, 1.0)

    def test_feature_extraction_dimensions(self):
        vals = IndicatorValues(
            vwap=100.0, vwap_std=2.0, upper_band=103.0, lower_band=97.0,
            rsi=52.0, adx=28.0, atr=1.8, ema=98.0, ema_fast=99.0,
            ema_macro=95.0, ema_slope=1.2
        )
        vec = self.ml_filter.extract_features(vals, close=101.0, volume=50.0, side="BUY")
        self.assertIsNotNone(vec)
        self.assertEqual(vec.shape, (1, len(FEATURE_COLUMNS)))
        self.assertEqual(vec[0, -1], 1.0) # BUY side_code

        vec_sell = self.ml_filter.extract_features(vals, close=101.0, volume=50.0, side="SELL")
        self.assertEqual(vec_sell[0, -1], 0.0) # SELL side_code

    def test_inference_probability_bounded(self):
        if not self.ml_filter.is_loaded:
            self.skipTest("Meta-model not loaded on disk")

        vals = IndicatorValues(
            vwap=100.0, vwap_std=2.0, upper_band=103.0, lower_band=97.0,
            rsi=52.0, adx=28.0, atr=1.8, ema=98.0, ema_fast=99.0,
            ema_macro=95.0, ema_slope=1.2
        )
        approved, conf, reason = self.ml_filter.evaluate_trade(vals, close=101.0, volume=50.0, side="BUY", threshold=0.60)
        self.assertIsInstance(approved, bool)
        self.assertGreaterEqual(conf, 0.0)
        self.assertLessEqual(conf, 1.0)

if __name__ == "__main__":
    unittest.main()
