import unittest
import os
import numpy as np
from src.ml_signal import MLDirectionalModel, MLPrediction
from src.indicators import IndicatorTracker, ALPHA_FEATURE_COLUMNS


class FakeIndicators:
    def __init__(self, feats):
        self._feats = feats

    def to_alpha_feature_dict(self):
        return dict(self._feats)


class TestUnitMLSignal(unittest.TestCase):
    def setUp(self):
        self.model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "ml_alpha_model.joblib")
        self.tracker = IndicatorTracker(vwap_period=30)
        for i in range(40):
            self.vals = self.tracker.update(
                close=1800.0 + (i % 6) * 4.0,
                volume=100.0 + i * 3.0,
                high=1806.0 + (i % 6) * 4.0,
                low=1794.0 + (i % 6) * 4.0,
                open_price=1799.0 + (i % 6) * 4.0
            )

    def test_missing_model_graceful_hold(self):
        dummy = MLDirectionalModel(model_path="models/does_not_exist_123.joblib")
        self.assertFalse(dummy.is_loaded)
        pred = dummy.predict_action(self.vals)
        self.assertIsInstance(pred, MLPrediction)
        self.assertIsNone(pred.signal)
        self.assertEqual(pred.reason, "MODEL_NOT_LOADED")

    def test_dead_volatility_guard(self):
        model = MLDirectionalModel(model_path="models/does_not_exist_123.joblib", min_atr_pct=0.0008)
        model.is_loaded = True
        feats = self.vals.to_alpha_feature_dict()
        feats["atr_pct"] = 0.0002  # Below 0.08% fee-coverage floor
        pred = model.predict_action(FakeIndicators(feats))
        self.assertIsNone(pred.signal)
        self.assertIn("DEAD_VOLATILITY", pred.reason)

    def test_directional_margin_decision_logic(self):
        model = MLDirectionalModel(
            model_path="models/does_not_exist_123.joblib",
            default_threshold=0.56,
            edge_margin=0.03,
            min_atr_pct=0.0008
        )
        model.is_loaded = True

        # Mock predict_probabilities to test decision boundary cleanly
        model.predict_probabilities = lambda ind: (0.62, 0.45)
        pred_buy = model.predict_action(self.vals)
        self.assertEqual(pred_buy.signal, "BUY")

        model.predict_probabilities = lambda ind: (0.44, 0.61)
        pred_sell = model.predict_action(self.vals)
        self.assertEqual(pred_sell.signal, "SELL")

        # Ambiguous chop: both high, insufficient directional margin (0.58 vs 0.56 -> diff 0.02 < 0.03)
        model.predict_probabilities = lambda ind: (0.58, 0.56)
        pred_hold = model.predict_action(self.vals)
        self.assertIsNone(pred_hold.signal)

    def test_live_model_dimensions_and_bounds(self):
        if not os.path.exists(self.model_path):
            self.skipTest("ML Alpha model artifact not yet trained")

        model = MLDirectionalModel(model_path=self.model_path, default_threshold=0.56)
        self.assertTrue(model.is_loaded)
        vec = model.extract_feature_vector(self.vals)
        self.assertIsNotNone(vec)
        self.assertEqual(vec.shape, (1, len(ALPHA_FEATURE_COLUMNS)))

        probs = model.predict_probabilities(self.vals)
        self.assertIsNotNone(probs)
        p_long, p_short = probs
        self.assertGreaterEqual(p_long, 0.0)
        self.assertLessEqual(p_long, 1.0)
        self.assertGreaterEqual(p_short, 0.0)
        self.assertLessEqual(p_short, 1.0)


if __name__ == "__main__":
    unittest.main()
