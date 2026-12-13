import os
import tempfile
import unittest
from config.base_config import BaseConfig
from backtest import run_event_replay
from scripts.train_lgbm_model import generate_synthetic_tick_stream, extract_labeled_samples
from src.ml.lgbm_engine import LightGBMMetaEngine


class TestBacktestAudit(unittest.TestCase):
    def test_event_driven_microstructure_replay_and_lgbm_pipeline(self):
        cfg = BaseConfig()
        events = generate_synthetic_tick_stream(symbol="ETHUSDT", n_steps=1200, seed=42)
        X, y = extract_labeled_samples(events, "ETHUSDT", cfg)
        self.assertGreater(len(X), 20)

        model, backend = LightGBMMetaEngine.fit_calibrated_classifier(X, y, calibration_method="sigmoid")
        self.assertIsNotNone(model)
        self.assertIn(backend, ("lightgbm", "hist_gradient_boosting"))

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_model = os.path.join(tmpdir, "lgbm_audit.joblib")
            LightGBMMetaEngine.save_bundle(tmp_model, model, backend, calibration_method="sigmoid")
            cfg.ml_model_path = tmp_model
            res = run_event_replay(events, cfg, symbol="ETHUSDT")
        self.assertGreater(res["trades_count"], 5)
        self.assertGreater(res["avg_hold_sec"], 0.0)
        self.assertLessEqual(res["avg_hold_sec"], cfg.max_hold_sec + 1.0)


if __name__ == "__main__":
    unittest.main()
