import unittest
import os
import json
from config.base_config import BaseConfig
from backtest import run_simulation
from src.ml_signal import MLDirectionalModel


class TestBacktestAudit(unittest.TestCase):
    def setUp(self):
        self.repo_root = os.path.dirname(os.path.dirname(__file__))
        self.six_month_path = os.path.join(self.repo_root, "data", "ethusdt_5m_6months.json")
        self.cascade_path = os.path.join(self.repo_root, "data", "ethusdt_5m_nov08_nov22.json")
        self.oos_model_path = os.path.join(self.repo_root, "models", "ml_alpha_oos_eval.joblib")

    def test_ml_native_unseen_oos_backtest_positive_after_fees(self):
        if not os.path.exists(self.six_month_path) or not os.path.exists(self.oos_model_path):
            self.skipTest("6-month dataset or leak-free OOS model not found")

        with open(self.six_month_path, "r") as f:
            candles = json.load(f)

        cfg = BaseConfig()
        cfg.ml_confidence_threshold = 0.56
        oos_start = int(len(candles) * 0.70)
        oos_model = MLDirectionalModel(model_path=self.oos_model_path, default_threshold=0.56)

        res_legacy = run_simulation(candles, cfg, strategy_type="legacy", fee_rt=0.0008, eval_start_idx=oos_start)
        res_ml = run_simulation(candles, cfg, strategy_type="ml_alpha", ml_model=oos_model, fee_rt=0.0008, eval_start_idx=oos_start)

        # ML-Native must actively capture more opportunities than tight legacy rules and profit net of fees
        self.assertGreater(res_ml["trades_count"], res_legacy["trades_count"])
        self.assertGreater(res_ml["net_return"], 0.0, f"Expected positive OOS net return after fees, got {res_ml['net_return']}")
        self.assertGreater(res_ml["net_return"], res_legacy["net_return"])

    def test_high_volatility_cascade_participation(self):
        if not os.path.exists(self.cascade_path) or not os.path.exists(self.oos_model_path):
            self.skipTest("Cascade dataset or OOS model not found")

        with open(self.cascade_path, "r") as f:
            candles = json.load(f)

        cfg = BaseConfig()
        cfg.ml_confidence_threshold = 0.56
        oos_model = MLDirectionalModel(model_path=self.oos_model_path, default_threshold=0.56)

        res_ml = run_simulation(candles, cfg, strategy_type="ml_alpha", ml_model=oos_model, fee_rt=0.0008, eval_start_idx=300)
        self.assertGreater(res_ml["trades_count"], 30, "ML-Native should remain active during high-volatility cascades")
        self.assertIn("net_return", res_ml)


if __name__ == "__main__":
    unittest.main()
