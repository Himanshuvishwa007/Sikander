import unittest
import os
import json
from config.base_config import BaseConfig
from backtest import run_simulation
from src.ml_filter import MLMetaFilter

class TestBacktestAudit(unittest.TestCase):
    def setUp(self):
        self.dataset_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "ethusdt_5m_nov08_nov22.json")
        if not os.path.exists(self.dataset_path):
            self.skipTest("Candle dataset not found")
        with open(self.dataset_path, "r") as f:
            self.candles = json.load(f)

    def test_rules_only_backtest_execution(self):
        cfg = BaseConfig()
        res = run_simulation(self.candles, cfg, use_ml=False, ml_filter=None)
        self.assertGreater(res["trades_count"], 0)
        self.assertGreater(res["win_rate"], 40.0)
        self.assertIn("net_return", res)

    def test_hybrid_backtest_execution(self):
        cfg = BaseConfig()
        model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "meta_model.joblib")
        ml_filter = MLMetaFilter(model_path=model_path, default_threshold=0.60)
        
        res = run_simulation(self.candles, cfg, use_ml=True, ml_filter=ml_filter)
        self.assertGreater(res["trades_count"], 0)
        self.assertIn("win_rate", res)
        self.assertIn("net_return", res)

if __name__ == "__main__":
    unittest.main()
