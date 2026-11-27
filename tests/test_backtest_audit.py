import unittest
import os
import json
from config.base_config import BaseConfig
from backtest import run_simulation
from src.ml_filter import MLMetaFilter


class TestBacktestAudit(unittest.TestCase):
    def setUp(self):
        self.repo_root = os.path.dirname(os.path.dirname(__file__))
        self.six_month_path = os.path.join(self.repo_root, "data", "ethusdt_5m_6months.json")
        self.oos_model_path = os.path.join(self.repo_root, "models", "meta_model_oos_eval.joblib")

    def test_quant_plus_ml_unseen_oos_backtest(self):
        if not os.path.exists(self.six_month_path) or not os.path.exists(self.oos_model_path):
            self.skipTest("6-month dataset or leak-free OOS meta-model not found")

        with open(self.six_month_path, "r") as f:
            candles = json.load(f)

        cfg = BaseConfig()
        cfg.tp_pct_min = 0.014
        cfg.sl_pct = 0.009
        cfg.ml_confidence_threshold = 0.52
        oos_start = int(len(candles) * 0.70)
        oos_filter = MLMetaFilter(model_path=self.oos_model_path, default_threshold=0.52)

        res_quant = run_simulation(candles, cfg, use_ml=False, fee_rt=0.0008, eval_start_idx=oos_start)
        res_hybrid = run_simulation(candles, cfg, use_ml=True, ml_filter=oos_filter, fee_rt=0.0008, eval_start_idx=oos_start)

        self.assertGreater(res_hybrid["trades_count"], 0)
        # Quant + ML Meta-Filter must reduce losing trades and improve net return vs Quant-only
        self.assertLessEqual(res_hybrid["losses_count"], res_quant["losses_count"])
        self.assertGreaterEqual(res_hybrid["net_return"], res_quant["net_return"])


if __name__ == "__main__":
    unittest.main()
