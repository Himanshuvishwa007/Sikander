import unittest
import os
import json
from config.base_config import BaseConfig
from backtest import run_simulation


class TestBacktestAudit(unittest.TestCase):
    def setUp(self):
        self.repo_root = os.path.dirname(os.path.dirname(__file__))
        self.six_month_path = os.path.join(self.repo_root, "data", "ethusdt_5m_6months.json")

    def test_multi_dimensional_quant_unseen_oos_backtest(self):
        if not os.path.exists(self.six_month_path):
            self.skipTest("6-month dataset not found")

        with open(self.six_month_path, "r") as f:
            candles = json.load(f)

        cfg = BaseConfig()
        cfg.tp_pct_min = 0.014
        cfg.sl_pct = 0.009
        cfg.use_ml_filter = False
        oos_start = int(len(candles) * 0.70)

        res_quant = run_simulation(candles, cfg, use_ml=False, fee_rt=0.0008, eval_start_idx=oos_start)

        self.assertGreater(res_quant["trades_count"], 100)
        self.assertGreater(res_quant["net_return"], 0.0, f"Expected positive OOS net return, got {res_quant['net_return']}")
        self.assertGreaterEqual(res_quant["profit_factor"], 1.0)


if __name__ == "__main__":
    unittest.main()
