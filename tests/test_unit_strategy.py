import unittest
from config.base_config import BaseConfig
from src.risk.risk_engine import IndependentRiskEngine


class TestUnitStrategy(unittest.TestCase):
    def setUp(self):
        self.cfg = BaseConfig()
        self.risk = IndependentRiskEngine(self.cfg)

    def test_calculate_targets_seconds_scalp_18bps_tp_12bps_sl(self):
        targets = self.risk.calculate_targets(side="BUY", entry_price=2000.0, tick_size=0.01)
        # TP = +18 bps (+0.18% -> 2003.60), SL = -12 bps (-0.12% -> 1997.60)
        self.assertAlmostEqual(targets.take_profit, 2003.60, places=2)
        self.assertAlmostEqual(targets.stop_loss, 1997.60, places=2)
        self.assertAlmostEqual(targets.tp_pct, 0.0018, places=4)
        self.assertAlmostEqual(targets.sl_pct, 0.0012, places=4)
        self.assertAlmostEqual(targets.risk_reward_ratio, 1.50, places=2)

    def test_liquidity_and_spread_pre_trade_checks(self):
        ok = self.risk.pre_trade_check(
            symbol="ETHUSDT", side="BUY", quantity=0.5, price=2000.0,
            balance=500.0, min_notional=5.0, in_trade=False, cooldown=0,
            exchange_position=0.0, spread_bps=1.2, book_depth_usdt=10000.0, expected_net_edge_bps=4.0,
        )
        self.assertTrue(ok.approved)

        wide = self.risk.pre_trade_check(
            symbol="ETHUSDT", side="BUY", quantity=0.5, price=2000.0,
            balance=500.0, min_notional=5.0, in_trade=False, cooldown=0,
            exchange_position=0.0, spread_bps=8.0, book_depth_usdt=10000.0, expected_net_edge_bps=4.0,
        )
        self.assertFalse(wide.approved)
        self.assertEqual(wide.code, "SPREAD_TOO_WIDE")

        thin = self.risk.pre_trade_check(
            symbol="ETHUSDT", side="BUY", quantity=0.5, price=2000.0,
            balance=500.0, min_notional=5.0, in_trade=False, cooldown=0,
            exchange_position=0.0, spread_bps=1.0, book_depth_usdt=500.0, expected_net_edge_bps=4.0,
        )
        self.assertFalse(thin.approved)
        self.assertEqual(thin.code, "LOW_BOOK_LIQUIDITY")


if __name__ == "__main__":
    unittest.main()
