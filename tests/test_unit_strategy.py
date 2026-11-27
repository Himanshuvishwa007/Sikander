import unittest
from config.base_config import BaseConfig
from src.indicators import IndicatorTracker
from src.strategy import AdaptiveMultiRegimeStrategy, MarketRegime, TradeTargets
from src.risk.risk_engine import IndependentRiskEngine


class TestUnitStrategy(unittest.TestCase):
    def setUp(self):
        self.cfg = BaseConfig()
        self.strat = AdaptiveMultiRegimeStrategy(self.cfg, ml_filter=None)
        self.risk = IndependentRiskEngine(self.cfg)

    def test_quant_regime_detection(self):
        tracker = IndicatorTracker(vwap_period=30)
        for i in range(35):
            vals = tracker.update(
                close=2000.0 + i * 2.0,
                volume=150.0,
                high=2004.0 + i * 2.0,
                low=1998.0 + i * 2.0,
                open_price=1999.0 + i * 2.0,
            )
        regime = self.strat.detect_regime(vals)
        self.assertIn(regime, (MarketRegime.RANGING, MarketRegime.BREAKOUT, MarketRegime.TRENDING))

    def test_calculate_targets_tp_14_sl_09(self):
        targets = self.strat.calculate_targets(side="BUY", entry_price=2000.0, tick_size=0.01)
        self.assertIsInstance(targets, TradeTargets)
        # TP = +1.4% (2028.00), SL = -0.9% (1982.00)
        self.assertAlmostEqual(targets.take_profit, 2028.0, places=2)
        self.assertAlmostEqual(targets.stop_loss, 1982.0, places=2)
        self.assertAlmostEqual(targets.tp_pct, 0.014, places=4)
        self.assertAlmostEqual(targets.sl_pct, 0.009, places=4)

        risk_targets = self.risk.calculate_targets(side="SELL", entry_price=2000.0, tick_size=0.01)
        self.assertAlmostEqual(risk_targets.take_profit, 1972.0, places=2)
        self.assertAlmostEqual(risk_targets.stop_loss, 2018.0, places=2)
        self.assertAlmostEqual(risk_targets.risk_reward_ratio, 1.56, places=2)

    def test_multi_stage_trailing_stops(self):
        # Stage 1: +1.1% -> Break-even + 0.12% fee buffer (1001.2)
        new_sl_1 = self.risk.check_trailing_stop(
            side="BUY", entry_price=1000.0, current_price=1011.2, current_sl=991.0, tick_size=0.1
        )
        self.assertIsNotNone(new_sl_1)
        self.assertGreaterEqual(new_sl_1, 1001.2)

        # Stage 2: +1.25% -> Profit Lock + 0.60% (1006.0)
        new_sl_2 = self.risk.check_trailing_stop(
            side="BUY", entry_price=1000.0, current_price=1012.6, current_sl=1001.2, tick_size=0.1
        )
        self.assertIsNotNone(new_sl_2)
        self.assertGreaterEqual(new_sl_2, 1006.0)


if __name__ == "__main__":
    unittest.main()
