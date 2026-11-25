import unittest
from config.base_config import BaseConfig
from src.indicators import IndicatorTracker, IndicatorValues
from src.ml_signal import MLDirectionalModel
from src.strategy import MLAlphaStrategy, MarketRegime, TradeTargets


class TestUnitStrategy(unittest.TestCase):
    def setUp(self):
        self.cfg = BaseConfig()
        self.mock_model = MLDirectionalModel(model_path="models/non_existent.joblib", default_threshold=0.56, edge_margin=0.03)
        self.strat = MLAlphaStrategy(self.cfg, ml_model=self.mock_model)

    def test_ml_alpha_does_not_block_volatile_opportunities(self):
        """
        Verify reframed MLAlphaStrategy immediately fires on high-volatility ML signals
        without waiting for legacy TouchEMA or narrow RSI 42-58 rules.
        """
        tracker = IndicatorTracker(vwap_period=30)
        # Simulate an explosive high-volatility breakout (RSI > 72, no EMA pullback)
        for i in range(35):
            vals = tracker.update(
                close=1800.0 + i * 8.0,
                volume=500.0 + i * 20.0,
                high=1806.0 + i * 8.0,
                low=1798.0 + i * 8.0,
                open_price=1799.0 + i * 8.0
            )
        self.assertGreater(vals.rsi, 70.0)

        # Simulate ML model detecting directional continuation opportunity
        self.mock_model.is_loaded = True
        self.mock_model.predict_probabilities = lambda ind: (0.64, 0.39)

        sig = self.strat.evaluate_signal(close=2072.0, indicators=vals, open_price=2065.0, high=2075.0, low=2064.0, volume=1200.0)
        self.assertEqual(sig, "BUY", "MLAlphaStrategy must fire directly on high-volatility ML conviction without legacy RSI/TouchEMA blocks")

    def test_descriptive_telemetry_states(self):
        tracker = IndicatorTracker(vwap_period=30)
        for i in range(35):
            vals = tracker.update(
                close=2000.0 + (i % 3),
                volume=100.0,
                high=2005.0,
                low=1995.0,
                open_price=2000.0
            )
        # Inject volatile expansion bar
        vals_exp = tracker.update(close=2050.0, volume=800.0, high=2060.0, low=1995.0, open_price=2001.0)
        state = self.strat.detect_regime(vals_exp)
        self.assertEqual(state, MarketRegime.VOLATILE_EXPANSION)

    def test_calculate_targets_includes_tp_sl_pct(self):
        targets = self.strat.calculate_targets(side="BUY", entry_price=2000.0, tick_size=0.01)
        self.assertIsInstance(targets, TradeTargets)
        self.assertAlmostEqual(targets.take_profit, 2030.0, places=2)
        self.assertAlmostEqual(targets.stop_loss, 1980.0, places=2)
        self.assertAlmostEqual(targets.tp_pct, 0.015, places=4)
        self.assertAlmostEqual(targets.sl_pct, 0.010, places=4)

    def test_multi_stage_trailing_stops(self):
        # Stage 1: +0.6% -> Break-even + 0.08% fee buffer (1000.8)
        new_sl_1 = self.strat.check_breakeven_trigger(
            side="BUY", entry_price=1000.0, current_price=1006.5, current_sl=990.0, tick_size=0.1
        )
        self.assertIsNotNone(new_sl_1)
        self.assertGreaterEqual(new_sl_1, 1000.8)

        # Stage 2: +1.0% -> Profit Lock + 0.40% (1004.0)
        new_sl_2 = self.strat.check_breakeven_trigger(
            side="BUY", entry_price=1000.0, current_price=1010.5, current_sl=1000.8, tick_size=0.1
        )
        self.assertIsNotNone(new_sl_2)
        self.assertGreaterEqual(new_sl_2, 1004.0)


if __name__ == "__main__":
    unittest.main()
