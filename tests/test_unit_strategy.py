import unittest
from config.base_config import BaseConfig
from src.indicators import IndicatorTracker, IndicatorValues
from src.strategy import (
    AdaptiveMultiRegimeStrategy,
    BollingerVolEngine,
    RSIExhaustionEngine,
    EMAAdaptiveEngine,
    MFIClimaxEngine,
    StochasticMomentumEngine,
    MarketRegime,
    TradeTargets,
)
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

    def test_adaptive_multi_engine_routing_and_shadow_gate(self):
        base_feats = {
            "atr_pct": 0.002, "rsi": 30.0, "rsi_slope_3": 0.0, "adx": 22.0,
            "di_diff": 0.0, "atr_ratio": 1.30, "atr_rank_24h": 0.6, "range_atr": 1.2,
            "body_ratio": 0.3, "upper_wick": 0.05, "lower_wick": 0.25, "volume_ratio": 1.5,
            "consec_bars": -4.0, "ret_1_atr": -0.5, "ret_3_atr": -1.0, "ret_12_atr": -1.2,
            "ret_48_atr": -0.5, "ret_96_atr": -0.5, "ret_288_atr": -1.0, "vwap_zscore": -1.5,
            "band_width_pct": 0.02, "pos_2h": 0.2, "pos_8h": 0.2, "pos_24h": 0.3,
            "ema_fast_dist_atr": -1.2, "ema_slow_dist_atr": -0.5,
            "ema_fast_slope_atr": -0.1, "ema_slow_slope_atr": 0.0,
        }
        vals = IndicatorValues(
            vwap=2000.0, vwap_std=10.0, upper_band=2015.0, lower_band=1985.0,
            rsi=30.0, adx=22.0, atr=4.0, ema=2000.0, ema_fast=1992.0, ema_mid=1999.0,
            bb_mid=2000.0, bb_upper=2016.0, bb_lower=1984.0, bb_zscore=-2.1,
            bb_width_rank=0.80, ema20_50_atr=-1.75, ema50_slope_atr=0.0,
            stoch_k=16.0, stoch_d=14.0, mfi=20.0,
            candle_count=120, alpha_features=base_feats,
        )
        # In high-volatility expansion (atr_ratio=1.30, bb_z=-2.1), BollingerVolEngine wins priority
        sig = self.strat.evaluate_quant_candidate(close=1980.0, indicators=vals, high=1985.0, low=1978.0, volume=200.0)
        self.assertEqual(sig, "BUY")
        self.assertEqual(self.strat.last_setup_name, "BB_VOL_ENGINE")

        # Verify all individual indicator engine classes can evaluate directly
        self.assertEqual(BollingerVolEngine(self.cfg).evaluate_signal(1980.0, vals), "BUY")
        self.assertEqual(RSIExhaustionEngine(self.cfg).evaluate_signal(1980.0, vals), "BUY")
        self.assertEqual(EMAAdaptiveEngine(self.cfg).evaluate_stretch(vals), "BUY")
        self.assertEqual(MFIClimaxEngine(self.cfg).evaluate_signal(1980.0, vals), "BUY")
        self.assertEqual(StochasticMomentumEngine(self.cfg).evaluate_signal(1980.0, vals), "BUY")


if __name__ == "__main__":
    unittest.main()
