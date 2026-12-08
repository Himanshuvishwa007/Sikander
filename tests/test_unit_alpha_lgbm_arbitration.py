import os
import tempfile
import unittest
import numpy as np

from config.base_config import BaseConfig
from src.alpha.alpha_engine import AlphaEngine, CandidateSignal
from src.arbitration.arbitrator import SignalArbitrator
from src.context.context_engine import ContextSnapshot, MarketRegimeState
from src.microstructure.features import MicrostructureFeatures
from src.ml.lgbm_engine import LightGBMMetaEngine, MLPredictionResult


def _make_micro(**overrides) -> MicrostructureFeatures:
    defaults = dict(
        timestamp_ms=10_000,
        mid_price=2000.0,
        microprice=2000.12,
        microprice_tilt_bps=0.60,
        spread_bps=1.0,
        obi_l1=0.6,
        obi_l5=0.5,
        depth_imbalance=0.4,
        bid_slope=12.0,
        ask_slope=8.0,
        book_slope_imbalance=0.2,
        ofi_100ms=4.0,
        ofi_500ms=8.0,
        ofi_1s=10.0,
        ofi_zscore_1s=2.1,
        obi_zscore_1s=1.5,
        trade_imbalance_100ms=0.5,
        trade_imbalance_500ms=0.7,
        trade_imbalance_1s=0.6,
        aggressive_flow_100ms_usdt=4000.0,
        aggressive_flow_500ms_usdt=12000.0,
        aggressive_flow_1s_usdt=18000.0,
        trade_intensity_1s=5.0,
        ret_100ms_bps=0.5,
        ret_500ms_bps=1.0,
        ret_1s_bps=1.2,
        micro_vol_1s_bps=0.8,
        bid_depth_usdt_5=25000.0,
        ask_depth_usdt_5=20000.0,
    )
    defaults.update(overrides)
    return MicrostructureFeatures(**defaults)


def _make_ctx(**overrides) -> ContextSnapshot:
    defaults = dict(
        momentum_1m_bps=4.0,
        rsi_1m=58.0,
        ema_bias_1m_bps=2.5,
        adx_5m=22.0,
        atr_5m_bps=14.0,
        realized_vol_5m_bps=13.0,
        regime_5m=MarketRegimeState.RANGING,
        trend_15m_bias=1.0,
        vwap_15m=1998.0,
        vwap_zscore_15m=0.5,
    )
    defaults.update(overrides)
    return ContextSnapshot(**defaults)


class TestAlphaLgbmArbitration(unittest.TestCase):
    def setUp(self):
        self.cfg = BaseConfig()
        self.alpha = AlphaEngine("ETHUSDT", self.cfg)
        self.arb = SignalArbitrator(self.cfg)

    def test_alpha_candidates_and_arbitration_hybrid_choice(self):
        micro = _make_micro()
        ctx = _make_ctx()
        cands = self.alpha.generate_candidates(micro, ctx)
        sources = {c.source for c in cands}
        self.assertIn("MOMENTUM_FLOW", sources)
        self.assertIn("STAT_ZSCORE_MICRO", sources)

        # Moderate confidence -> MAKER_GTX
        ml_mod = {i: MLPredictionResult(0.58, 12.0, True, True, "OK") for i in range(len(cands))}
        dec_maker = self.arb.arbitrate(cands, ml_mod, micro)
        self.assertTrue(dec_maker.approved)
        self.assertEqual(dec_maker.side, "BUY")
        self.assertEqual(dec_maker.execution_mode, "MAKER_GTX")

        # High conviction & edge clearing spread+taker fee -> TAKER_MARKET
        ml_high = {i: MLPredictionResult(0.75, 16.0, True, True, "HIGH") for i in range(len(cands))}
        dec_taker = self.arb.arbitrate(cands, ml_high, micro)
        self.assertTrue(dec_taker.approved)
        self.assertEqual(dec_taker.execution_mode, "TAKER_MARKET")

    def test_arbitration_conflict_veto(self):
        micro = _make_micro()
        cands = [
            CandidateSignal("MOMENTUM_FLOW", "BUY", 1.2, 10.0, 30.0, "buy"),
            CandidateSignal("ORDERBOOK_MEAN_REV", "SELL", 1.1, 9.5, 30.0, "sell"),
        ]
        ml_res = {
            0: MLPredictionResult(0.58, 10.0, True, True, "B"),
            1: MLPredictionResult(0.57, 9.5, True, True, "S"),
        }
        dec = self.arb.arbitrate(cands, ml_res, micro)
        self.assertFalse(dec.approved)
        self.assertTrue(dec.conflict_detected)
        self.assertIn("SIGNAL_CONFLICT", dec.reason)

    def test_lgbm_calibration_fit_save_and_load(self):
        rng = np.random.default_rng(7)
        X = rng.normal(0.0, 1.0, size=(120, 41)).astype(np.float32)
        y = (X[:, 0] + 0.5 * X[:, 1] > 0.0).astype(np.int64)
        model, backend = LightGBMMetaEngine.fit_calibrated_classifier(X, y, calibration_method="sigmoid")

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lgbm_test.joblib")
            LightGBMMetaEngine.save_bundle(path, model, backend, calibration_method="sigmoid")
            loaded = LightGBMMetaEngine(model_path=path, default_threshold=0.52)
            self.assertTrue(loaded.is_loaded)
            res = loaded.evaluate_candidate(_make_micro().to_feature_dict(), _make_ctx().to_feature_dict(), "BUY", "MOMENTUM_FLOW", 1.0, 10.0)
            self.assertGreaterEqual(res.probability, 0.01)
            self.assertLessEqual(res.probability, 0.99)
            self.assertTrue(res.calibrated)

    def test_seconds_long_microstructure_exit(self):
        micro = _make_micro(timestamp_ms=45_000, mid_price=1999.0, ofi_500ms=-5.0, obi_l5=-0.6, trade_imbalance_500ms=-0.7)
        # Flow flip exit while underwater
        reason = self.alpha.check_microstructure_exit("BUY", micro, held_sec=5.0, entry_price=2000.0)
        self.assertIsNotNone(reason)
        self.assertIn("MICRO_FLOW_FLIP_BEAR", reason)
        # Max hold seconds exit
        reason_h = self.alpha.check_microstructure_exit("BUY", _make_micro(mid_price=2001.0), held_sec=35.0, entry_price=2000.0)
        self.assertIsNotNone(reason_h)
        self.assertIn("HORIZON_EXIT", reason_h)

    def test_tight_one_tick_ethusdt_spread_generates_momentum_candidate(self):
        # On real Binance ETHUSDT ($0.01 spread at ~$1443), max |microprice_tilt_bps| is ~0.0346 bps (< 0.15).
        # Verify MOMENTUM_FLOW still fires cleanly on strong 1-tick L1/trade imbalance.
        micro = _make_micro(
            mid_price=1442.985,
            microprice=1442.9895,
            microprice_tilt_bps=0.031,
            spread_bps=0.069,
            obi_l1=0.90,
            obi_l5=0.55,
            trade_imbalance_500ms=0.60,
            ofi_zscore_1s=0.4,
            obi_zscore_1s=0.3,
        )
        ctx = _make_ctx(atr_5m_bps=45.3, regime_5m=MarketRegimeState.HIGH_VOLATILITY)
        cands = self.alpha.generate_candidates(micro, ctx)
        sources = {c.source for c in cands}
        self.assertIn("MOMENTUM_FLOW", sources)

    def test_software_tp_and_trailing_profit_lock(self):
        # Software TP triggers immediately once unrealized bps >= tp_bps (18 bps)
        tp_reason = self.alpha.check_microstructure_exit(
            "SELL", _make_micro(mid_price=1996.2), held_sec=4.0, entry_price=2000.0, peak_unr_bps=19.0
        )
        self.assertIsNotNone(tp_reason)
        self.assertIn("TAKE_PROFIT_HIT", tp_reason)

        # Trailing profit lock arms >= 9 bps peak and locks in gains when retracing <= 55% of peak
        trail_reason = self.alpha.check_microstructure_exit(
            "SELL", _make_micro(mid_price=1998.8), held_sec=5.0, entry_price=2000.0, peak_unr_bps=14.0
        )
        self.assertIsNotNone(trail_reason)
        self.assertIn("TRAILING_PROFIT_LOCK", trail_reason)

    def test_use_ml_filter_false_ignores_negative_calibrated_ml_edge(self):
        cfg_no_ml = BaseConfig(use_ml_filter=False)
        arb_no_ml = SignalArbitrator(cfg_no_ml)
        micro = _make_micro()
        cands = [CandidateSignal("MOMENTUM_FLOW", "BUY", 1.5, 12.0, 30.0, "buy")]
        ml_neg = {0: MLPredictionResult(0.32, -2.4, False, True, "VETOED")}
        dec = arb_no_ml.arbitrate(cands, ml_neg, micro)
        self.assertTrue(dec.approved)
        self.assertEqual(dec.side, "BUY")
        self.assertAlmostEqual(dec.gross_edge_bps, 12.0, places=2)


if __name__ == "__main__":
    unittest.main()
