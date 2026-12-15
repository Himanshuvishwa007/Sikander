import unittest
from unittest.mock import MagicMock

from config import get_config
from src.engine import SikanderEngine
from src.ml.lgbm_engine import LightGBMMetaEngine
from src.storage.database import TradingDatabase


class TestIntegrationEngine(unittest.TestCase):
    def test_environment_config_factory(self):
        cfg_dev = get_config("dev")
        self.assertEqual(cfg_dev.app_env, "dev")
        self.assertEqual(cfg_dev.strategy_mode, "microstructure_lgbm")
        self.assertEqual(cfg_dev.execution_mode, "hybrid")
        self.assertAlmostEqual(cfg_dev.tp_bps, 18.0)
        self.assertAlmostEqual(cfg_dev.sl_bps, 12.0)

        cfg_prod = get_config("prod")
        self.assertEqual(cfg_prod.app_env, "prod")
        self.assertEqual(cfg_prod.trading_mode, "live")

    def test_event_driven_orderbook_trade_lifecycle(self):
        cfg = get_config("dev")
        cfg.record_ticks = True
        cfg.use_ml_filter = False
        cfg.execution_log_path = ""
        cfg.trade_features_path = ""

        mock_ex = MagicMock()
        mock_ex.get_symbol_filters.return_value = {"step": 0.001, "tick": 0.01, "min_notional": 5.0}
        mock_ex.get_position.return_value = 0.0
        mock_ex.get_balance.return_value = 500.0
        mock_ex.get_position_entry.return_value = 2000.0
        mock_ex.fetch_klines.return_value = [
            [1700000000000 + i * 60000, "1998", "2002", "1997", "2000", "100", 1700000059999]
            for i in range(25)
        ]
        mock_ex.fetch_order_book.return_value = {
            "lastUpdateId": 100,
            "bids": [["2000.00", "10.0"], ["1999.80", "12.0"], ["1999.60", "14.0"], ["1999.40", "16.0"], ["1999.20", "18.0"]],
            "asks": [["2000.20", "10.0"], ["2000.40", "12.0"], ["2000.60", "14.0"], ["2000.80", "16.0"], ["2001.00", "18.0"]],
        }
        mock_ex.create_limit_order.return_value = {"orderId": "gtx-500", "status": "FILLED", "avgPrice": "2000.0", "executedQty": "0.75"}
        mock_ex.place_algo_order.side_effect = ["sl-500", "tp-500"]

        db = TradingDatabase(db_path=":memory:")
        try:
            engine = SikanderEngine(
                symbol="ETHUSDT",
                config=cfg,
                exchange=mock_ex,
                ml_engine=LightGBMMetaEngine(model_path="models/non_existent_lgbm.joblib"),
                db=db,
            )
            engine.preload_data()
            self.assertTrue(engine.market_data.book.synced)

            # Stream aggressive BUY trades + bullish depth update -> triggers MOMENTUM_FLOW -> Arbitrator -> MAKER_GTX fill
            ts = 1700002000000
            for tid in range(4):
                engine.process_event({
                    "e": "aggTrade", "s": "ETHUSDT", "T": ts + tid * 50, "a": tid + 1,
                    "p": "2000.20", "q": "4.0", "m": False,
                })
            dec = engine.process_event({
                "e": "depthUpdate", "s": "ETHUSDT", "E": ts + 250, "U": 101, "u": 101, "pu": 100,
                "b": [["2000.00", "25.0"], ["1999.80", "20.0"]],
                "a": [["2000.20", "2.0"], ["2000.40", "4.0"]],
            })

            self.assertIsNotNone(dec)
            self.assertTrue(dec.approved)
            self.assertEqual(dec.side, "BUY")
            self.assertTrue(engine.in_trade)
            self.assertEqual(engine.current_side, "BUY")
            self.assertEqual(engine.sl_algo_id, "sl-500")
            self.assertEqual(engine.tp_algo_id, "tp-500")

            # Advance time past max_hold_sec (30s) removing stale asks first -> triggers HORIZON_EXIT reduce-only close
            mock_ex.create_market_order.return_value = {"orderId": "exit-500", "avgPrice": "2002.0", "executedQty": "0.75"}
            engine.process_event({
                "e": "depthUpdate", "s": "ETHUSDT", "E": ts + 35_000, "U": 102, "u": 102, "pu": 101,
                "b": [["2001.80", "10.0"]],
                "a": [["2000.20", "0"], ["2000.40", "0"], ["2000.60", "0"], ["2000.80", "0"], ["2001.00", "0"], ["2002.00", "10.0"]],
            })
            self.assertFalse(engine.in_trade)

            counts = db.get_counts()
            self.assertGreaterEqual(counts["orderbook_snapshots"], 2)
            self.assertEqual(counts["agg_trades"], 4)
            self.assertGreaterEqual(counts["arbitration_decisions"], 1)
            self.assertEqual(counts["trades"], 1)
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
