import unittest
from unittest.mock import MagicMock
from config import get_config
from src.engine import SikanderEngine
from src.ml_filter import MLMetaFilter
from src.strategy import AdaptiveMultiRegimeStrategy
from src.storage.database import TradingDatabase
from src.alpha.alpha_engine import AlphaEngine
from src.pms.portfolio import PortfolioManager
from src.risk.risk_engine import IndependentRiskEngine
from src.oms.order_manager import OrderManager
from src.ems.execution_engine import BinanceExecutionEngine
from src.post_trade.post_trade import PostTradeSystem


class TestIntegrationEngine(unittest.TestCase):
    def test_environment_config_factory(self):
        cfg_dev = get_config("dev")
        self.assertEqual(cfg_dev.app_env, "dev")
        self.assertEqual(cfg_dev.trading_mode, "paper")
        self.assertEqual(cfg_dev.strategy_mode, "quant_ml")
        self.assertAlmostEqual(cfg_dev.tp_pct_min, 0.014)
        self.assertAlmostEqual(cfg_dev.sl_pct, 0.009)

        cfg_test = get_config("test")
        self.assertEqual(cfg_test.app_env, "test")
        self.assertEqual(cfg_test.trading_mode, "testnet")
        self.assertAlmostEqual(cfg_test.tp_pct_min, 0.014)
        self.assertAlmostEqual(cfg_test.sl_pct, 0.009)

        cfg_prod = get_config("prod")
        self.assertEqual(cfg_prod.app_env, "prod")
        self.assertEqual(cfg_prod.trading_mode, "live")
        self.assertAlmostEqual(cfg_prod.tp_pct_min, 0.014)
        self.assertAlmostEqual(cfg_prod.sl_pct, 0.009)
        self.assertEqual(cfg_prod.data_feed, "rest")

    def test_engine_quant_ml_institutional_lifecycle(self):
        cfg = get_config("dev")
        mock_exchange = MagicMock()
        mock_exchange.get_symbol_filters.return_value = {"step": 0.001, "tick": 0.01, "min_notional": 5.0}
        mock_exchange.get_position.return_value = 0.0
        mock_exchange.get_balance.return_value = 100.0
        mock_exchange.get_position_entry.return_value = 2000.0
        mock_exchange.create_market_order.return_value = {"orderId": "mkt-100"}
        mock_exchange.place_algo_order.side_effect = ["sl-123", "tp-456"]

        mock_filter = MLMetaFilter(model_path="models/non_existent.joblib", default_threshold=0.52)
        db = TradingDatabase(db_path=":memory:")

        engine = SikanderEngine(
            symbol="ETHUSDT",
            config=cfg,
            exchange=mock_exchange,
            ml_filter=mock_filter,
            db=db,
        )

        # Verify all institutional subsystems are wired
        self.assertIsInstance(engine.alpha_engine, AlphaEngine)
        self.assertIsInstance(engine.strategy, AdaptiveMultiRegimeStrategy)
        self.assertIsInstance(engine.pms, PortfolioManager)
        self.assertIsInstance(engine.risk_engine, IndependentRiskEngine)
        self.assertIsInstance(engine.oms, OrderManager)
        self.assertIsInstance(engine.ems, BinanceExecutionEngine)
        self.assertIsInstance(engine.post_trade, PostTradeSystem)

        # Feed 34 candles with suppressed quant setup
        for i in range(34):
            engine.process_candle(
                timestamp=1700000000000 + i * 300000,
                open_p=2000.0 + i * 0.5,
                high=2005.0 + i * 0.5,
                low=1995.0 + i * 0.5,
                close=2002.0 + i * 0.5,
                volume=100.0,
            )
        self.assertFalse(engine.in_trade)

        # Force a Quant candidate + ML approval to verify OMS/EMS/Risk bracket wiring
        engine.alpha_engine.quant_strategy.evaluate_quant_candidate = lambda **kwargs: "BUY"
        engine.alpha_engine.quant_strategy.last_setup_name = "VWAP_BREAKOUT"
        mock_filter.evaluate_trade = lambda **kwargs: (True, 0.63, "APPROVED (ML=63.0%)")

        engine.process_candle(
            timestamp=1700000000000 + 35 * 300000,
            open_p=2018.0,
            high=2028.0,
            low=2016.0,
            close=2025.0,
            volume=350.0,
        )

        self.assertTrue(engine.in_trade)
        self.assertEqual(engine.current_side, "BUY")
        self.assertEqual(engine.sl_algo_id, "sl-123")
        self.assertEqual(engine.tp_algo_id, "tp-456")
        # SL = 2000 * (1 - 0.009) = 1982.00; TP = 2000 * (1 + 0.014) = 2028.00
        self.assertAlmostEqual(engine.current_sl, 1982.0, places=2)
        mock_exchange.create_market_order.assert_called_once()

        counts = db.get_counts()
        self.assertEqual(counts["candles"], 35)
        self.assertGreaterEqual(counts["signals"], 1)
        self.assertEqual(counts["orders"], 3)  # Entry + SL + TP
        self.assertGreaterEqual(counts["equity_snapshots"], 1)


if __name__ == "__main__":
    unittest.main()
