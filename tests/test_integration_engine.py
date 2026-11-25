import unittest
from unittest.mock import MagicMock
from config import get_config
from src.engine import SikanderEngine
from src.ml_signal import MLDirectionalModel
from src.strategy import MLAlphaStrategy


class TestIntegrationEngine(unittest.TestCase):
    def test_environment_config_factory(self):
        cfg_dev = get_config("dev")
        self.assertEqual(cfg_dev.app_env, "dev")
        self.assertEqual(cfg_dev.trading_mode, "paper")
        self.assertEqual(cfg_dev.strategy_mode, "ml_alpha")

        cfg_test = get_config("test")
        self.assertEqual(cfg_test.app_env, "test")
        self.assertEqual(cfg_test.trading_mode, "testnet")

        cfg_prod = get_config("prod")
        self.assertEqual(cfg_prod.app_env, "prod")
        self.assertEqual(cfg_prod.trading_mode, "live")
        self.assertAlmostEqual(cfg_prod.ml_confidence_threshold, 0.57)
        self.assertEqual(cfg_prod.data_feed, "rest")

    def test_engine_ml_alpha_lifecycle_and_trade_execution(self):
        cfg = get_config("dev")
        mock_exchange = MagicMock()
        mock_exchange.get_symbol_filters.return_value = {"step": 0.001, "tick": 0.01, "min_notional": 5.0}
        mock_exchange.get_position.return_value = 0.0
        mock_exchange.get_balance.return_value = 100.0
        mock_exchange.get_position_entry.return_value = 2000.0
        mock_exchange.place_algo_order.side_effect = ["sl-123", "tp-456"]

        mock_model = MLDirectionalModel(model_path="models/non_existent.joblib")
        mock_model.is_loaded = True
        mock_model.predict_probabilities = lambda ind: (0.65, 0.35)

        engine = SikanderEngine(
            symbol="ETHUSDT",
            config=cfg,
            exchange=mock_exchange,
            ml_model=mock_model
        )
        self.assertIsInstance(engine.strategy, MLAlphaStrategy)
        self.assertTrue(hasattr(engine, "start"))
        self.assertTrue(hasattr(engine, "run"))
        self.assertTrue(hasattr(engine.indicators, "warmup"))

        # Warm up 35 candles with suppressed signal first, then trigger BUY on bar 35
        mock_model.predict_probabilities = lambda ind: (0.50, 0.50)
        for i in range(34):
            engine.process_candle(
                timestamp=1700000000000 + i * 300000,
                open_p=2000.0 + i * 0.5,
                high=2005.0 + i * 0.5,
                low=1995.0 + i * 0.5,
                close=2002.0 + i * 0.5,
                volume=100.0
            )
        self.assertFalse(engine.in_trade)

        # Now ML fires strong BUY conviction -> engine must place market + SL + TP algo orders cleanly
        mock_model.predict_probabilities = lambda ind: (0.64, 0.38)
        engine.process_candle(
            timestamp=1700000000000 + 35 * 300000,
            open_p=2018.0,
            high=2028.0,
            low=2016.0,
            close=2025.0,
            volume=350.0
        )

        self.assertEqual(engine.indicators.candle_count, 35)
        self.assertTrue(engine.in_trade)
        self.assertEqual(engine.current_side, "BUY")
        self.assertEqual(engine.sl_algo_id, "sl-123")
        self.assertEqual(engine.tp_algo_id, "tp-456")
        mock_exchange.create_market_order.assert_called_once()


if __name__ == "__main__":
    unittest.main()
