import unittest
from unittest.mock import MagicMock
from config import get_config
from src.engine import SikanderEngine
from src.ml_filter import MLMetaFilter

class TestIntegrationEngine(unittest.TestCase):
    def test_environment_config_factory(self):
        cfg_dev = get_config("dev")
        self.assertEqual(cfg_dev.app_env, "dev")
        self.assertEqual(cfg_dev.trading_mode, "paper")

        cfg_test = get_config("test")
        self.assertEqual(cfg_test.app_env, "test")
        self.assertEqual(cfg_test.trading_mode, "testnet")

        cfg_prod = get_config("prod")
        self.assertEqual(cfg_prod.app_env, "prod")
        self.assertEqual(cfg_prod.trading_mode, "live")
        self.assertEqual(cfg_prod.ml_confidence_threshold, 0.65)

    def test_engine_candle_processing_lifecycle(self):
        cfg = get_config("dev")
        mock_exchange = MagicMock()
        mock_exchange.get_symbol_precision.return_value = (2, 3, 5.0) # tick, step, min_notional
        mock_exchange.get_position_entry.return_value = 0.0

        engine = SikanderEngine(
            symbol="ETHUSDT",
            config=cfg,
            exchange=mock_exchange,
            ml_filter=None
        )

        # Feed 30 candles
        for i in range(30):
            engine.process_candle(
                timestamp=1700000000000 + i * 300000,
                open_p=2000.0 + i,
                high=2005.0 + i,
                low=1995.0 + i,
                close=2002.0 + i,
                volume=100.0
            )

        self.assertEqual(engine.indicators.candle_count, 30)
        self.assertFalse(engine.in_trade)
        self.assertTrue(hasattr(engine, "start"))
        self.assertTrue(hasattr(engine, "run"))

if __name__ == "__main__":
    unittest.main()
