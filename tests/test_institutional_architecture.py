import unittest
from datetime import datetime, timezone, timedelta
from unittest.mock import MagicMock

from config import get_config
from config.base_config import BaseConfig
from src.storage.database import TradingDatabase
from src.pms.portfolio import PortfolioManager
from src.risk.risk_engine import IndependentRiskEngine
from src.oms.order_manager import OrderManager, OrderStatus
from src.ems.execution_engine import BinanceExecutionEngine
from src.post_trade.post_trade import PostTradeSystem


class TestInstitutionalArchitecture(unittest.TestCase):
    def setUp(self):
        self.cfg = BaseConfig()
        self.db = TradingDatabase(db_path=":memory:")
        self.pms = PortfolioManager(self.cfg, initial_balance=500.0, db=self.db)
        self.risk = IndependentRiskEngine(self.cfg, db=self.db)
        self.oms = OrderManager(db=self.db)
        self.mock_ex = MagicMock()
        self.mock_ex.create_market_order.return_value = {"orderId": "ord-1", "avgPrice": "2000.0", "executedQty": "0.5"}
        self.mock_ex.create_limit_order.return_value = {"orderId": "gtx-1", "status": "FILLED", "avgPrice": "2000.0", "executedQty": "0.5"}
        self.mock_ex.place_algo_order.side_effect = ["sl-1", "tp-1"]
        self.ems = BinanceExecutionEngine(self.mock_ex, self.oms)
        self.post_trade = PostTradeSystem("ETHUSDT", pms=self.pms, oms=self.oms, db=self.db)

    def tearDown(self):
        self.db.close()

    def test_risk_veto_drawdown_daily_loss_and_liquidity(self):
        ok = self.risk.pre_trade_check(
            symbol="ETHUSDT", side="BUY", quantity=0.5, price=2000.0,
            balance=500.0, min_notional=5.0, in_trade=False, cooldown=0,
            exchange_position=0.0, drawdown_pct=0.02, daily_pnl_pct=-0.01,
            spread_bps=1.0, book_depth_usdt=10000.0, expected_net_edge_bps=4.0,
        )
        self.assertTrue(ok.approved)

        veto = self.risk.pre_trade_check(
            symbol="ETHUSDT", side="BUY", quantity=0.5, price=2000.0,
            balance=500.0, min_notional=5.0, in_trade=False, cooldown=0,
            exchange_position=0.0, drawdown_pct=0.06, daily_pnl_pct=-0.13,
        )
        self.assertFalse(veto.approved)
        self.assertEqual(veto.code, "DAILY_LOSS_HALT")
        self.assertTrue(self.risk.halted)
        self.assertGreaterEqual(self.db.get_counts()["risk_events"], 1)

    def test_hybrid_gtx_oms_ems_and_post_trade_reconciliation(self):
        entry = self.ems.submit_hybrid_entry("ETHUSDT", "BUY", 0.5, 2000.0, execution_mode="MAKER_GTX")
        self.assertEqual(entry.status, OrderStatus.FILLED)
        self.assertEqual(entry.time_in_force, "GTX")

        targets = self.risk.calculate_targets("BUY", 2000.0, tick_size=0.01)
        sl = self.ems.submit_conditional_bracket("ETHUSDT", "SELL", "STOP_MARKET", targets.stop_loss, 0.5, entry.client_order_id)
        tp = self.ems.submit_conditional_bracket("ETHUSDT", "SELL", "TAKE_PROFIT_MARKET", targets.take_profit, 0.5, entry.client_order_id)
        self.oms.register_bracket(entry.client_order_id, sl.client_order_id, tp.client_order_id)

        summary = self.post_trade.reconcile_closed_position(
            side="BUY", entry_price=2000.0, exit_price=targets.take_profit, quantity=0.5, exit_reason="TAKE_PROFIT", leverage=3
        )
        self.assertGreater(summary.net_pnl, 0.0)
        self.assertGreater(self.pms.current_balance, 500.0)
        counts = self.db.get_counts()
        self.assertEqual(counts["orders"], 3)
        self.assertEqual(counts["trades"], 1)
        self.assertEqual(counts["reconciliations"], 1)

    def test_daily_loss_halt_resets_on_utc_rollover(self):
        veto = self.risk.pre_trade_check(
            symbol="ETHUSDT", side="BUY", quantity=0.5, price=2000.0,
            balance=500.0, min_notional=5.0, in_trade=False, cooldown=0,
            exchange_position=0.0, drawdown_pct=0.05, daily_pnl_pct=-0.13,
        )
        self.assertEqual(veto.code, "DAILY_LOSS_HALT")
        tomorrow = datetime.now(timezone.utc) + timedelta(days=1)
        self.assertTrue(self.pms.check_daily_reset(now_utc=tomorrow))
        self.risk.reset_daily_halt()
        self.assertFalse(self.risk.halted)

    def test_locked_margin_low_available_balance_does_not_trigger_false_95pct_drawdown(self):
        from config import get_config
        from src.engine import SikanderEngine
        from src.ml.lgbm_engine import LightGBMMetaEngine

        prod_cfg = get_config("prod")
        self.mock_ex.get_symbol_filters.return_value = {"step": 0.001, "tick": 0.01, "min_notional": 5.0}
        self.mock_ex.get_equity.return_value = 100.0
        self.mock_ex.get_balance.return_value = 5.01  # Free margin drops 94.99% due to locked orders/margin

        engine = SikanderEngine(
            symbol="ETHUSDT",
            config=prod_cfg,
            exchange=self.mock_ex,
            ml_engine=LightGBMMetaEngine(model_path="models/non_existent_lgbm.joblib"),
            db=self.db,
        )
        usable = engine._sync_equity_and_free_margin()
        self.assertAlmostEqual(usable, 5.01, places=2)
        self.assertAlmostEqual(engine.pms.current_balance, 100.0, places=2)
        self.assertAlmostEqual(engine.pms.current_drawdown_pct, 0.0, places=4)
        self.assertFalse(engine.risk_engine.halted)

    def test_single_asset_usdt_extraction_with_5_usdt_and_5x_leverage(self):
        from src.exchange import BinanceExchange
        ex = BinanceExchange.__new__(BinanceExchange)
        ex.client = MagicMock()
        # Simulate Multi-Asset collateral ($100 total USD) while Single-Asset USDT is only $5.00
        ex.client.futures_account.return_value = {
            "multiAssetsMargin": False,
            "totalMarginBalance": "100.00",
            "availableBalance": "100.00",
            "assets": [
                {"asset": "BTC", "walletBalance": "0.001", "marginBalance": "95.00", "availableBalance": "95.00"},
                {"asset": "USDT", "walletBalance": "5.00", "marginBalance": "5.00", "availableBalance": "5.00"},
            ],
        }
        self.assertAlmostEqual(ex.get_balance("USDT"), 5.00, places=2)
        self.assertAlmostEqual(ex.get_equity("USDT"), 5.00, places=2)

        # Verify $5 @ 5x sizing yields ~$23 notional (> $20 Binance ETHUSDT MIN_NOTIONAL) with 8% buffer
        cfg = get_config("prod")
        cfg.leverage = 5
        pms = PortfolioManager(cfg, initial_balance=5.0, db=self.db)
        alloc = pms.compute_target_allocation(balance=5.0, price=1436.35, step_size=0.001)
        self.assertAlmostEqual(alloc.quantity, 0.016, places=3)
        self.assertGreater(alloc.notional_usdt, 20.0)
        self.assertLess(alloc.notional_usdt, 25.0)


if __name__ == "__main__":
    unittest.main()
