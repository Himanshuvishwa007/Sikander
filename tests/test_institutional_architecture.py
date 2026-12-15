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

    def test_gtx_minus_5022_handled_cleanly_as_expired(self):
        self.mock_ex.create_limit_order.side_effect = RuntimeError(
            "APIError(code=-5022): Due to the order could not be executed as maker, the Post Only order will be rejected."
        )
        order = self.ems.submit_hybrid_entry("ETHUSDT", "SELL", 0.015, 1474.4, execution_mode="MAKER_GTX")
        self.assertEqual(order.status, OrderStatus.EXPIRED)
        self.assertEqual(order.filled_qty, 0.0)

    def test_bracket_failure_keeps_trade_armed_and_software_tp_books_profit(self):
        from src.engine import SikanderEngine
        from src.ml.lgbm_engine import LightGBMMetaEngine

        cfg = get_config("dev")
        cfg.use_ml_filter = False
        cfg.record_ticks = True
        cfg.book_persist_interval_ms = 1000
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
            "bids": [["2000.00", "10.0"], ["1999.80", "12.0"]],
            "asks": [["2000.20", "10.0"], ["2000.40", "12.0"]],
        }
        mock_ex.create_limit_order.return_value = {"orderId": "gtx-1", "status": "FILLED", "avgPrice": "2000.0", "executedQty": "0.5"}
        # Simulate exchange conditional bracket endpoint failing after entry fill
        mock_ex.place_algo_order.side_effect = RuntimeError("Algo order failed [400]: trigger error")
        mock_ex.create_market_order.return_value = {"orderId": "exit-1", "avgPrice": "2004.0", "executedQty": "0.5"}

        engine = SikanderEngine(
            symbol="ETHUSDT",
            config=cfg,
            exchange=mock_ex,
            ml_engine=LightGBMMetaEngine(model_path="models/non_existent_lgbm.joblib"),
            db=self.db,
        )
        engine.preload_data()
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
        # Position MUST remain armed with entry_price & side even when algo brackets failed
        self.assertTrue(engine.in_trade)
        self.assertEqual(engine.current_side, "BUY")
        self.assertEqual(engine.entry_price, 2000.0)

        # Price surges +20 bps (2004.00) -> software TAKE_PROFIT_HIT closes & books profit cleanly
        engine.process_event({
            "e": "depthUpdate", "s": "ETHUSDT", "E": ts + 2000, "U": 102, "u": 102, "pu": 101,
            "b": [["2003.90", "10.0"]],
            "a": [["2000.20", "0"], ["2000.40", "0"], ["2004.10", "10.0"]],
        })
        self.assertFalse(engine.in_trade)
        self.assertEqual(self.db.get_counts()["trades"], 1)

    def test_aligned_tick_window_and_prune_old_ticks(self):
        now_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
        old_ms = now_ms - 48 * 3600 * 1000
        self.db.record_orderbook_snapshot(old_ms, "ETHUSDT", 1, 2000.0, 1.0, 2000.1, 1.0, [(2000.0, 1.0)], [(2000.1, 1.0)])
        self.db.record_orderbook_snapshot(now_ms, "ETHUSDT", 2, 2001.0, 1.0, 2001.1, 1.0, [(2001.0, 1.0)], [(2001.1, 1.0)])
        self.db.record_agg_trade(old_ms, "ETHUSDT", 1, 2000.0, 1.0, False)
        self.db.record_agg_trade(now_ms, "ETHUSDT", 2, 2001.0, 1.0, False)

        snaps, trades = self.db.load_aligned_tick_window("ETHUSDT", max_snapshots=1, max_trades=10)
        self.assertEqual(len(snaps), 1)
        self.assertEqual(snaps[0]["last_update_id"], 2)
        self.assertEqual(len(trades), 1)
        self.assertEqual(trades[0]["trade_id"], 2)

        deleted = self.db.prune_old_ticks(max_age_hours=24.0, vacuum=False)
        self.assertEqual(deleted["orderbook_snapshots"], 1)
        self.assertEqual(deleted["agg_trades"], 1)
        self.assertEqual(self.db.get_counts()["orderbook_snapshots"], 1)

    def _make_live_style_engine(self, mock_ex, max_hold_sec=600.0, tp_bps=25.0, sl_bps=15.0):
        from src.engine import SikanderEngine
        from src.ml.lgbm_engine import LightGBMMetaEngine

        cfg = get_config("prod")
        cfg.trading_mode = "live"
        cfg.leverage = 5
        cfg.tp_bps = tp_bps
        cfg.sl_bps = sl_bps
        cfg.max_hold_sec = max_hold_sec
        cfg.use_ml_filter = False
        cfg.min_book_depth_usdt = 500.0
        cfg.gtx_timeout_ms = 0
        cfg.execution_log_path = ""
        cfg.trade_features_path = ""

        mock_ex.get_symbol_filters.return_value = {"step": 0.001, "tick": 0.01, "min_notional": 5.0}
        mock_ex.fetch_klines.return_value = [
            [1700000000000 + i * 60000, "1419", "1421", "1418", "1420", "100", 1700000059999]
            for i in range(25)
        ]
        mock_ex.fetch_order_book.return_value = {
            "lastUpdateId": 100,
            "bids": [["1420.00", "10.0"], ["1419.90", "10.0"]],
            "asks": [["1420.10", "10.0"], ["1420.20", "10.0"]],
        }
        return SikanderEngine(
            symbol="ETHUSDT",
            config=cfg,
            exchange=mock_ex,
            ml_engine=LightGBMMetaEngine(model_path="models/non_existent_lgbm.joblib"),
            db=self.db,
        )

    def _drive_buy_signal(self, engine, ts_ms, update_id_start=101, mid_bid="1420.00", mid_ask="1420.10"):
        for tid in range(4):
            engine.process_event({
                "e": "aggTrade", "s": "ETHUSDT", "T": ts_ms + tid * 25, "a": update_id_start * 10 + tid,
                "p": mid_ask, "q": "4.0", "m": False,
            })
        bid_qty = 25.0 + max(0, update_id_start - 101) * 5.0
        return engine.process_event({
            "e": "depthUpdate", "s": "ETHUSDT", "E": ts_ms + 150, "U": update_id_start, "u": update_id_start,
            "pu": update_id_start - 1,
            "b": [[mid_bid, f"{bid_qty:.1f}"], ["1419.80", "20.0"]],
            "a": [[mid_ask, "2.0"], ["1420.30", "4.0"]],
        })

    def test_cancel_minus_2011_and_filled_query_places_brackets_and_exits_after_max_hold(self):
        mock_ex = MagicMock()
        mock_ex.get_position.return_value = 0.0
        mock_ex.get_equity.return_value = 5.5
        mock_ex.get_balance.return_value = 5.5
        mock_ex.get_position_entry.return_value = 1420.0
        mock_ex.create_limit_order.return_value = {
            "orderId": "gtx-2011", "status": "NEW", "avgPrice": "0", "executedQty": "0"
        }
        mock_ex.cancel_order.side_effect = RuntimeError("APIError(code=-2011): Unknown order sent.")
        mock_ex.get_order_status.return_value = {
            "orderId": "gtx-2011", "status": "FILLED", "avgPrice": "1420.0", "executedQty": "0.015"
        }
        mock_ex.place_algo_order.side_effect = ["sl-algo-1", "tp-algo-1"]
        mock_ex.create_market_order.return_value = {
            "orderId": "exit-1", "status": "FILLED", "avgPrice": "1420.20", "executedQty": "0.015"
        }

        engine = self._make_live_style_engine(mock_ex, max_hold_sec=600.0, tp_bps=25.0, sl_bps=15.0)
        engine.preload_data()

        ts = 1700002000000
        dec = self._drive_buy_signal(engine, ts, update_id_start=101)
        self.assertIsNotNone(dec)
        self.assertTrue(dec.approved)
        self.assertTrue(engine.in_trade)
        self.assertEqual(engine.current_side, "BUY")
        self.assertEqual(engine.current_qty, 0.015)
        self.assertEqual(engine.entry_price, 1420.0)
        # Verify SL and TP algo brackets were placed after -2011 fill recovery
        algo_types = [c.kwargs["order_type"] for c in mock_ex.place_algo_order.call_args_list]
        self.assertEqual(algo_types, ["STOP_MARKET", "TAKE_PROFIT_MARKET"])

        # Advance past max_hold_sec=600s -> position exits cleanly
        engine.process_event({
            "e": "depthUpdate", "s": "ETHUSDT", "E": ts + 150 + 601_000, "U": 102, "u": 102, "pu": 101,
            "b": [["1420.00", "10.0"]], "a": [["1420.10", "10.0"]],
        })
        self.assertFalse(engine.in_trade)
        mock_ex.create_market_order.assert_called_once()
        self.assertTrue(mock_ex.create_market_order.call_args.kwargs.get("reduce_only"))
        self.assertEqual(self.db.get_counts()["trades"], 1)

    def test_existing_position_adopted_on_signal_and_exits(self):
        mock_ex = MagicMock()
        # Exchange already holds a short position while engine.in_trade is False
        mock_ex.get_position.return_value = -0.015
        mock_ex.get_position_entry.return_value = 1420.0
        mock_ex.get_price.return_value = 1420.05
        mock_ex.get_equity.return_value = 5.5
        mock_ex.get_balance.return_value = 5.5
        mock_ex.place_algo_order.side_effect = ["sl-adopt", "tp-adopt"]
        mock_ex.create_market_order.return_value = {
            "orderId": "exit-adopt", "status": "FILLED", "avgPrice": "1420.05", "executedQty": "0.015"
        }

        engine = self._make_live_style_engine(mock_ex, max_hold_sec=600.0, tp_bps=25.0, sl_bps=15.0)
        engine.preload_data()
        self.assertFalse(engine.in_trade)

        ts = 1700003000000
        dec = self._drive_buy_signal(engine, ts, update_id_start=101)
        self.assertIsNotNone(dec)
        self.assertTrue(dec.approved)
        # Must NOT place a duplicate entry order; must adopt existing SELL 0.015 position + brackets
        mock_ex.create_limit_order.assert_not_called()
        self.assertTrue(engine.in_trade)
        self.assertEqual(engine.current_side, "SELL")
        self.assertEqual(engine.current_qty, 0.015)
        self.assertEqual(engine.entry_price, 1420.0)
        self.assertEqual(mock_ex.place_algo_order.call_count, 2)

        # Advance past max_hold_sec=600s -> adopted position exits via reduce-only BUY
        engine.process_event({
            "e": "depthUpdate", "s": "ETHUSDT", "E": ts + 150 + 601_000, "U": 102, "u": 102, "pu": 101,
            "b": [["1420.00", "10.0"]], "a": [["1420.10", "10.0"]],
        })
        self.assertFalse(engine.in_trade)
        mock_ex.create_market_order.assert_called_once()
        self.assertEqual(mock_ex.create_market_order.call_args.kwargs.get("side"), "BUY")
        self.assertTrue(mock_ex.create_market_order.call_args.kwargs.get("reduce_only"))

    def test_market_entry_passes_result_resp_type_and_never_records_zero_qty_fill(self):
        from src.exchange import BinanceExchange

        ex = BinanceExchange.__new__(BinanceExchange)
        ex.client = MagicMock()
        ex.client.futures_create_order.return_value = {"orderId": "m-ack", "executedQty": "0"}
        ex.create_market_order(symbol="ETHUSDT", side="BUY", qty=0.015, reduce_only=False)
        self.assertEqual(ex.client.futures_create_order.call_args.kwargs.get("newOrderRespType"), "RESULT")

        # Simulate ACK/empty executedQty=0 even on status query -> EMS must NOT mark FILLED with 0 qty
        self.mock_ex.create_market_order.return_value = {"orderId": "m-zero", "avgPrice": "0", "executedQty": "0"}
        self.mock_ex.get_order_status.return_value = {
            "orderId": "m-zero", "status": "NEW", "avgPrice": "0", "executedQty": "0"
        }
        order = self.ems.submit_market_entry("ETHUSDT", "BUY", 0.015, 1420.0)
        self.assertNotEqual(order.status, OrderStatus.FILLED)
        self.assertEqual(order.status, OrderStatus.UNKNOWN)
        self.assertEqual(order.filled_qty, 0.0)

    def test_unfilled_entry_enforces_10s_cooldown_before_retry_and_worker_snapshot(self):
        mock_ex = MagicMock()
        mock_ex.get_position.return_value = 0.0
        mock_ex.get_equity.return_value = 5.5
        mock_ex.get_balance.return_value = 5.5
        mock_ex.create_limit_order.return_value = {
            "orderId": "gtx-unfilled", "status": "NEW", "avgPrice": "0", "executedQty": "0"
        }
        mock_ex.cancel_order.return_value = {"orderId": "gtx-unfilled", "status": "CANCELED"}
        mock_ex.get_order_status.return_value = {
            "orderId": "gtx-unfilled", "status": "CANCELED", "avgPrice": "0", "executedQty": "0"
        }

        engine = self._make_live_style_engine(mock_ex)
        engine.preload_data()
        engine.start_exec_worker()
        try:
            ts = 1700004000000
            dec1 = self._drive_buy_signal(engine, ts, update_id_start=101)
            self.assertIsNotNone(dec1)
            self.assertTrue(dec1.approved)
            engine._exec_queue.join()
            self.assertEqual(mock_ex.create_limit_order.call_count, 1)
            self.assertEqual(mock_ex.get_position.call_count, 1)

            # Signal 5s later (inside 10s unfilled cooldown): NO new order and NO REST get_position calls
            dec2 = self._drive_buy_signal(engine, ts + 5_000, update_id_start=102)
            self.assertIsNotNone(dec2)
            self.assertTrue(dec2.approved)
            engine._exec_queue.join()
            self.assertEqual(mock_ex.create_limit_order.call_count, 1)
            self.assertEqual(mock_ex.get_position.call_count, 1)

            # Signal 11s later (after 10s cooldown expired): retries entry
            dec3 = self._drive_buy_signal(engine, ts + 11_000, update_id_start=103)
            self.assertIsNotNone(dec3)
            self.assertTrue(dec3.approved)
            engine._exec_queue.join()
            self.assertEqual(mock_ex.create_limit_order.call_count, 2)
        finally:
            engine.stop()

    def test_shutdown_flattens_confirms_flat_cancels_and_no_deadlock(self):
        mock_ex = MagicMock()
        mock_ex.get_position.side_effect = [0.015, 0.0]
        mock_ex.get_price.return_value = 1420.0
        mock_ex.create_market_order.return_value = {
            "orderId": "shut-1", "status": "FILLED", "avgPrice": "1420.0", "executedQty": "0.015"
        }

        engine = self._make_live_style_engine(mock_ex)
        engine.in_trade = True
        engine.current_side = "BUY"
        engine.current_qty = 0.015
        engine.entry_price = 1419.5
        engine.sl_algo_id = "sl-shut"
        engine.tp_algo_id = "tp-shut"

        engine.stop()

        mock_ex.create_market_order.assert_called_once()
        self.assertEqual(mock_ex.create_market_order.call_args.kwargs.get("side"), "SELL")
        self.assertTrue(mock_ex.create_market_order.call_args.kwargs.get("reduce_only"))
        self.assertEqual(mock_ex.get_position.call_count, 2)
        mock_ex.cancel_all_algo_orders.assert_called_once_with("ETHUSDT", ["sl-shut", "tp-shut"])
        self.assertFalse(engine.in_trade)

    def _setup_delayed_fill_engine(self, min_hold_sec=2.0):
        mock_ex = MagicMock()
        mock_ex.get_position.return_value = 0.0
        mock_ex.get_equity.return_value = 5.5
        mock_ex.get_balance.return_value = 5.5
        mock_ex.get_position_entry.return_value = 1420.0
        mock_ex.create_limit_order.return_value = {
            "orderId": "gtx-delay", "status": "NEW", "avgPrice": "0", "executedQty": "0"
        }
        ts = 1700005000000
        # Signal fires at ts + 150; exchange reports fill 2000ms later (ts + 2150)
        mock_ex.get_order_status.return_value = {
            "orderId": "gtx-delay",
            "status": "FILLED",
            "avgPrice": "1420.0",
            "executedQty": "0.015",
            "updateTime": ts + 2150,
        }
        mock_ex.place_algo_order.side_effect = ["sl-delay", "tp-delay"]
        mock_ex.create_market_order.return_value = {
            "orderId": "exit-delay", "status": "FILLED", "avgPrice": "1419.50", "executedQty": "0.015"
        }
        engine = self._make_live_style_engine(mock_ex, max_hold_sec=600.0, tp_bps=25.0, sl_bps=15.0)
        engine.config.min_hold_sec = min_hold_sec
        engine.config.gtx_timeout_ms = 50
        engine.preload_data()
        dec = self._drive_buy_signal(engine, ts, update_id_start=101)
        self.assertIsNotNone(dec)
        self.assertTrue(dec.approved)
        self.assertTrue(engine.in_trade)
        self.assertEqual(engine.entry_ts_ms, ts + 2150)
        return engine, mock_ex, ts + 2150

    def test_delayed_fill_adverse_flow_3_4bps_stays_open_until_min_hold_sec(self):
        engine, mock_ex, fill_ts = self._setup_delayed_fill_engine(min_hold_sec=2.0)

        # Send strong sell flow and drop mid -3.4 bps (1419.517) ONLY 1.0s after fill (< MIN_HOLD_SEC=2.0s),
        # even though it is >3.0s since signal time!
        for tid in range(6):
            engine.process_event({
                "e": "aggTrade", "s": "ETHUSDT", "T": fill_ts + 800 + tid * 20, "a": 9000 + tid,
                "p": "1419.50", "q": "10.0", "m": True,
            })
        engine.process_event({
            "e": "depthUpdate", "s": "ETHUSDT", "E": fill_ts + 1000, "U": 102, "u": 102, "pu": 101,
            "b": [["1420.00", "0"], ["1419.90", "0"], ["1419.80", "0"], ["1419.50", "2.0"], ["1419.40", "2.0"]],
            "a": [["1419.534", "30.0"], ["1420.10", "0"], ["1420.20", "0"], ["1420.30", "0"]],
        })
        self.assertTrue(engine.in_trade)
        mock_ex.create_market_order.assert_not_called()

        # Once MIN_HOLD_SEC (2.0s) has elapsed after the fill (at fill_ts + 2100), adverse flow exits + logs Held/Move
        for tid in range(6):
            engine.process_event({
                "e": "aggTrade", "s": "ETHUSDT", "T": fill_ts + 1950 + tid * 20, "a": 9100 + tid,
                "p": "1419.50", "q": "10.0", "m": True,
            })
        with self.assertLogs("Sikander.PostTrade", level="INFO") as cm:
            engine.process_event({
                "e": "depthUpdate", "s": "ETHUSDT", "E": fill_ts + 2100, "U": 103, "u": 103, "pu": 102,
                "b": [["1419.50", "1.5"]],
                "a": [["1419.534", "35.0"]],
            })
        self.assertFalse(engine.in_trade)
        mock_ex.create_market_order.assert_called_once()
        close_log = "\n".join(cm.output)
        self.assertIn("Reason=MICRO_FLOW_FLIP_BEAR", close_log)
        self.assertIn("Held=2.1s", close_log)
        self.assertIn("Move=", close_log)

    def test_price_16bps_against_right_after_fill_triggers_stop_loss_immediately(self):
        engine, mock_ex, fill_ts = self._setup_delayed_fill_engine(min_hold_sec=2.0)

        # Only 0.2s after fill (< min_hold_sec), price drops -16 bps against BUY @ 1420.0 -> ~1417.728
        engine.process_event({
            "e": "depthUpdate", "s": "ETHUSDT", "E": fill_ts + 200, "U": 102, "u": 102, "pu": 101,
            "b": [["1420.00", "0"], ["1419.90", "0"], ["1419.80", "0"], ["1417.70", "5.0"]],
            "a": [["1420.10", "0"], ["1420.20", "0"], ["1420.30", "0"], ["1417.75", "15.0"]],
        })
        self.assertFalse(engine.in_trade)
        mock_ex.create_market_order.assert_called_once()
        self.assertTrue(mock_ex.create_market_order.call_args.kwargs.get("reduce_only"))

    def test_paper_mode_zero_private_calls_and_post_only_trade_through_fill(self):
        from src.exchange import BinanceExchange
        from src.engine import SikanderEngine
        from src.ml.lgbm_engine import LightGBMMetaEngine

        mock_client = MagicMock()
        mock_client.futures_exchange_info.return_value = {
            "symbols": [{
                "symbol": "ETHUSDT",
                "filters": [
                    {"filterType": "LOT_SIZE", "stepSize": "0.001"},
                    {"filterType": "PRICE_FILTER", "tickSize": "0.01"},
                    {"filterType": "MIN_NOTIONAL", "notional": "5.0"},
                ],
            }]
        }
        mock_client.futures_klines.return_value = [
            [1700000000000 + i * 60000, "1419", "1421", "1418", "1420", "100", 1700000059999]
            for i in range(25)
        ]
        mock_client.futures_order_book.return_value = {
            "lastUpdateId": 100,
            "bids": [["1420.00", "10.0"], ["1419.80", "10.0"]],
            "asks": [["1420.10", "10.0"], ["1420.20", "10.0"]],
        }
        mock_client.futures_symbol_ticker.return_value = {"symbol": "ETHUSDT", "price": "1420.05"}

        ex = BinanceExchange("key", "secret", paper_mode=True, sim_balance=5.0)
        ex.client = mock_client
        ex.session = MagicMock()

        cfg = get_config("dev")
        cfg.trading_mode = "paper"
        cfg.leverage = 5
        cfg.use_ml_filter = False
        cfg.min_hold_sec = 0.0
        engine = SikanderEngine(
            symbol="ETHUSDT",
            config=cfg,
            exchange=ex,
            ml_engine=LightGBMMetaEngine(model_path="models/non_existent_lgbm.joblib"),
            db=self.db,
        )
        engine.preload_data()
        self.assertAlmostEqual(ex.get_balance("USDT"), 5.0, places=2)
        self.assertAlmostEqual(ex.get_equity("USDT"), 5.0, places=2)

        # Post-only GTX order at 1420.00 rests NEW and must NOT fill on touch or equality trade
        ex.on_paper_book_update("ETHUSDT", 1420.00, 1420.10, 1700001000000)
        ord_resp = ex.create_limit_order("ETHUSDT", "BUY", 0.015, 1420.00, time_in_force="GTX")
        self.assertEqual(ord_resp["status"], "NEW")
        ex.on_paper_market_trade("ETHUSDT", 1420.00, 1700001000500)
        self.assertEqual(ex.get_order_status("ETHUSDT", ord_resp["orderId"])["status"], "NEW")
        self.assertEqual(ex.get_position("ETHUSDT"), 0.0)

        # Market trades strictly through 1420.00 (1419.99 < 1420.00) -> fills cleanly in memory
        ex.on_paper_market_trade("ETHUSDT", 1419.99, 1700001001000)
        st = ex.get_order_status("ETHUSDT", ord_resp["orderId"])
        self.assertEqual(st["status"], "FILLED")
        self.assertAlmostEqual(float(st["executedQty"]), 0.015, places=3)
        self.assertAlmostEqual(ex.get_position("ETHUSDT"), 0.015, places=3)

        # Market exit & algo brackets simulated in memory without touching private client or session
        ex.set_leverage("ETHUSDT", 5)
        aid = ex.place_algo_order("ETHUSDT", "SELL", "STOP_MARKET", 1417.0, 0.015)
        ex.cancel_algo_order("ETHUSDT", aid)
        ex.create_market_order("ETHUSDT", "SELL", 0.015, reduce_only=True)
        self.assertEqual(ex.get_position("ETHUSDT"), 0.0)
        ex.cancel_all_algo_orders("ETHUSDT")

        mock_client.futures_change_leverage.assert_not_called()
        mock_client.futures_account.assert_not_called()
        mock_client.futures_position_information.assert_not_called()
        mock_client.futures_create_order.assert_not_called()
        mock_client.futures_get_order.assert_not_called()
        mock_client.futures_cancel_order.assert_not_called()
        mock_client.futures_get_open_orders.assert_not_called()
        mock_client.futures_cancel_all_open_orders.assert_not_called()
        ex.session.post.assert_not_called()
        ex.session.delete.assert_not_called()

    def test_ml_filter_off_ignores_model_probability_completely(self):
        from src.alpha.alpha_engine import CandidateSignal
        from src.arbitration.arbitrator import SignalArbitrator
        from src.ml.lgbm_engine import MLPredictionResult
        from tests.test_unit_alpha_lgbm_arbitration import _make_micro

        cfg = BaseConfig(use_ml_filter=False, execution_mode="hybrid")
        arb = SignalArbitrator(cfg)
        micro = _make_micro(spread_bps=0.5)
        cands = [
            CandidateSignal("MOMENTUM_FLOW", "BUY", 1.2, 12.0, 30.0, "c1"),
            CandidateSignal("STAT_ZSCORE_MICRO", "BUY", 1.6, 15.0, 30.0, "c2"),
        ]
        ml_a = {
            0: MLPredictionResult(0.95, 25.0, True, True, "HIGH"),
            1: MLPredictionResult(0.15, -5.0, False, True, "LOW"),
        }
        ml_b = {
            0: MLPredictionResult(0.10, -8.0, False, True, "LOW"),
            1: MLPredictionResult(0.92, 22.0, True, True, "HIGH"),
        }
        dec_a = arb.arbitrate(cands, ml_a, micro)
        dec_b = arb.arbitrate(cands, ml_b, micro)

        self.assertEqual(dec_a, dec_b)
        self.assertTrue(dec_a.approved)
        self.assertEqual(dec_a.execution_mode, "MAKER_GTX")
        self.assertEqual(dec_a.side, "BUY")

    def test_maker_entry_net_edge_subtracts_7_bps(self):
        from src.alpha.alpha_engine import CandidateSignal
        from src.arbitration.arbitrator import SignalArbitrator
        from tests.test_unit_alpha_lgbm_arbitration import _make_micro

        cfg = BaseConfig(use_ml_filter=False, execution_mode="hybrid")
        self.assertAlmostEqual(cfg.maker_fee_bps, 7.0)
        self.assertAlmostEqual(cfg.taker_fee_bps, 10.0)
        arb = SignalArbitrator(cfg)
        cand = [CandidateSignal("MOMENTUM_FLOW", "BUY", 1.5, 12.0, 30.0, "c1")]
        dec = arb.arbitrate(cand, {}, _make_micro(spread_bps=0.5))
        self.assertTrue(dec.approved)
        self.assertEqual(dec.execution_mode, "MAKER_GTX")
        self.assertAlmostEqual(dec.expected_net_edge_bps, 5.0, places=4)


if __name__ == "__main__":
    unittest.main()
