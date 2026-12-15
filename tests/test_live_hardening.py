import csv
import json
import os
import tempfile
import time
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

from config import get_config
from config.base_config import BaseConfig
from scripts.check_live_gate import check_live_gate, compute_strategy_hash
from scripts.live_report import format_report
from src.engine import SikanderEngine
from src.ml.lgbm_engine import LightGBMMetaEngine
from src.monitoring.research_logger import EXECUTION_LOG_COLUMNS, TRADE_FEATURES_COLUMNS
from src.storage.database import TradingDatabase


class TestLiveHardening(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db = TradingDatabase(db_path=":memory:")

    def tearDown(self):
        self.db.close()
        self.tmpdir.cleanup()

    def _make_engine(self, mock_ex, trading_mode="live"):
        cfg = get_config("prod")
        cfg.trading_mode = trading_mode
        cfg.leverage = 5
        cfg.tp_bps = 25.0
        cfg.sl_bps = 15.0
        cfg.max_hold_sec = 600.0
        cfg.min_hold_sec = 2.0
        cfg.use_ml_filter = False
        cfg.min_book_depth_usdt = 500.0
        cfg.gtx_timeout_ms = 0
        cfg.execution_log_path = os.path.join(self.tmpdir.name, "execution_log.csv")
        cfg.trade_features_path = os.path.join(self.tmpdir.name, "trade_features.csv")
        cfg.kill_file_path = os.path.join(self.tmpdir.name, "KILL")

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
        mock_ex.get_server_time.return_value = None
        return SikanderEngine(
            symbol="ETHUSDT",
            config=cfg,
            exchange=mock_ex,
            ml_engine=LightGBMMetaEngine(model_path="models/non_existent_lgbm.joblib"),
            db=self.db,
        )

    def _drive_signal(self, engine, ts_ms, update_id=101):
        for tid in range(4):
            engine.process_event({
                "e": "aggTrade", "s": "ETHUSDT", "T": ts_ms + tid * 25, "a": update_id * 10 + tid,
                "p": "1420.10", "q": "4.0", "m": False,
            })
        bid_qty = 25.0 + max(0, update_id - 101) * 5.0
        return engine.process_event({
            "e": "depthUpdate", "s": "ETHUSDT", "E": ts_ms + 150, "U": update_id, "u": update_id,
            "pu": update_id - 1,
            "b": [["1420.00", f"{bid_qty:.1f}"], ["1419.80", "20.0"]],
            "a": [["1420.10", "2.0"], ["1420.30", "4.0"]],
        })

    def test_kill_file_closes_position_confirms_flat_logs_once_and_blocks_entries(self):
        mock_ex = MagicMock()
        mock_ex.get_position.side_effect = [0.015, 0.0, 0.0, 0.0]
        mock_ex.get_price.return_value = 1420.0
        mock_ex.create_market_order.return_value = {
            "orderId": "kill-exit-1", "status": "FILLED", "avgPrice": "1420.0", "executedQty": "0.015"
        }

        engine = self._make_engine(mock_ex)
        engine.preload_data()
        engine.in_trade = True
        engine.current_side = "BUY"
        engine.current_qty = 0.015
        engine.entry_price = 1419.0
        engine.entry_ts_ms = 1700001000000
        engine._opened_wall_ts = time.time() - 5.0

        with open(engine.config.kill_file_path, "w", encoding="utf-8") as f:
            f.write("halt")

        ts = 1700002000000
        with self.assertLogs("Sikander.Engine", level="WARNING") as cm:
            self._drive_signal(engine, ts, update_id=101)
            # Second event must idle and NOT repeat the KILL log or open a new position
            self._drive_signal(engine, ts + 2000, update_id=102)

        kill_logs = [line for line in cm.output if "[KILL SWITCH] KILL file detected" in line]
        self.assertEqual(len(kill_logs), 1)
        self.assertFalse(engine.in_trade)
        mock_ex.create_market_order.assert_called_once()
        self.assertEqual(mock_ex.create_market_order.call_args.kwargs.get("side"), "SELL")
        self.assertTrue(mock_ex.create_market_order.call_args.kwargs.get("reduce_only"))
        mock_ex.create_limit_order.assert_not_called()

    def test_consec_loss_and_daily_loss_usdt_halts_and_utc_reset(self):
        mock_ex = MagicMock()
        engine = self._make_engine(mock_ex)
        engine.config.max_consec_losses = 6
        engine.config.max_daily_loss_usdt = 0.5
        engine.risk_engine.max_consec_losses = 6
        engine.risk_engine.max_daily_loss_usdt = 0.5

        # 5 consecutive small losses -> still allowed
        for _ in range(5):
            engine.pms.record_closed_trade(-0.05)
        res = engine.risk_engine.check_trade_loss_limits(
            "ETHUSDT", engine.pms.consecutive_losses, engine.pms.daily_realized_pnl_usdt
        )
        self.assertIsNone(res)
        self.assertFalse(engine.risk_engine.halted)

        # 6th consecutive loss triggers CONSEC_LOSSES_HALT
        engine.pms.record_closed_trade(-0.05)
        res = engine.risk_engine.check_trade_loss_limits(
            "ETHUSDT", engine.pms.consecutive_losses, engine.pms.daily_realized_pnl_usdt
        )
        self.assertIsNotNone(res)
        self.assertEqual(res.code, "CONSEC_LOSSES_HALT")
        self.assertTrue(engine.risk_engine.halted)

        # KILL file presence must NOT reset the halt or counters
        with open(engine.config.kill_file_path, "w", encoding="utf-8") as f:
            f.write("1")
        mock_ex.get_position.return_value = 0.0
        engine._handle_kill_switch()
        self.assertTrue(engine.risk_engine.halted)
        self.assertEqual(engine.pms.consecutive_losses, 6)

        # Next UTC day resets consecutive losses, daily PnL, and clears halt
        tomorrow = datetime.now(timezone.utc) + timedelta(days=1)
        self.assertTrue(engine.pms.check_daily_reset(now_utc=tomorrow))
        engine.risk_engine.reset_daily_halt()
        self.assertFalse(engine.risk_engine.halted)
        self.assertEqual(engine.pms.consecutive_losses, 0)
        self.assertAlmostEqual(engine.pms.daily_realized_pnl_usdt, 0.0)

        # Daily realized loss exceeding 0.5 USDT triggers DAILY_LOSS_USDT_HALT
        engine.pms.record_closed_trade(-0.55)
        res2 = engine.risk_engine.check_trade_loss_limits(
            "ETHUSDT", engine.pms.consecutive_losses, engine.pms.daily_realized_pnl_usdt
        )
        self.assertIsNotNone(res2)
        self.assertEqual(res2.code, "DAILY_LOSS_USDT_HALT")
        self.assertTrue(engine.risk_engine.halted)

    def test_stale_book_ws_idle_and_clock_skew_each_block_entry(self):
        mock_ex = MagicMock()
        mock_ex.get_position.return_value = 0.0
        mock_ex.get_equity.return_value = 5.5
        mock_ex.get_balance.return_value = 5.5
        engine = self._make_engine(mock_ex)
        engine.preload_data()

        from src.arbitration.arbitrator import ArbitratedDecision
        from src.engine import PriceSnapshot

        dec = ArbitratedDecision(True, "BUY", "MOMENTUM_FLOW", "MAKER_GTX", 0.0, 12.0, 5.0, False, "OK")
        now_ms = int(time.time() * 1000)
        snap = PriceSnapshot(now_ms, 1420.05, 1420.00, 0.7, 5000.0)

        # 1. Stale book (> 500 ms)
        engine._last_book_wall_ts = time.time() - 0.8
        engine._execute_entry_snapshot(dec, snap)
        mock_ex.create_limit_order.assert_not_called()

        # 2. WebSocket idle (> 1s)
        engine._last_book_wall_ts = time.time()
        engine._last_stale_log_ts = 0.0
        engine.ws_client = MagicMock()
        engine.ws_client.last_message_ts = time.time() - 1.5
        engine._execute_entry_snapshot(dec, snap)
        mock_ex.create_limit_order.assert_not_called()

        # 3. Clock skew (> 1s)
        engine.ws_client.last_message_ts = time.time()
        engine._last_stale_log_ts = 0.0
        engine._last_clock_check_ts = 0.0
        mock_ex.get_server_time.return_value = int(time.time() * 1000) - 2500
        engine._execute_entry_snapshot(dec, snap)
        mock_ex.create_limit_order.assert_not_called()

    def test_live_gate_pass_fail_expired_hash_mismatch_missing_and_override(self):
        cfg = get_config("prod")
        report_path = os.path.join(self.tmpdir.name, "validation_report.json")
        now_dt = datetime(2026, 12, 15, 10, 0, 0, tzinfo=timezone.utc)
        valid_hash = compute_strategy_hash(cfg)

        def _write_report(**overrides):
            data = {
                "generated_at": (now_dt - timedelta(days=2)).isoformat(),
                "strategy_hash": valid_hash,
                "oos_days": 14,
                "oos_trades": 420,
                "oos_mean_net_bps": 2.4,
                "oos_ci95_low_bps": 0.45,
                "oos_positive_day_fraction": 0.71,
            }
            data.update(overrides)
            with open(report_path, "w", encoding="utf-8") as f:
                json.dump(data, f)

        # Missing report -> failed
        ok_miss, _ = check_live_gate(cfg, report_path=report_path, now_utc=now_dt)
        self.assertFalse(ok_miss)

        # Pass
        _write_report()
        ok_pass, msg_pass = check_live_gate(cfg, report_path=report_path, now_utc=now_dt)
        self.assertTrue(ok_pass, msg_pass)

        # Fail (trades below 300 / ci95_low <= 0 / pos_fraction < 0.6 / oos_days < 10)
        _write_report(oos_trades=150)
        self.assertFalse(check_live_gate(cfg, report_path=report_path, now_utc=now_dt)[0])
        _write_report(oos_ci95_low_bps=0.0)
        self.assertFalse(check_live_gate(cfg, report_path=report_path, now_utc=now_dt)[0])
        _write_report(oos_positive_day_fraction=0.5)
        self.assertFalse(check_live_gate(cfg, report_path=report_path, now_utc=now_dt)[0])
        _write_report(oos_days=9)
        self.assertFalse(check_live_gate(cfg, report_path=report_path, now_utc=now_dt)[0])

        # Expired report (> 14 days old)
        _write_report(generated_at=(now_dt - timedelta(days=15)).isoformat())
        ok_exp, msg_exp = check_live_gate(cfg, report_path=report_path, now_utc=now_dt)
        self.assertFalse(ok_exp)
        self.assertIn("expired", msg_exp)

        # Strategy hash mismatch
        _write_report(strategy_hash="0" * 64)
        ok_hash, msg_hash = check_live_gate(cfg, report_path=report_path, now_utc=now_dt)
        self.assertFalse(ok_hash)
        self.assertIn("strategy_hash mismatch", msg_hash)

        # CLI gate refusal without --override-gate when TRADING_MODE=live & missing report
        import bot

        with patch("bot.check_live_gate", return_value=(False, "Validation report missing")):
            with patch("sys.argv", ["bot.py", "--env", "prod", "--mode", "live"]):
                with self.assertLogs("Sikander.Main", level="ERROR") as err_cm:
                    with self.assertRaises(SystemExit) as cm_exit:
                        bot.main()
                    self.assertEqual(cm_exit.exception.code, 2)
                self.assertIn("LIVE START GATE FAILED", "\n".join(err_cm.output))

            # With --override-gate: logs loud WARNING and proceeds into engine startup (mocked cleanly)
            fake_ex = MagicMock()
            fake_eng = MagicMock()
            with patch("sys.argv", ["bot.py", "--env", "prod", "--mode", "live", "--override-gate"]), \
                 patch("bot.BinanceExchange", return_value=fake_ex), \
                 patch("bot.LightGBMMetaEngine", return_value=MagicMock()), \
                 patch("bot.SikanderEngine", return_value=fake_eng) as cls_eng:
                with self.assertLogs("Sikander.Main", level="WARNING") as warn_cm:
                    bot.main()
                self.assertIn("LIVE START GATE OVERRIDDEN", "\n".join(warn_cm.output))
                self.assertTrue(cls_eng.call_args.kwargs.get("gate_overridden"))
                fake_eng.start.assert_called_once()

            # Paper & testnet modes remain unaffected even when live gate fails
            fake_ex_p = MagicMock()
            fake_eng_p = MagicMock()
            with patch("sys.argv", ["bot.py", "--env", "dev", "--mode", "paper"]), \
                 patch("bot.BinanceExchange", return_value=fake_ex_p), \
                 patch("bot.LightGBMMetaEngine", return_value=MagicMock()), \
                 patch("bot.SikanderEngine", return_value=fake_eng_p):
                bot.main()
                fake_eng_p.start.assert_called_once()

    def test_hedge_mode_refuses_to_start_and_paper_mode_default_unchanged(self):
        self.assertEqual(BaseConfig().trading_mode, "paper")
        self.assertEqual(get_config("dev").trading_mode, "paper")

        mock_ex = MagicMock()
        mock_ex.get_position_mode.return_value = {"dualSidePosition": True}
        mock_ex.get_margin_mode.return_value = "CROSS / SINGLE_ASSET"
        engine = self._make_engine(mock_ex, trading_mode="live")
        with self.assertRaises(RuntimeError):
            engine.startup_sanity_check()

        # One-way mode succeeds, cancels stray open orders, and adopts existing position
        mock_ex.get_position_mode.return_value = {"dualSidePosition": False}
        mock_ex.get_position.return_value = 0.015
        mock_ex.get_position_entry.return_value = 1420.0
        mock_ex.get_price.return_value = 1420.0
        mock_ex.place_algo_order.side_effect = ["sl-1", "tp-1"]
        engine.startup_sanity_check()
        mock_ex.cancel_all_algo_orders.assert_called()
        self.assertTrue(engine.in_trade)
        self.assertEqual(engine.current_side, "BUY")

    def test_research_csv_columns_populated_and_live_report_runs_offline(self):
        mock_ex = MagicMock()
        mock_ex.get_position.return_value = 0.0
        mock_ex.get_equity.return_value = 5.5
        mock_ex.get_balance.return_value = 5.5
        mock_ex.get_position_entry.return_value = 1420.0
        mock_ex.create_limit_order.return_value = {
            "orderId": "gtx-csv-1", "status": "FILLED", "avgPrice": "1420.0", "executedQty": "0.015",
            "updateTime": 1700002000200,
        }
        mock_ex.place_algo_order.side_effect = ["sl-csv", "tp-csv"]
        mock_ex.create_market_order.return_value = {
            "orderId": "exit-csv-1", "status": "FILLED", "avgPrice": "1423.60", "executedQty": "0.015",
            "updateTime": 1700002005200,
        }

        engine = self._make_engine(mock_ex, trading_mode="live")
        engine.preload_data()
        ts = 1700002000000
        dec = self._drive_signal(engine, ts, update_id=101)
        self.assertTrue(dec.approved)
        self.assertTrue(engine.in_trade)

        # Trigger +25.4 bps TP hit cleanly
        engine.process_event({
            "e": "depthUpdate", "s": "ETHUSDT", "E": ts + 5200, "U": 102, "u": 102, "pu": 101,
            "b": [["1420.00", "0"], ["1419.90", "0"], ["1419.80", "0"], ["1423.55", "10.0"]],
            "a": [["1420.10", "0"], ["1420.20", "0"], ["1420.30", "0"], ["1423.65", "10.0"]],
        })
        self.assertFalse(engine.in_trade)

        with open(engine.config.execution_log_path, "r", encoding="utf-8", newline="") as f:
            exec_reader = csv.DictReader(f)
            self.assertEqual(exec_reader.fieldnames, EXECUTION_LOG_COLUMNS)
            exec_rows = list(exec_reader)
        self.assertEqual(len(exec_rows), 2)
        self.assertEqual(exec_rows[0]["order_role"], "ENTRY")
        self.assertEqual(exec_rows[1]["order_role"], "EXIT")

        with open(engine.config.trade_features_path, "r", encoding="utf-8", newline="") as f:
            trade_reader = csv.DictReader(f)
            self.assertEqual(trade_reader.fieldnames, TRADE_FEATURES_COLUMNS)
            trade_rows = list(trade_reader)
        self.assertEqual(len(trade_rows), 1)
        self.assertEqual(trade_rows[0]["side"], "BUY")
        self.assertEqual(trade_rows[0]["setup_source"], "MOMENTUM_FLOW")
        self.assertIn("TAKE_PROFIT_HIT", trade_rows[0]["exit_reason"])

        report_text = format_report(engine.config.trade_features_path, engine.config.execution_log_path)
        self.assertIn("OVERALL (n=1)", report_text)
        self.assertIn("BY EXIT REASON", report_text)
        self.assertIn("BY SIDE", report_text)
        self.assertIn("BY SETUP SOURCE", report_text)


if __name__ == "__main__":
    unittest.main()
