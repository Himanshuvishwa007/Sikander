import unittest
from unittest.mock import MagicMock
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
        self.mock_ex.create_market_order.return_value = {"orderId": "ord-1"}
        self.mock_ex.place_algo_order.side_effect = ["sl-1", "tp-1"]
        self.ems = BinanceExecutionEngine(self.mock_ex, self.oms)
        self.post_trade = PostTradeSystem("ETHUSDT", pms=self.pms, oms=self.oms, db=self.db)

    def test_risk_veto_drawdown_and_daily_loss_circuit_breakers(self):
        # Normal approved check
        ok = self.risk.pre_trade_check(
            symbol="ETHUSDT", side="BUY", quantity=0.5, price=2000.0,
            balance=500.0, min_notional=5.0, in_trade=False, cooldown=0,
            exchange_position=0.0, drawdown_pct=0.02, daily_pnl_pct=-0.01
        )
        self.assertTrue(ok.approved)

        # Daily loss breach -> halt
        veto = self.risk.pre_trade_check(
            symbol="ETHUSDT", side="BUY", quantity=0.5, price=2000.0,
            balance=500.0, min_notional=5.0, in_trade=False, cooldown=0,
            exchange_position=0.0, drawdown_pct=0.06, daily_pnl_pct=-0.13
        )
        self.assertFalse(veto.approved)
        self.assertEqual(veto.code, "DAILY_LOSS_HALT")
        self.assertTrue(self.risk.halted)
        self.assertGreaterEqual(self.db.get_counts()["risk_events"], 1)

    def test_oms_ems_and_post_trade_reconciliation(self):
        entry = self.ems.submit_market_entry("ETHUSDT", "BUY", 0.5, 2000.0)
        self.assertEqual(entry.status, OrderStatus.FILLED)

        targets = self.risk.calculate_targets("BUY", 2000.0, tick_size=0.01)
        self.assertAlmostEqual(targets.take_profit, 2028.0, places=2)
        self.assertAlmostEqual(targets.stop_loss, 1982.0, places=2)

        sl = self.ems.submit_conditional_bracket("ETHUSDT", "SELL", "STOP_MARKET", targets.stop_loss, 0.5, entry.client_order_id)
        tp = self.ems.submit_conditional_bracket("ETHUSDT", "SELL", "TAKE_PROFIT_MARKET", targets.take_profit, 0.5, entry.client_order_id)
        self.oms.register_bracket(entry.client_order_id, sl.client_order_id, tp.client_order_id)

        summary = self.post_trade.reconcile_closed_position(
            side="BUY", entry_price=2000.0, exit_price=2028.0, quantity=0.5, exit_reason="TAKE_PROFIT", leverage=3
        )
        self.assertGreater(summary.net_pnl, 0.0)
        self.assertGreater(self.pms.current_balance, 500.0)
        counts = self.db.get_counts()
        self.assertEqual(counts["orders"], 3)
        self.assertEqual(counts["trades"], 1)
        self.assertEqual(counts["reconciliations"], 1)

    def test_preload_excludes_open_candle_and_prevents_rest_duplicate(self):
        from src.engine import SikanderEngine
        from src.ml_filter import MLMetaFilter

        self.mock_ex.get_symbol_filters.return_value = {"step": 0.001, "tick": 0.01, "min_notional": 5.0}
        # 40 closed candles (ts 1000..40000) + 1 trailing unclosed candle (ts 41000)
        klines = [
            [1000 * (i + 1), 2000.0, 2005.0, 1995.0, 2001.0, 100.0]
            for i in range(41)
        ]
        self.mock_ex.fetch_klines.return_value = klines

        engine = SikanderEngine(
            symbol="ETHUSDT",
            config=self.cfg,
            exchange=self.mock_ex,
            ml_filter=MLMetaFilter(model_path="models/non_existent.joblib"),
            db=self.db,
        )
        engine.preload_data()
        # Should warm up only the 40 closed candles and exclude ts=41000
        self.assertEqual(engine.indicators.candle_count, 40)
        self.assertEqual(engine.market_data.last_candle_ts, 40000)

        # Run one iteration of run_rest_polling and ensure it does NOT duplicate ts=40000
        self.mock_ex.fetch_klines.return_value = [klines[-3], klines[-2], klines[-1]]
        engine.on_kline = MagicMock()
        engine.stop_event.wait = MagicMock(side_effect=lambda _: engine.stop_event.set())
        engine.run_rest_polling(fallback_duration_sec=60)
        engine.on_kline.assert_not_called()

    def test_live_mode_small_balance_does_not_trigger_false_drawdown_halt(self):
        from config import get_config
        from src.engine import SikanderEngine
        from src.ml_filter import MLMetaFilter

        prod_cfg = get_config("prod")
        prod_cfg.leverage = 4
        self.mock_ex.get_symbol_filters.return_value = {"step": 0.001, "tick": 0.01, "min_notional": 20.0}
        self.mock_ex.get_position.return_value = 0.0
        self.mock_ex.get_balance.return_value = 6.0  # $6 live wallet @ 3-4x leverage (< $100 sim default)
        self.mock_ex.get_position_entry.return_value = 1700.0
        self.mock_ex.create_market_order.return_value = {"orderId": "mkt-live-1"}
        self.mock_ex.place_algo_order.side_effect = ["sl-live-1", "tp-live-1"]

        engine = SikanderEngine(
            symbol="ETHUSDT",
            config=prod_cfg,
            exchange=self.mock_ex,
            ml_filter=MLMetaFilter(model_path="models/non_existent.joblib"),
            db=self.db,
        )
        engine.place_trade(side="SELL", price=1700.0, ml_confidence=0.60)
        self.assertFalse(engine.risk_engine.halted)
        self.assertAlmostEqual(engine.pms.current_drawdown_pct, 0.0)
        self.assertTrue(engine.in_trade)

    def test_daily_loss_halt_resets_on_utc_rollover_and_loss_cooldown(self):
        from datetime import datetime, timezone, timedelta

        # Trigger DAILY_LOSS_HALT (-13% <= -12%)
        veto = self.risk.pre_trade_check(
            symbol="ETHUSDT", side="BUY", quantity=0.5, price=2000.0,
            balance=500.0, min_notional=5.0, in_trade=False, cooldown=0,
            exchange_position=0.0, drawdown_pct=0.05, daily_pnl_pct=-0.13
        )
        self.assertFalse(veto.approved)
        self.assertEqual(veto.code, "DAILY_LOSS_HALT")
        self.assertTrue(self.risk.halted)

        # Roll UTC day forward -> PMS resets daily baseline and Risk resets DAILY_LOSS_HALT
        tomorrow = datetime.now(timezone.utc) + timedelta(days=1)
        self.assertTrue(self.pms.check_daily_reset(now_utc=tomorrow))
        self.risk.reset_daily_halt()
        self.assertFalse(self.risk.halted)

        # MAX_DRAWDOWN_HALT must remain sticky even after UTC rollover
        self.risk.pre_trade_check(
            symbol="ETHUSDT", side="BUY", quantity=0.5, price=2000.0,
            balance=500.0, min_notional=5.0, in_trade=False, cooldown=0,
            exchange_position=0.0, drawdown_pct=0.20, daily_pnl_pct=-0.02
        )
        self.assertEqual(self.risk.halt_code, "MAX_DRAWDOWN_HALT")
        self.risk.reset_daily_halt()
        self.assertTrue(self.risk.halted)

    def test_regime_shift_exit_closes_underwater_trend_trade_on_flip(self):
        from src.engine import SikanderEngine
        from src.ml_filter import MLMetaFilter
        from src.indicators import IndicatorValues

        self.mock_ex.get_symbol_filters.return_value = {"step": 0.001, "tick": 0.01, "min_notional": 5.0}
        self.mock_ex.create_market_order.return_value = {"orderId": "close-1"}
        engine = SikanderEngine(
            symbol="ETHUSDT",
            config=self.cfg,
            exchange=self.mock_ex,
            ml_filter=MLMetaFilter(model_path="models/non_existent.joblib"),
            db=self.db,
        )
        engine.in_trade = True
        engine.current_side = "SELL"
        engine.current_setup = "TREND_BEAR_RALLY"
        engine.entry_price = 2000.0
        engine.current_qty = 0.5
        engine.current_sl = 2018.0
        engine.bars_in_trade = 18

        flipped_bull_vals = IndicatorValues(
            vwap=2002.0, vwap_std=5.0, upper_band=2010.0, lower_band=1994.0,
            rsi=60.0, adx=28.0, atr=4.0, ema=1995.0, ema_fast=2004.0,
            ema_macro=1990.0, ema_slope=1.5,
            alpha_features={
                "atr_pct": 0.002, "rsi": 60.0, "rsi_slope_3": 2.0, "adx": 28.0,
                "di_diff": 14.0, "atr_ratio": 1.1, "atr_rank_24h": 0.5, "range_atr": 1.0,
                "body_ratio": 0.4, "upper_wick": 0.1, "lower_wick": 0.1, "volume_ratio": 1.2,
                "consec_bars": 2.0, "ret_1_atr": 0.5, "ret_3_atr": 1.0, "ret_12_atr": 2.0,
                "ret_48_atr": 2.5, "ret_96_atr": 2.0, "ret_288_atr": 1.5, "vwap_zscore": 1.0,
                "band_width_pct": 0.01, "pos_2h": 0.8, "pos_8h": 0.7, "pos_24h": 0.6,
                "ema_fast_dist_atr": 0.6, "ema_slow_dist_atr": 1.2,
                "ema_fast_slope_atr": 0.4, "ema_slow_slope_atr": 0.45,
            },
        )
        reason = engine.alpha_engine.check_regime_exit(
            side="SELL", setup_name="TREND_BEAR_RALLY", indicators=flipped_bull_vals,
            bars_held=18, entry_price=2000.0, current_price=2006.0,
        )
        self.assertIsNotNone(reason)
        engine.exit_position_on_regime_shift(close_price=2006.0, reason=reason)
        self.assertFalse(engine.in_trade)
        self.assertEqual(engine.cooldown, self.cfg.loss_cooldown_candles)


if __name__ == "__main__":
    unittest.main()
