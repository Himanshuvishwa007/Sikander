"""
Sikander Institutional Event-Driven Order-Book & Microstructure Trading Engine.
Orchestrates all 10 layers:
  1. Exchange Connectivity    (BinanceWebSocketClient + BinanceExchange REST)
  2. Market Data Engine       (Event normalization, sequence validation, LocalOrderBook)
  3. Microstructure Engine    (100ms / 500ms / 1s OBI, OFI, Microprice, Spread, Depth, Slope, Trade Flow)
  4. Context Engine           (1m Momentum, 5m Regime, 15m Context, Volatility, VWAP)
  5. Alpha Engine             (Momentum, Mean Reversion, Statistical Microstructure Signals)
  6. ML Engine                (Calibrated LightGBM / HistGB Meta-Labeling)
  7. Signal Arbitration       (Expected Edge, Confidence, Conflict Resolution, Maker vs Taker)
  8. Pre-Trade Risk Engine    (Position Limits, Loss Circuit Breakers, Liquidity & Spread Checks)
  9. Execution & Position     (Hybrid GTX/Market OMS+EMS, Seconds-Long Exits, PMS & Post-Trade)
 10. Monitoring & Research DB (SQLite tick/decision/order store + MetricsMonitor)
"""

import time
import logging
import threading
from typing import Optional, Any, Dict

from src.exchange import BinanceExchange
from src.connectivity.ws_client import BinanceWebSocketClient
from src.market_data.feed import MarketDataEngine
from src.market_data.orderbook import TradeEvent, DepthUpdateEvent, BookSnapshotEvent, CandleEvent
from src.microstructure.features import MicrostructureEngine, MicrostructureFeatures
from src.context.context_engine import ContextEngine
from src.alpha.alpha_engine import AlphaEngine, AlphaSignal
from src.ml.lgbm_engine import LightGBMMetaEngine, MLPredictionResult
from src.arbitration.arbitrator import SignalArbitrator, ArbitratedDecision
from src.pms.portfolio import PortfolioManager
from src.risk.risk_engine import IndependentRiskEngine, RiskTargets
from src.oms.order_manager import OrderManager, OrderStatus
from src.ems.execution_engine import BinanceExecutionEngine
from src.post_trade.post_trade import PostTradeSystem
from src.recorder import DataRecorder
from src.storage.database import TradingDatabase
from src.monitoring.metrics import MetricsMonitor

log = logging.getLogger("Sikander.Engine")


class SikanderEngine:
    """Autonomous event-driven microstructure engine for a single Binance Futures symbol."""

    def __init__(
        self,
        symbol: str,
        config: Any,
        exchange: BinanceExchange,
        ml_engine: Optional[LightGBMMetaEngine] = None,
        db: Optional[TradingDatabase] = None,
    ):
        self.symbol = symbol.upper()
        self.config = config
        self.exchange = exchange

        # 10. Research DB & Monitoring
        db_path = getattr(config, "db_path", "data/sikander.db")
        self.db = db if db is not None else TradingDatabase(db_path=db_path)
        self.metrics = MetricsMonitor(symbol=self.symbol)
        self.recorder = DataRecorder(output_dir="data")

        # 2. Market Data Engine (Sequence-Validated Local Order Book)
        self.market_data = MarketDataEngine(
            symbol=self.symbol,
            config=config,
            exchange=exchange,
            db=self.db,
        )

        # 3 & 4. Microstructure (100ms/500ms/1s) & Context (1m/5m/15m)
        self.microstructure = MicrostructureEngine(
            depth_levels=int(getattr(config, "depth_levels", 10))
        )
        self.context = ContextEngine()

        # 5, 6, 7. Alpha, Calibrated LightGBM ML Engine, and Signal Arbitration
        self.alpha_engine = AlphaEngine(symbol=self.symbol, config=config, db=self.db)
        self.ml_engine = ml_engine or LightGBMMetaEngine(
            model_path=getattr(config, "ml_model_path", "models/lgbm_meta_model.joblib"),
            default_threshold=float(getattr(config, "ml_confidence_threshold", 0.54)),
        )
        self.arbitrator = SignalArbitrator(config=config)
        self.last_alpha_signal: Optional[AlphaSignal] = None
        self.last_decision: Optional[ArbitratedDecision] = None

        # 8 & 9. PMS, Pre-Trade Risk, OMS, Hybrid EMS, Post-Trade
        trading_mode = str(getattr(config, "trading_mode", "paper")).lower()
        init_bal = 0.0 if trading_mode in ("live", "testnet") else float(getattr(config, "sim_wallet_balance", 100.0))
        self.pms = PortfolioManager(config=config, initial_balance=init_bal, db=self.db)
        self.risk_engine = IndependentRiskEngine(config=config, db=self.db)
        self.oms = OrderManager(db=self.db)
        self.ems = BinanceExecutionEngine(exchange=exchange, oms=self.oms)
        self.post_trade = PostTradeSystem(
            symbol=self.symbol,
            pms=self.pms,
            oms=self.oms,
            db=self.db,
            recorder=self.recorder,
        )

        # Position & timing state (seconds-long positions)
        self.in_trade: bool = False
        self.entry_price: Optional[float] = None
        self.entry_ts_ms: Optional[int] = None
        self.current_sl: Optional[float] = None
        self.current_qty: Optional[float] = None
        self.current_side: Optional[str] = None
        self.current_setup: str = "NONE"
        self.current_prob: float = 0.5
        self.sl_algo_id: Optional[str] = None
        self.tp_algo_id: Optional[str] = None
        self.cooldown_until_ms: int = 0
        self.cooldown: int = 0
        self._last_halt_log_ts: float = 0.0
        self._last_heartbeat_ts: float = time.time()
        self._last_prune_ts: float = time.time()
        self._last_trade_eval_ms: int = 0
        self._last_arb_db_ts: float = 0.0
        self._last_reject_reason: str = "NONE"
        self._peak_unr_bps: float = 0.0

        self._trade_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.ws_client: Optional[BinanceWebSocketClient] = None

        filters = self.ems.get_filters(self.symbol)
        self.step: float = filters["step"]
        self.tick: float = filters["tick"]
        self.min_notional: float = filters["min_notional"]

    def preload_data(self) -> None:
        """Synchronizes initial L2 REST depth snapshot and 1m/5m/15m context history."""
        candles_by_iv = self.market_data.preload_context_klines()
        ctx = self.context.preload(candles_by_iv)
        snap = self.market_data.sync_order_book_snapshot()
        if snap is not None and self.market_data.book.synced:
            self.microstructure.on_book_update(self.market_data.book, now_ms=snap.timestamp_ms or int(time.time() * 1000))
        log.info(
            f"[{self.symbol}] Preload complete | Context 5m={ctx.regime_5m.value} "
            f"ATR5m={ctx.atr_5m_bps:.1f}bps | BookSynced={self.market_data.book.synced}"
        )

    def process_event(self, raw_event: Dict[str, Any]) -> Optional[ArbitratedDecision]:
        """
        Unified event-driven processing entrypoint for WebSocket ticks, L2 depth diffs,
        REST snapshots, and multi-resolution candle closes.
        """
        t0 = time.perf_counter()
        evt = self.market_data.process_raw_event(raw_event)
        self.metrics.set_gauge("resync_count", float(self.market_data.resync_count))
        self.metrics.set_gauge("sequence_gaps", float(self.market_data.book.sequence_gaps))

        if evt is None:
            return None

        micro: Optional[MicrostructureFeatures] = None

        if isinstance(evt, (DepthUpdateEvent, BookSnapshotEvent)):
            self.metrics.inc("book_updates")
            micro = self.microstructure.on_book_update(self.market_data.book, now_ms=evt.timestamp_ms)
        elif isinstance(evt, TradeEvent):
            self.metrics.inc("trade_events")
            self.context.on_trade(evt)
            micro = self.microstructure.on_trade(evt, self.market_data.book if self.market_data.book.synced else None)
        elif isinstance(evt, CandleEvent):
            self.metrics.inc("candle_events")
            self.context.on_candle(evt)
            if self.db is not None and evt.is_closed:
                self.db.record_candle(
                    evt.open_time_ms, evt.symbol, evt.open, evt.high, evt.low, evt.close, evt.volume, interval=evt.interval
                )
            micro = self.microstructure.latest_features

        if micro is None or not self.market_data.book.synced:
            return None

        self.metrics.set_gauge("last_spread_bps", micro.spread_bps)

        if self.pms.check_daily_reset():
            self.risk_engine.reset_daily_halt()

        # 1. Seconds-long Active Position Exit Check (Software TP/SL, Trailing Lock, Horizon & Flow Flip)
        if self.in_trade and self.current_side and self.entry_price:
            held_sec = max(0.0, (micro.timestamp_ms - (self.entry_ts_ms or micro.timestamp_ms)) / 1000.0)
            unr_bps = (
                ((micro.mid_price - self.entry_price) / self.entry_price) * 10000.0
                if self.current_side == "BUY"
                else ((self.entry_price - micro.mid_price) / self.entry_price) * 10000.0
            )
            if unr_bps > self._peak_unr_bps:
                self._peak_unr_bps = unr_bps
            exit_reason = self.alpha_engine.check_microstructure_exit(
                side=self.current_side,
                micro=micro,
                held_sec=held_sec,
                entry_price=self.entry_price,
                peak_unr_bps=self._peak_unr_bps,
            )
            if exit_reason:
                self.close_active_position(exit_price=micro.mid_price, reason=exit_reason)
                return None
            return None

        # 1.5 Skip new signal evaluation when circuit breaker has already halted trading (throttle log to 60s)
        if self.risk_engine.halted:
            now_s = time.time()
            if now_s - self._last_halt_log_ts >= 60.0:
                self._last_halt_log_ts = now_s
                log.warning(f"[{self.symbol}] Trading halted ({self.risk_engine.halt_code}): {self.risk_engine.halt_reason}")
            return None

        # 2. Alpha Candidates -> LightGBM Calibration -> Signal Arbitration
        # At ~200 trades/sec on @trade, throttle idle signal re-eval on TradeEvent to 100ms (DepthUpdate always evaluates)
        if isinstance(evt, TradeEvent):
            if micro.timestamp_ms - self._last_trade_eval_ms < 100:
                return None
            self._last_trade_eval_ms = micro.timestamp_ms

        ctx = self.context.latest_context
        candidates = self.alpha_engine.generate_candidates(micro=micro, ctx=ctx)
        if not candidates:
            return None

        self.metrics.inc("candidates_generated", len(candidates))
        micro_dict = micro.to_feature_dict()
        ctx_dict = ctx.to_feature_dict()
        tp_bps = float(getattr(self.config, "tp_bps", 18.0))
        sl_bps = float(getattr(self.config, "sl_bps", 12.0))
        ml_th = float(getattr(self.config, "ml_confidence_threshold", 0.54))

        ml_results: Dict[int, MLPredictionResult] = {}
        for idx, cand in enumerate(candidates):
            ml_results[idx] = self.ml_engine.evaluate_candidate(
                micro_feats=micro_dict,
                context_feats=ctx_dict,
                side=cand.side,
                source=cand.source,
                raw_score=cand.raw_score,
                raw_expected_edge_bps=cand.expected_edge_bps,
                tp_bps=tp_bps,
                sl_bps=sl_bps,
                threshold=ml_th,
            )

        decision = self.arbitrator.arbitrate(candidates=candidates, ml_results=ml_results, micro=micro)
        self.last_decision = decision

        if decision.conflict_detected:
            self.metrics.inc("arb_conflicts")
        now_s = time.time()
        if self.db is not None and (decision.approved or decision.conflict_detected or (now_s - self._last_arb_db_ts) >= 5.0):
            self._last_arb_db_ts = now_s
            self.db.record_arbitration(
                symbol=self.symbol,
                approved=decision.approved,
                side=decision.side,
                source=decision.source,
                execution_mode=decision.execution_mode,
                confidence=decision.confidence,
                net_edge_bps=decision.expected_net_edge_bps,
                conflict_detected=decision.conflict_detected,
                reason=decision.reason,
            )

        self.last_alpha_signal = AlphaSignal(
            signal=decision.side if decision.approved else None,
            quant_setup=decision.source,
            regime=ctx.regime_5m,
            ml_probability=decision.confidence,
            ml_approved=decision.approved,
            confidence=decision.confidence,
            expected_net_edge_bps=decision.expected_net_edge_bps,
            execution_mode=decision.execution_mode,
            reason=decision.reason,
        )

        if self.db is not None and decision.side:
            self.db.record_signal(
                symbol=self.symbol,
                quant_setup=decision.source,
                quant_side=decision.side,
                ml_probability=decision.confidence,
                approved=decision.approved,
                reason=decision.reason,
                close_price=micro.mid_price,
            )

        if decision.approved and decision.side:
            self.metrics.inc("arb_approved")
            self.execute_decision(decision=decision, micro=micro)
        elif decision.reason:
            self._last_reject_reason = decision.reason

        self.metrics.set_gauge("last_eval_latency_ms", (time.perf_counter() - t0) * 1000.0)
        return decision

    def _sync_equity_and_free_margin(self) -> float:
        """
        Syncs PMS drawdown against true account equity (totalMarginBalance, not free margin),
        and returns usable balance for sizing. In paper mode, keeps simulated PMS balance isolated.
        """
        trading_mode = str(getattr(self.config, "trading_mode", "paper")).lower()
        if trading_mode == "paper":
            return self.pms.current_balance

        free_bal = self.exchange.get_balance()
        eq_val = None
        if hasattr(self.exchange, "get_equity"):
            candidate = self.exchange.get_equity()
            if isinstance(candidate, (int, float)) and not isinstance(candidate, bool) and candidate > 0:
                eq_val = float(candidate)
        equity_for_pms = eq_val if eq_val is not None else free_bal
        if isinstance(equity_for_pms, (int, float)) and equity_for_pms > 0:
            self.pms.sync_balance(equity_for_pms)
        return float(free_bal) if isinstance(free_bal, (int, float)) and free_bal > 0 else self.pms.current_balance

    def execute_decision(self, decision: ArbitratedDecision, micro: MicrostructureFeatures) -> None:
        """Executes an arbitrated signal through PMS sizing, Pre-Trade Risk, Hybrid EMS, and OMS."""
        if not decision.approved or not decision.side:
            return

        with self._trade_lock:
            exchange_pos = self.exchange.get_position(self.symbol)
            if exchange_pos is None:
                return
            if exchange_pos != 0:
                self.in_trade = True
                return

            balance = self._sync_equity_and_free_margin()

            bb = self.market_data.book.best_bid
            ba = self.market_data.book.best_ask
            if decision.side == "BUY":
                entry_ref = bb[0] if (bb and decision.execution_mode == "MAKER_GTX") else (ba[0] if ba else micro.mid_price)
                book_depth = micro.ask_depth_usdt_5
            else:
                entry_ref = ba[0] if (ba and decision.execution_mode == "MAKER_GTX") else (bb[0] if bb else micro.mid_price)
                book_depth = micro.bid_depth_usdt_5

            alloc = self.pms.compute_target_allocation(
                balance=balance,
                price=entry_ref,
                step_size=self.step,
                ml_confidence=decision.confidence,
            )
            qty = alloc.quantity
            cool_rem = max(0.0, (self.cooldown_until_ms - micro.timestamp_ms) / 1000.0)
            log.info(
                f"[{self.symbol}] Sizing: Equity=${self.pms.current_balance:.2f} | FreeUSDT=${balance:.2f} | "
                f"Lev={self.config.leverage}x | Notional=${alloc.notional_usdt:.2f} | Qty={qty}"
            )

            risk_check = self.risk_engine.pre_trade_check(
                symbol=self.symbol,
                side=decision.side,
                quantity=qty,
                price=entry_ref,
                balance=balance,
                min_notional=self.min_notional,
                in_trade=self.in_trade,
                cooldown=self.cooldown,
                exchange_position=exchange_pos,
                drawdown_pct=self.pms.current_drawdown_pct,
                daily_pnl_pct=self.pms.daily_pnl_pct,
                spread_bps=micro.spread_bps,
                book_depth_usdt=book_depth,
                expected_net_edge_bps=decision.expected_net_edge_bps,
                cooldown_remaining_sec=cool_rem,
            )
            if not risk_check.approved:
                self.metrics.inc("risk_vetoes")
                log.warning(f"[{self.symbol}] [RISK VETO] {risk_check.code}: {risk_check.reason}")
                return

            entry_filled = False
            try:
                order = self.ems.submit_hybrid_entry(
                    symbol=self.symbol,
                    side=decision.side,
                    qty=qty,
                    limit_price=entry_ref,
                    execution_mode=decision.execution_mode,
                    timeout_ms=int(getattr(self.config, "gtx_timeout_ms", 1500)),
                )
                if order.status not in (OrderStatus.FILLED, OrderStatus.PARTIALLY_FILLED) or order.filled_qty <= 0:
                    log.info(f"[{self.symbol}] [EMS] Unfilled {decision.execution_mode} ({order.status.value}) — skipped")
                    return

                entry_filled = True
                filled_qty = order.filled_qty
                filled_price = self.exchange.get_position_entry(self.symbol) or order.avg_fill_price or entry_ref

                if decision.execution_mode == "MAKER_GTX":
                    self.metrics.inc("maker_fills")
                else:
                    self.metrics.inc("taker_fills")

                targets: RiskTargets = self.risk_engine.calculate_targets(
                    side=decision.side,
                    entry_price=filled_price,
                    tick_size=self.tick,
                )

                # Persist active position state BEFORE placing brackets so software TP/SL/Horizon exits
                # remain armed even if an exchange conditional bracket order fails or lags.
                self.in_trade = True
                self.entry_price = filled_price
                self.entry_ts_ms = micro.timestamp_ms
                self.current_sl = targets.stop_loss
                self.current_qty = filled_qty
                self.current_side = decision.side
                self.current_setup = decision.source
                self.current_prob = decision.confidence
                self._peak_unr_bps = 0.0

                close_side = "SELL" if decision.side == "BUY" else "BUY"
                sl_order = None
                tp_order = None
                try:
                    sl_order = self.ems.submit_conditional_bracket(
                        symbol=self.symbol,
                        side=close_side,
                        order_type="STOP_MARKET",
                        trigger_price=targets.stop_loss,
                        qty=filled_qty,
                        parent_order_id=order.client_order_id,
                    )
                    self.sl_algo_id = sl_order.exchange_order_id
                except Exception as be:
                    log.warning(f"[{self.symbol}] SL bracket skipped ({be}) — software SL/Horizon exit active")

                try:
                    tp_order = self.ems.submit_conditional_bracket(
                        symbol=self.symbol,
                        side=close_side,
                        order_type="TAKE_PROFIT_MARKET",
                        trigger_price=targets.take_profit,
                        qty=filled_qty,
                        parent_order_id=order.client_order_id,
                    )
                    self.tp_algo_id = tp_order.exchange_order_id
                except Exception as be:
                    log.warning(f"[{self.symbol}] TP bracket skipped ({be}) — software TP/Trailing exit active")

                self.oms.register_bracket(
                    order.client_order_id,
                    sl_order.client_order_id if sl_order else None,
                    tp_order.client_order_id if tp_order else None,
                )

                log.info(
                    f"[{self.symbol}] OPEN {decision.side} ({decision.execution_mode}) @ {filled_price:.2f} | "
                    f"Qty={filled_qty} | TP={targets.take_profit:.2f} SL={targets.stop_loss:.2f} | {decision.reason}"
                )
            except Exception as e:
                log.error(f"[{self.symbol}] Execution error: {e}")
                # Enforce 10s backoff after order rejection (e.g. -2019) to avoid API spam
                self.cooldown_until_ms = micro.timestamp_ms + 10_000
                if entry_filled and not self.in_trade:
                    self.cancel_all_algo_orders()

    def _clear_trade_state(self) -> None:
        self.in_trade = False
        self.entry_price = None
        self.entry_ts_ms = None
        self.current_sl = None
        self.current_qty = None
        self.current_side = None
        self.current_setup = "NONE"
        self._peak_unr_bps = 0.0

    def close_active_position(self, exit_price: float, reason: str) -> None:
        with self._trade_lock:
            if not self.in_trade or not self.current_side or not self.current_qty or not self.entry_price:
                return
            close_side = "SELL" if self.current_side == "BUY" else "BUY"
            qty = self.current_qty
            try:
                self.ems.submit_reduce_only_exit(self.symbol, close_side, qty, exit_price)
                self.cancel_all_algo_orders()
                summary = self.post_trade.reconcile_closed_position(
                    side=self.current_side,
                    entry_price=self.entry_price,
                    exit_price=exit_price,
                    quantity=qty,
                    exit_reason=reason,
                    leverage=int(getattr(self.config, "leverage", 3)),
                    duration_candles=1,
                )
                self.ml_engine.record_outcome(self.current_prob, summary.net_pnl > 0)
                self.metrics.inc("trades_closed")
                self.metrics.inc("realized_net_pnl_usdt", summary.net_pnl)

                cool_sec = (
                    float(getattr(self.config, "loss_cooldown_sec", 3.0))
                    if summary.net_pnl < 0
                    else float(getattr(self.config, "cooldown_sec", 1.0))
                )
                now_ms = self.market_data.book.last_event_ts_ms or int(time.time() * 1000)
                self.cooldown_until_ms = now_ms + int(cool_sec * 1000)
                self._clear_trade_state()
            except Exception as e:
                log.error(f"[{self.symbol}] Close failed: {e}")
                # If position was already closed on exchange (e.g. -2022 ReduceOnly), clear local lock cleanly
                if self.exchange.get_position(self.symbol) == 0.0:
                    self.cancel_all_algo_orders()
                    self._clear_trade_state()

    def cancel_all_algo_orders(self) -> None:
        orders_to_cancel = [self.sl_algo_id, self.tp_algo_id]
        self.sl_algo_id = None
        self.tp_algo_id = None
        self.ems.cancel_all_symbol_orders(self.symbol, orders_to_cancel)

    def position_monitor(self) -> None:
        log.info(f"[{self.symbol}] Position monitor started")
        while not self.stop_event.is_set():
            try:
                amt = self.exchange.get_position(self.symbol)
                if amt is not None:
                    with self._trade_lock:
                        if self.in_trade and amt == 0.0:
                            exit_p = self.exchange.get_price(self.symbol) or self.entry_price or 0.0
                            closed_side = self.current_side or "BUY"
                            closed_entry = self.entry_price or exit_p
                            closed_qty = self.current_qty or 0.0
                            self.cancel_all_algo_orders()
                            if closed_qty > 0 and closed_entry > 0:
                                summary = self.post_trade.reconcile_closed_position(
                                    side=closed_side,
                                    entry_price=closed_entry,
                                    exit_price=exit_p,
                                    quantity=closed_qty,
                                    exit_reason="BRACKET_TP_SL_OR_MANUAL",
                                    leverage=int(getattr(self.config, "leverage", 3)),
                                    duration_candles=1,
                                )
                                self.ml_engine.record_outcome(self.current_prob, summary.net_pnl > 0)
                                self.metrics.inc("trades_closed")
                                self.metrics.inc("realized_net_pnl_usdt", summary.net_pnl)
                            self._clear_trade_state()
                        elif not self.in_trade and amt != 0.0:
                            rec_side = "BUY" if amt > 0 else "SELL"
                            rec_entry = self.exchange.get_position_entry(self.symbol) or self.exchange.get_price(self.symbol)
                            if (rec_entry is None or rec_entry <= 0) and self.microstructure.latest_features is not None:
                                rec_entry = self.microstructure.latest_features.mid_price
                            self.in_trade = True
                            self.current_side = rec_side
                            self.current_qty = abs(float(amt))
                            self.entry_price = float(rec_entry) if rec_entry and rec_entry > 0 else None
                            self.entry_ts_ms = self.market_data.book.last_event_ts_ms or int(time.time() * 1000)
                            self._peak_unr_bps = 0.0
                            self.post_trade.record_startup_sync(amt)
                            log.info(
                                f"[{self.symbol}] [SYNC] Recovered active position: {rec_side} {abs(amt)} @ {self.entry_price}"
                            )
            except Exception as e:
                log.warning(f"[{self.symbol}] Monitor check error: {e}")

            now_s = time.time()
            # Active WebSocket stall watchdog (forces clean reconnect if no frames arrive within watchdog_timeout_sec)
            watchdog_sec = max(30.0, float(getattr(self.config, "watchdog_timeout_sec", 30)))
            if self.ws_client is not None and (now_s - self.ws_client.last_message_ts) > watchdog_sec:
                idle_s = now_s - self.ws_client.last_message_ts
                log.warning(f"[{self.symbol}] WS stream silent for {idle_s:.1f}s (> {watchdog_sec:.0f}s) — forcing reconnect")
                self.ws_client.last_message_ts = now_s
                try:
                    if self.ws_client._ws is not None:
                        self.ws_client._ws.close()
                except Exception:
                    pass

            # Periodic 60s telemetry heartbeat so operator can confirm live tick flow & candidate counts
            if now_s - self._last_heartbeat_ts >= 60.0:
                self._last_heartbeat_ts = now_s
                snap = self.metrics.snapshot()
                ws_age = (now_s - self.ws_client.last_message_ts) if self.ws_client is not None else 0.0
                log.info(
                    f"[{self.symbol}] [HEARTBEAT] BookUpdates={snap['book_updates']} | Trades={snap['trade_events']} | "
                    f"Candidates={snap['candidates_generated']} | ArbOK={snap['arb_approved']} | Vetoes={snap['risk_vetoes']} | "
                    f"Closed={snap['trades_closed']} | Spread={snap['last_spread_bps']:.3f}bps | "
                    f"BookSynced={self.market_data.book.synced} | WsIdle={ws_age:.1f}s | LastReject={self._last_reject_reason}"
                )

            # Hourly rolling SQLite tick retention cleanup to keep EC2 disk usage bounded
            retention_hr = float(getattr(self.config, "db_retention_hours", 24.0))
            if self.db is not None and retention_hr > 0 and (now_s - self._last_prune_ts) >= 3600.0:
                self._last_prune_ts = now_s
                try:
                    self.db.prune_old_ticks(max_age_hours=retention_hr, vacuum=False)
                except Exception as pe:
                    log.warning(f"[{self.symbol}] DB retention prune warning: {pe}")

            self.stop_event.wait(float(getattr(self.config, "position_poll_interval", 1.0)))

    def run_rest_polling(self, fallback_duration_sec: int = 999999999) -> None:
        """Fallback REST depth+ticker polling loop when WebSockets are unavailable."""
        deadline = time.time() + fallback_duration_sec
        while not self.stop_event.is_set() and time.time() < deadline:
            try:
                snap = self.exchange.fetch_order_book(self.symbol, limit=20)
                if isinstance(snap, dict):
                    snap.setdefault("E", int(time.time() * 1000))
                    self.process_event(snap)
            except Exception as e:
                log.warning(f"[{self.symbol}] REST depth poll error: {e}")
            self.stop_event.wait(0.5)

    def start(self) -> None:
        self.run()

    def run(self) -> None:
        log.info(f"[{self.symbol}] Initializing leverage={self.config.leverage}x (Event-Driven Microstructure)...")
        trading_mode = str(getattr(self.config, "trading_mode", "paper")).lower()
        if str(getattr(self.config, "app_env", "")).lower() == "prod" and trading_mode == "paper":
            log.warning(
                f"[{self.symbol}] Running --env prod with TRADING_MODE=paper! "
                "Pass '--mode live' or set TRADING_MODE=live in environments/.env.prod(.local) for live Binance orders."
            )
        if trading_mode in ("live", "testnet"):
            self.exchange.set_leverage(symbol=self.symbol, leverage=self.config.leverage)
            self._sync_equity_and_free_margin()
        self.preload_data()

        monitor_thread = threading.Thread(target=self.position_monitor, name=f"monitor-{self.symbol}", daemon=True)
        monitor_thread.start()

        if str(getattr(self.config, "data_feed", "ws")).lower() == "rest":
            self.run_rest_polling()
            return

        self.ws_client = BinanceWebSocketClient(
            symbol=self.symbol,
            ws_base_url=str(getattr(self.config, "ws_base_url", "wss://fstream.binance.com")),
            depth_speed=str(getattr(self.config, "depth_stream_speed", "100ms")),
            intervals=tuple(getattr(self.config, "context_intervals", ("1m", "5m", "15m"))),
            proxy=str(getattr(self.config, "proxy", "")),
            on_event=self.process_event,
            on_reconnect=self.market_data.sync_order_book_snapshot,
        )
        self.ws_client.run_forever()

    def stop(self) -> None:
        self.stop_event.set()
        if self.ws_client is not None:
            self.ws_client.stop()
