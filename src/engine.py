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

import os
import uuid
import queue
import time
import logging
import threading
from collections import deque
from dataclasses import dataclass
from typing import Optional, Any, Dict, Tuple, List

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
from src.monitoring.research_logger import ResearchCsvLogger

log = logging.getLogger("Sikander.Engine")


@dataclass(frozen=True)
class PriceSnapshot:
    """Immutable point-in-time book snapshot passed from the WS thread to the order worker."""
    timestamp_ms: int
    mid_price: float
    entry_ref: float
    spread_bps: float
    book_depth_usdt: float
    entry_features: Optional[Dict[str, float]] = None


class SikanderEngine:
    """Autonomous event-driven microstructure engine for a single Binance Futures symbol."""

    def __init__(
        self,
        symbol: str,
        config: Any,
        exchange: BinanceExchange,
        ml_engine: Optional[LightGBMMetaEngine] = None,
        db: Optional[TradingDatabase] = None,
        gate_overridden: bool = False,
        gate_override_reason: str = "",
    ):
        self.symbol = symbol.upper()
        self.config = config
        self.exchange = exchange

        # 10. Research DB & Monitoring
        db_path = getattr(config, "db_path", "data/sikander.db")
        self.db = db if db is not None else TradingDatabase(db_path=db_path)
        self.metrics = MetricsMonitor(symbol=self.symbol)
        self.recorder = DataRecorder(output_dir="data")
        self.research_logger = ResearchCsvLogger(
            execution_log_path=str(getattr(config, "execution_log_path", "data/execution_log.csv") or ""),
            trade_features_path=str(getattr(config, "trade_features_path", "data/trade_features.csv") or ""),
        )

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
        init_bal = 0.0 if trading_mode in ("live", "testnet") else float(getattr(config, "sim_wallet_balance", 5.0))
        if trading_mode == "paper" and isinstance(exchange, BinanceExchange):
            exchange.enable_paper_mode(sim_balance=init_bal)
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
        self._last_cooldown_log_ts: float = 0.0
        self._last_heartbeat_ts: float = time.time()
        self._last_prune_ts: float = time.time()
        self._last_trade_eval_ms: int = 0
        self._last_arb_db_ts: float = 0.0
        self._last_reject_reason: str = "NONE"
        self._peak_unr_bps: float = 0.0
        self._opened_wall_ts: float = 0.0
        self._position_sync_needed: bool = False
        self._order_in_flight: bool = False
        self._exec_worker_active: bool = False

        # Research & hardening state
        self._active_trade_id: str = ""
        self._entry_order_id: str = ""
        self._entry_exec_mode: str = "MAKER_GTX"
        self._entry_decision_reason: str = ""
        self._entry_features: Optional[Dict[str, float]] = None
        self._kill_logged: bool = False
        self._gate_overridden: bool = gate_overridden
        self._gate_override_reason: str = gate_override_reason
        self._last_override_warn_ts: float = time.time()
        self._last_book_wall_ts: Optional[float] = None
        self._last_stale_log_ts: float = 0.0
        self._clock_skew_ms: Optional[int] = None
        self._last_clock_check_ts: float = 0.0
        self._proc_latencies_ms: deque = deque(maxlen=50000)
        self._latency_lock = threading.Lock()
        self._last_cpu_steal_sample: Optional[Tuple[int, int]] = None

        self._trade_lock = threading.RLock()
        self._flight_lock = threading.Lock()
        self._exec_queue: "queue.Queue[Optional[Tuple[Any, ...]]]" = queue.Queue()
        self._exec_worker_thread: Optional[threading.Thread] = None
        self._monitor_thread: Optional[threading.Thread] = None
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
            self._last_book_wall_ts = time.time()
            self.microstructure.on_book_update(self.market_data.book, now_ms=snap.timestamp_ms or int(time.time() * 1000))
        log.info(
            f"[{self.symbol}] Preload complete | Context 5m={ctx.regime_5m.value} "
            f"ATR5m={ctx.atr_5m_bps:.1f}bps | BookSynced={self.market_data.book.synced}"
        )

    def _kill_file_path(self) -> str:
        override = getattr(self.config, "kill_file_path", None)
        if override:
            return str(override)
        return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "KILL")

    def _is_kill_active(self) -> bool:
        return os.path.exists(self._kill_file_path())

    def _handle_kill_switch(self) -> None:
        if not self._is_kill_active():
            self._kill_logged = False
            return
        if self._kill_logged and not self.in_trade:
            return
        with self._trade_lock:
            if self._kill_logged and not self.in_trade:
                return
            if not self._kill_logged:
                log.warning(
                    f"[{self.symbol}] [KILL SWITCH] KILL file detected at {self._kill_file_path()} — "
                    "blocking entries and closing any open position"
                )
            amt = self.exchange.get_position(self.symbol)
            has_live_pos = amt is not None and amt != 0.0
            has_local_pos = amt is None and self.in_trade and bool(self.current_side) and bool(self.current_qty)
            if has_live_pos or has_local_pos:
                close_side = (
                    ("SELL" if amt > 0 else "BUY")
                    if has_live_pos
                    else ("SELL" if self.current_side == "BUY" else "BUY")
                )
                close_qty = abs(float(amt)) if has_live_pos else float(self.current_qty or 0.0)
                ref_price = self.exchange.get_price(self.symbol) or self.entry_price or 0.0
                if close_qty > 0.0:
                    try:
                        exit_order = self.ems.submit_reduce_only_exit(self.symbol, close_side, close_qty, ref_price)
                        self._log_order_execution(
                            order=exit_order,
                            trade_id=self._active_trade_id or f"kill_{self.symbol}",
                            order_role="EXIT",
                            signal_ts_ms=int(time.time() * 1000),
                            signal_mid=ref_price,
                            maker_taker="TAKER_MARKET",
                            requested_price=ref_price,
                        )
                        flat_confirmed = False
                        for _ in range(5):
                            check_amt = self.exchange.get_position(self.symbol)
                            if check_amt == 0.0:
                                flat_confirmed = True
                                break
                            time.sleep(0.1)
                        self.cancel_all_algo_orders()
                        if flat_confirmed:
                            held_sec = self._current_held_sec()
                            exit_ts_ms = int(getattr(exit_order, "fill_ts_ms", None) or time.time() * 1000)
                            if self.in_trade and self.current_side and self.entry_price and self.current_qty:
                                summary = self.post_trade.reconcile_closed_position(
                                    side=self.current_side,
                                    entry_price=self.entry_price,
                                    exit_price=ref_price or self.entry_price,
                                    quantity=self.current_qty,
                                    exit_reason="KILL_SWITCH",
                                    leverage=int(getattr(self.config, "leverage", 3)),
                                    duration_candles=1,
                                    held_sec=held_sec,
                                )
                                self._log_closed_trade_research(
                                    side=self.current_side,
                                    entry_price=self.entry_price,
                                    exit_price=ref_price or self.entry_price,
                                    exit_ts_ms=exit_ts_ms,
                                    exit_reason="KILL_SWITCH",
                                    held_sec=held_sec,
                                    net_pnl_usdt=summary.net_pnl,
                                )
                                self.metrics.inc("trades_closed")
                                self.metrics.inc("realized_net_pnl_usdt", summary.net_pnl)
                            else:
                                move_bps = self._calc_move_bps(self.current_side or ("BUY" if close_side == "SELL" else "SELL"), self.entry_price, ref_price)
                                log.info(
                                    f"[{self.symbol}] [Close] Reason=KILL_SWITCH | Held={held_sec:.1f}s | Move={move_bps:+.2f}bps"
                                )
                            self._clear_trade_state()
                    except Exception as ke:
                        log.error(f"[{self.symbol}] [KILL SWITCH] Failed closing open position: {ke}")
            elif self.in_trade and amt == 0.0:
                self.cancel_all_algo_orders()
                self._clear_trade_state()
            self._kill_logged = True

    def _refresh_clock_skew_if_due(self, now_s: Optional[float] = None) -> None:
        now = now_s if now_s is not None else time.time()
        if (now - self._last_clock_check_ts) < 60.0:
            return
        self._last_clock_check_ts = now
        if hasattr(self.exchange, "get_server_time"):
            srv_ms = self.exchange.get_server_time()
            if isinstance(srv_ms, int) and not isinstance(srv_ms, bool) and srv_ms > 0:
                self._clock_skew_ms = int(now * 1000) - srv_ms

    def _stale_data_reason(self, snap_ts_ms: Optional[int] = None) -> Optional[str]:
        now_s = time.time()
        if self.market_data.book.last_event_ts_ms > 0 and snap_ts_ms is not None:
            event_book_age_ms = snap_ts_ms - self.market_data.book.last_event_ts_ms
            if event_book_age_ms > 500:
                return f"BOOK_STALE ({event_book_age_ms}ms > 500ms)"
        if self._last_book_wall_ts is not None:
            wall_book_age_ms = (now_s - self._last_book_wall_ts) * 1000.0
            if wall_book_age_ms > 500.0:
                return f"BOOK_STALE ({wall_book_age_ms:.0f}ms > 500ms)"

        if self.ws_client is not None:
            ws_idle_s = now_s - self.ws_client.last_message_ts
            if ws_idle_s > 1.0:
                return f"WS_IDLE ({ws_idle_s:.2f}s > 1.0s)"

        self._refresh_clock_skew_if_due(now_s)
        if self._clock_skew_ms is not None and abs(self._clock_skew_ms) > 1000:
            return f"CLOCK_SKEW ({self._clock_skew_ms}ms > 1000ms)"
        return None

    def _log_stale_skip_throttled(self, reason: str) -> None:
        now_s = time.time()
        if (now_s - self._last_stale_log_ts) >= 10.0:
            self._last_stale_log_ts = now_s
            log.warning(f"[{self.symbol}] [STALE DATA GUARD] Skipping entry: {reason}")

    def _record_proc_latency_ms(self, ms: float) -> None:
        with self._latency_lock:
            self._proc_latencies_ms.append(float(ms))
        self.metrics.set_gauge("last_eval_latency_ms", float(ms))

    def _drain_proc_percentiles(self) -> Tuple[float, float]:
        with self._latency_lock:
            samples = sorted(self._proc_latencies_ms)
            self._proc_latencies_ms.clear()
        if not samples:
            return 0.0, 0.0
        n = len(samples)
        p50 = samples[int(0.50 * (n - 1))]
        p99 = samples[int(0.99 * (n - 1))]
        return p50, p99

    def _read_cpu_steal_pct(self) -> Optional[float]:
        try:
            with open("/proc/stat", "r", encoding="utf-8") as f:
                line = f.readline().strip()
            parts = line.split()
            if len(parts) < 9 or parts[0] != "cpu":
                return None
            vals = [int(x) for x in parts[1:]]
            total = sum(vals)
            steal = vals[7]
            prev = self._last_cpu_steal_sample
            self._last_cpu_steal_sample = (steal, total)
            if prev is None:
                return 0.0
            d_steal = max(0, steal - prev[0])
            d_total = max(0, total - prev[1])
            return (d_steal / d_total) * 100.0 if d_total > 0 else 0.0
        except Exception:
            return None

    def startup_sanity_check(self) -> None:
        """Live startup check: logs position/margin modes, blocks Hedge mode, cancels stray orders, adopts position."""
        if str(getattr(self.config, "trading_mode", "paper")).lower() != "live":
            return
        pm = self.exchange.get_position_mode() if hasattr(self.exchange, "get_position_mode") else None
        dual = bool(pm.get("dualSidePosition")) if isinstance(pm, dict) else False
        pos_mode = "HEDGE" if dual else ("ONE_WAY" if isinstance(pm, dict) else "UNKNOWN")
        margin_mode = self.exchange.get_margin_mode(self.symbol) if hasattr(self.exchange, "get_margin_mode") else "UNKNOWN"
        log.info(f"[{self.symbol}] [STARTUP SANITY] PositionMode={pos_mode} | MarginMode={margin_mode}")
        if dual:
            msg = f"[{self.symbol}] [STARTUP SANITY] Hedge Mode (dualSidePosition=true) detected — refusing live start"
            log.error(msg)
            raise RuntimeError(msg)

        self.cancel_all_algo_orders()
        amt = self.exchange.get_position(self.symbol)
        if amt is not None and amt != 0.0:
            log.info(f"[{self.symbol}] [STARTUP SANITY] Adopting open exchange position: {amt}")
            self._adopt_position(amt=amt)

    def process_event(self, raw_event: Dict[str, Any]) -> Optional[ArbitratedDecision]:
        """
        Unified event-driven processing entrypoint for WebSocket ticks, L2 depth diffs,
        REST snapshots, and multi-resolution candle closes.
        """
        t0 = time.perf_counter()
        try:
            evt = self.market_data.process_raw_event(raw_event)
            self.metrics.set_gauge("resync_count", float(self.market_data.resync_count))
            self.metrics.set_gauge("sequence_gaps", float(self.market_data.book.sequence_gaps))

            if evt is None:
                return None

            micro: Optional[MicrostructureFeatures] = None

            if isinstance(evt, (DepthUpdateEvent, BookSnapshotEvent)):
                self.metrics.inc("book_updates")
                self._last_book_wall_ts = time.time()
                if getattr(self.exchange, "_paper_mode", False) is True:
                    bb = self.market_data.book.best_bid
                    ba = self.market_data.book.best_ask
                    self.exchange.on_paper_book_update(
                        self.symbol, bb[0] if bb else 0.0, ba[0] if ba else 0.0, evt.timestamp_ms
                    )
                micro = self.microstructure.on_book_update(self.market_data.book, now_ms=evt.timestamp_ms)
            elif isinstance(evt, TradeEvent):
                self.metrics.inc("trade_events")
                if getattr(self.exchange, "_paper_mode", False) is True:
                    self.exchange.on_paper_market_trade(self.symbol, evt.price, evt.timestamp_ms)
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

            if self._is_kill_active():
                self._handle_kill_switch()
                return None
            self._kill_logged = False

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
                    self._dispatch_close(exit_price=micro.mid_price, reason=exit_reason)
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
                self._dispatch_entry(decision=decision, micro=micro)
            elif decision.reason:
                self._last_reject_reason = decision.reason

            return decision
        finally:
            self._record_proc_latency_ms((time.perf_counter() - t0) * 1000.0)

    def _make_price_snapshot(self, side: str, execution_mode: str, micro: MicrostructureFeatures) -> PriceSnapshot:
        bb = self.market_data.book.best_bid
        ba = self.market_data.book.best_ask
        if side == "BUY":
            entry_ref = bb[0] if (bb and execution_mode == "MAKER_GTX") else (ba[0] if ba else micro.mid_price)
            book_depth = micro.ask_depth_usdt_5
        else:
            entry_ref = ba[0] if (ba and execution_mode == "MAKER_GTX") else (bb[0] if bb else micro.mid_price)
            book_depth = micro.bid_depth_usdt_5
        feats: Dict[str, float] = {}
        feats.update(micro.to_feature_dict())
        feats.update(self.context.latest_context.to_feature_dict())
        return PriceSnapshot(
            timestamp_ms=micro.timestamp_ms,
            mid_price=micro.mid_price,
            entry_ref=float(entry_ref),
            spread_bps=float(micro.spread_bps),
            book_depth_usdt=float(book_depth),
            entry_features=feats,
        )

    def start_exec_worker(self) -> None:
        """Starts the single order-execution worker thread so the WS thread never blocks on REST or sleeps."""
        with self._flight_lock:
            if self._exec_worker_thread is not None and self._exec_worker_thread.is_alive():
                return
            self._exec_worker_active = True
            self._exec_worker_thread = threading.Thread(
                target=self._exec_worker_loop, name=f"exec-worker-{self.symbol}", daemon=True
            )
            self._exec_worker_thread.start()

    def _exec_worker_loop(self) -> None:
        while not self.stop_event.is_set() or not self._exec_queue.empty():
            try:
                task = self._exec_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            if task is None:
                self._exec_queue.task_done()
                break
            try:
                kind = task[0]
                if kind == "ENTRY":
                    _, decision, snap = task
                    self._execute_entry_snapshot(decision, snap)
                elif kind == "CLOSE":
                    _, exit_price, reason = task
                    self.close_active_position(exit_price=exit_price, reason=reason)
            except Exception as e:
                log.error(f"[{self.symbol}] Execution worker error: {e}")
            finally:
                with self._flight_lock:
                    self._order_in_flight = False
                self._exec_queue.task_done()

    def _dispatch_close(self, exit_price: float, reason: str) -> None:
        if not self._exec_worker_active:
            self.close_active_position(exit_price=exit_price, reason=reason)
            return
        with self._flight_lock:
            if self._order_in_flight:
                return
            self._order_in_flight = True
            self._exec_queue.put(("CLOSE", float(exit_price), reason))

    def _dispatch_entry(self, decision: ArbitratedDecision, micro: MicrostructureFeatures) -> None:
        if self._is_kill_active():
            return
        stale_reason = self._stale_data_reason(micro.timestamp_ms)
        if stale_reason is not None:
            self.metrics.inc("risk_vetoes")
            self._log_stale_skip_throttled(stale_reason)
            return
        snap = self._make_price_snapshot(decision.side or "BUY", decision.execution_mode, micro)
        if not self._exec_worker_active:
            self._execute_entry_snapshot(decision, snap)
            return
        if self.in_trade or self._position_sync_needed:
            return
        if (self.cooldown_until_ms - snap.timestamp_ms) > 0 or self.cooldown > 0:
            return
        with self._flight_lock:
            if self._order_in_flight:
                return
            self._order_in_flight = True
            self._exec_queue.put(("ENTRY", decision, snap))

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
        snap = self._make_price_snapshot(decision.side, decision.execution_mode, micro)
        self._execute_entry_snapshot(decision, snap)

    def _arm_brackets(
        self,
        close_side: str,
        qty: float,
        targets: RiskTargets,
        parent_order_id: Optional[str] = None,
    ) -> Tuple[Optional[Any], Optional[Any]]:
        sl_order = None
        tp_order = None
        try:
            sl_order = self.ems.submit_conditional_bracket(
                symbol=self.symbol,
                side=close_side,
                order_type="STOP_MARKET",
                trigger_price=targets.stop_loss,
                qty=qty,
                parent_order_id=parent_order_id,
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
                qty=qty,
                parent_order_id=parent_order_id,
            )
            self.tp_algo_id = tp_order.exchange_order_id
        except Exception as be:
            log.warning(f"[{self.symbol}] TP bracket skipped ({be}) — software TP/Trailing exit active")

        return sl_order, tp_order

    def _adopt_position(
        self,
        amt: float,
        ref_price: Optional[float] = None,
        now_ms: Optional[int] = None,
        close_immediately: bool = True,
    ) -> bool:
        """
        Adopts an existing exchange position cleanly by setting side, qty, entry_price,
        entry_ts_ms, _peak_unr_bps, and in_trade together, cancelling leftover orders,
        arming exchange SL/TP brackets, and closing at once if price already crossed SL or TP.
        """
        with self._trade_lock:
            qty = abs(float(amt))
            if qty <= 0.0:
                return False
            side = "BUY" if amt > 0 else "SELL"

            rec_entry = self.exchange.get_position_entry(self.symbol)
            if not (isinstance(rec_entry, (int, float)) and not isinstance(rec_entry, bool) and rec_entry > 0):
                rec_entry = ref_price if (ref_price is not None and ref_price > 0) else self.exchange.get_price(self.symbol)
            if (rec_entry is None or rec_entry <= 0) and self.microstructure.latest_features is not None:
                rec_entry = self.microstructure.latest_features.mid_price

            if rec_entry is None or rec_entry <= 0:
                self._position_sync_needed = True
                log.warning(f"[{self.symbol}] [SYNC] Non-zero position ({amt}) missing entry price — awaiting sync")
                return False

            entry_p = float(rec_entry)
            ts_ms = int(now_ms) if now_ms is not None else (self.market_data.book.last_event_ts_ms or int(time.time() * 1000))
            targets: RiskTargets = self.risk_engine.calculate_targets(
                side=side,
                entry_price=entry_p,
                tick_size=self.tick,
            )

            self.cancel_all_algo_orders()

            self.current_side = side
            self.current_qty = qty
            self.entry_price = entry_p
            self.entry_ts_ms = ts_ms
            self.current_sl = targets.stop_loss
            self._peak_unr_bps = 0.0
            self._opened_wall_ts = time.time()
            self._position_sync_needed = False
            self._active_trade_id = f"adopt_{uuid.uuid4().hex[:12]}"
            self._entry_order_id = ""
            self._entry_exec_mode = "MAKER_GTX"
            self._entry_decision_reason = "ADOPTED_POSITION"
            adopt_feats: Dict[str, float] = {}
            if self.microstructure.latest_features is not None:
                adopt_feats.update(self.microstructure.latest_features.to_feature_dict())
            adopt_feats.update(self.context.latest_context.to_feature_dict())
            self._entry_features = adopt_feats or None
            self.in_trade = True

            close_side = "SELL" if side == "BUY" else "BUY"
            self._arm_brackets(close_side=close_side, qty=qty, targets=targets, parent_order_id=None)

            self.post_trade.record_startup_sync(amt)
            log.info(
                f"[{self.symbol}] [SYNC] Adopted active position & armed brackets: "
                f"{side} {qty} @ {entry_p:.2f} | TP={targets.take_profit:.2f} SL={targets.stop_loss:.2f}"
            )

            if close_immediately:
                cur_price = ref_price if (ref_price is not None and ref_price > 0) else None
                if cur_price is None and self.microstructure.latest_features is not None:
                    cur_price = self.microstructure.latest_features.mid_price
                if cur_price is None or cur_price <= 0:
                    cur_price = self.exchange.get_price(self.symbol)
                if cur_price is not None and cur_price > 0:
                    if side == "BUY":
                        if cur_price <= targets.stop_loss:
                            self.close_active_position(exit_price=float(cur_price), reason="ADOPT_SL_HIT")
                        elif cur_price >= targets.take_profit:
                            self.close_active_position(exit_price=float(cur_price), reason="ADOPT_TP_HIT")
                    else:
                        if cur_price >= targets.stop_loss:
                            self.close_active_position(exit_price=float(cur_price), reason="ADOPT_SL_HIT")
                        elif cur_price <= targets.take_profit:
                            self.close_active_position(exit_price=float(cur_price), reason="ADOPT_TP_HIT")
            return True

    def _log_order_execution(
        self,
        order: Any,
        trade_id: str,
        order_role: str,
        signal_ts_ms: int,
        signal_mid: float,
        maker_taker: str,
        requested_price: float,
    ) -> None:
        try:
            send_ms = int(getattr(order, "send_ts_ms", None) or signal_ts_ms)
            ack_ms = int(getattr(order, "ack_ts_ms", None) or send_ms)
            fill_ms = getattr(order, "fill_ts_ms", None)
            if fill_ms is None and order.status in (OrderStatus.FILLED, OrderStatus.PARTIALLY_FILLED):
                fill_ms = ack_ms
            self.research_logger.log_execution(
                trade_id=trade_id,
                client_order_id=str(getattr(order, "client_order_id", "")),
                exchange_order_id=str(getattr(order, "exchange_order_id", "") or ""),
                symbol=self.symbol,
                order_role=order_role,
                status=order.status.value if hasattr(order, "status") else str(order),
                signal_time_ms=signal_ts_ms,
                send_time_ms=send_ms,
                ack_time_ms=ack_ms,
                fill_time_ms=fill_ms,
                side=str(getattr(order, "side", "")),
                maker_taker=maker_taker,
                requested_price=requested_price,
                fill_price=float(getattr(order, "avg_fill_price", 0.0) or 0.0),
                signal_mid=signal_mid,
                filled_qty=float(getattr(order, "filled_qty", 0.0) or 0.0),
            )
        except Exception as e:
            log.warning(f"[{self.symbol}] Research execution CSV log failed: {e}")

    def _log_closed_trade_research(
        self,
        side: str,
        entry_price: float,
        exit_price: float,
        exit_ts_ms: int,
        exit_reason: str,
        held_sec: float,
        net_pnl_usdt: float,
    ) -> None:
        try:
            gross_bps = self._calc_move_bps(side, entry_price, exit_price)
            fee_bps = float(
                getattr(
                    self.config,
                    "maker_fee_bps" if self._entry_exec_mode == "MAKER_GTX" else "taker_fee_bps",
                    7.0,
                )
            )
            net_bps = gross_bps - fee_bps
            self.research_logger.log_closed_trade(
                trade_id=self._active_trade_id or f"tr_{uuid.uuid4().hex[:12]}",
                symbol=self.symbol,
                entry_order_id=self._entry_order_id,
                entry_time_ms=int(self.entry_ts_ms or exit_ts_ms),
                exit_time_ms=int(exit_ts_ms),
                side=side,
                setup_source=self.current_setup or "NONE",
                decision_reason=self._entry_decision_reason,
                exit_reason=exit_reason,
                held_sec=held_sec,
                gross_bps=gross_bps,
                fee_bps=fee_bps,
                net_bps=net_bps,
                entry_features=self._entry_features,
            )
        except Exception as e:
            log.warning(f"[{self.symbol}] Research trade_features CSV log failed: {e}")

    def _execute_entry_snapshot(self, decision: ArbitratedDecision, snap: PriceSnapshot) -> None:
        """Executes an approved entry using a point-in-time PriceSnapshot off the WS thread."""
        if not decision.approved or not decision.side:
            return
        if self._is_kill_active():
            self._handle_kill_switch()
            return
        if self.in_trade or self._position_sync_needed:
            return

        stale_reason = self._stale_data_reason(snap.timestamp_ms)
        if stale_reason is not None:
            self.metrics.inc("risk_vetoes")
            self._log_stale_skip_throttled(stale_reason)
            return

        cool_rem = max(0.0, (self.cooldown_until_ms - snap.timestamp_ms) / 1000.0)
        if cool_rem > 0.0 or self.cooldown > 0:
            self.metrics.inc("risk_vetoes")
            now_s = time.time()
            if (now_s - self._last_cooldown_log_ts) >= 5.0:
                self._last_cooldown_log_ts = now_s
                log.warning(
                    f"[{self.symbol}] [RISK VETO] COOLDOWN_ACTIVE: "
                    f"Cooldown active ({cool_rem:.1f}s / {self.cooldown} units left)"
                )
            return

        with self._trade_lock:
            if self._is_kill_active():
                self._handle_kill_switch()
                return
            if self.in_trade or self._position_sync_needed:
                return
            cool_rem = max(0.0, (self.cooldown_until_ms - snap.timestamp_ms) / 1000.0)
            if cool_rem > 0.0 or self.cooldown > 0:
                self.metrics.inc("risk_vetoes")
                return

            exchange_pos = self.exchange.get_position(self.symbol)
            if exchange_pos is None:
                self._position_sync_needed = True
                self.cooldown_until_ms = snap.timestamp_ms + 10_000
                return
            if exchange_pos != 0:
                self._adopt_position(amt=exchange_pos, ref_price=snap.mid_price, now_ms=snap.timestamp_ms)
                return

            balance = self._sync_equity_and_free_margin()
            entry_ref = snap.entry_ref
            book_depth = snap.book_depth_usdt

            alloc = self.pms.compute_target_allocation(
                balance=balance,
                price=entry_ref,
                step_size=self.step,
                ml_confidence=decision.confidence,
            )
            qty = alloc.quantity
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
                spread_bps=snap.spread_bps,
                book_depth_usdt=book_depth,
                expected_net_edge_bps=decision.expected_net_edge_bps,
                cooldown_remaining_sec=0.0,
                consecutive_losses=self.pms.consecutive_losses,
                daily_realized_pnl_usdt=self.pms.daily_realized_pnl_usdt,
            )
            if not risk_check.approved:
                self.metrics.inc("risk_vetoes")
                log.warning(f"[{self.symbol}] [RISK VETO] {risk_check.code}: {risk_check.reason}")
                return

            trade_id = f"tr_{uuid.uuid4().hex[:12]}"
            entry_filled = False
            try:
                submit_wall_t0 = time.monotonic()
                order = self.ems.submit_hybrid_entry(
                    symbol=self.symbol,
                    side=decision.side,
                    qty=qty,
                    limit_price=entry_ref,
                    execution_mode=decision.execution_mode,
                    timeout_ms=int(getattr(self.config, "gtx_timeout_ms", 1500)),
                )
                wall_elapsed_ms = max(0, int((time.monotonic() - submit_wall_t0) * 1000))
                self._log_order_execution(
                    order=order,
                    trade_id=trade_id,
                    order_role="ENTRY",
                    signal_ts_ms=snap.timestamp_ms,
                    signal_mid=snap.mid_price,
                    maker_taker=decision.execution_mode,
                    requested_price=entry_ref,
                )
                if order.status == OrderStatus.UNKNOWN:
                    self._position_sync_needed = True
                    self.cooldown_until_ms = snap.timestamp_ms + 10_000
                    log.warning(
                        f"[{self.symbol}] [EMS] Entry {decision.execution_mode} status UNKNOWN — "
                        "halting new entries until position sync"
                    )
                    return
                if order.status not in (OrderStatus.FILLED, OrderStatus.PARTIALLY_FILLED) or order.filled_qty <= 0:
                    self.cooldown_until_ms = snap.timestamp_ms + 10_000
                    log.info(f"[{self.symbol}] [EMS] Unfilled {decision.execution_mode} ({order.status.value}) — skipped")
                    return

                entry_filled = True
                filled_qty = order.filled_qty
                filled_price = self.exchange.get_position_entry(self.symbol) or order.avg_fill_price or entry_ref
                if not filled_price or filled_price <= 0:
                    self._position_sync_needed = True
                    self.cooldown_until_ms = snap.timestamp_ms + 10_000
                    log.error(f"[{self.symbol}] Filled entry missing valid price — awaiting position sync")
                    return

                if decision.execution_mode == "MAKER_GTX":
                    self.metrics.inc("maker_fills")
                else:
                    self.metrics.inc("taker_fills")

                targets: RiskTargets = self.risk_engine.calculate_targets(
                    side=decision.side,
                    entry_price=filled_price,
                    tick_size=self.tick,
                )

                candidates_ts = [snap.timestamp_ms + wall_elapsed_ms]
                book_ts_ms = self.market_data.book.last_event_ts_ms or 0
                if book_ts_ms >= snap.timestamp_ms:
                    candidates_ts.append(book_ts_ms)
                order_fill_ts_ms = int(getattr(order, "fill_ts_ms", 0) or 0)
                if snap.timestamp_ms <= order_fill_ts_ms <= snap.timestamp_ms + 86_400_000:
                    candidates_ts.append(order_fill_ts_ms)
                fill_ts_ms = max(candidates_ts)

                # Persist complete active position state together BEFORE placing brackets (hold clock starts at fill)
                self.entry_price = float(filled_price)
                self.entry_ts_ms = fill_ts_ms
                self.current_sl = targets.stop_loss
                self.current_qty = float(filled_qty)
                self.current_side = decision.side
                self.current_setup = decision.source
                self.current_prob = decision.confidence
                self._peak_unr_bps = 0.0
                self._opened_wall_ts = time.time()
                self._position_sync_needed = False
                self._active_trade_id = trade_id
                self._entry_order_id = order.client_order_id
                self._entry_exec_mode = decision.execution_mode
                self._entry_decision_reason = decision.reason
                self._entry_features = snap.entry_features
                self.in_trade = True

                close_side = "SELL" if decision.side == "BUY" else "BUY"
                sl_order, tp_order = self._arm_brackets(
                    close_side=close_side,
                    qty=float(filled_qty),
                    targets=targets,
                    parent_order_id=order.client_order_id,
                )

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
                self.cooldown_until_ms = snap.timestamp_ms + 10_000
                if entry_filled and not self.in_trade:
                    self.cancel_all_algo_orders()

    def _current_held_sec(self) -> float:
        event_held_s = (
            max(0.0, ((self.market_data.book.last_event_ts_ms or 0) - self.entry_ts_ms) / 1000.0)
            if self.entry_ts_ms
            else 0.0
        )
        wall_held_s = max(0.0, time.time() - self._opened_wall_ts) if self._opened_wall_ts > 0.0 else 0.0
        return max(event_held_s, wall_held_s)

    @staticmethod
    def _calc_move_bps(side: Optional[str], entry_price: Optional[float], exit_price: Optional[float]) -> float:
        if not side or not entry_price or entry_price <= 0 or not exit_price or exit_price <= 0:
            return 0.0
        if side == "BUY":
            return ((exit_price - entry_price) / entry_price) * 10000.0
        return ((entry_price - exit_price) / entry_price) * 10000.0

    def _clear_trade_state(self) -> None:
        self.in_trade = False
        self.entry_price = None
        self.entry_ts_ms = None
        self.current_sl = None
        self.current_qty = None
        self.current_side = None
        self.current_setup = "NONE"
        self._peak_unr_bps = 0.0
        self._opened_wall_ts = 0.0
        self._active_trade_id = ""
        self._entry_order_id = ""
        self._entry_exec_mode = "MAKER_GTX"
        self._entry_decision_reason = ""
        self._entry_features = None

    def close_active_position(self, exit_price: float, reason: str) -> None:
        with self._trade_lock:
            if not self.in_trade or not self.current_side or not self.current_qty or not self.entry_price:
                return
            close_side = "SELL" if self.current_side == "BUY" else "BUY"
            qty = self.current_qty
            held_sec = self._current_held_sec()
            move_bps = self._calc_move_bps(self.current_side, self.entry_price, exit_price)
            exit_ts_ms = self.market_data.book.last_event_ts_ms or int(time.time() * 1000)
            try:
                exit_order = self.ems.submit_reduce_only_exit(self.symbol, close_side, qty, exit_price)
                self._log_order_execution(
                    order=exit_order,
                    trade_id=self._active_trade_id,
                    order_role="EXIT",
                    signal_ts_ms=exit_ts_ms,
                    signal_mid=exit_price,
                    maker_taker="TAKER_MARKET",
                    requested_price=exit_price,
                )
                self.cancel_all_algo_orders()
                summary = self.post_trade.reconcile_closed_position(
                    side=self.current_side,
                    entry_price=self.entry_price,
                    exit_price=exit_price,
                    quantity=qty,
                    exit_reason=reason,
                    leverage=int(getattr(self.config, "leverage", 3)),
                    duration_candles=1,
                    held_sec=held_sec,
                )
                self._log_closed_trade_research(
                    side=self.current_side,
                    entry_price=self.entry_price,
                    exit_price=exit_price,
                    exit_ts_ms=int(getattr(exit_order, "fill_ts_ms", None) or exit_ts_ms),
                    exit_reason=reason,
                    held_sec=held_sec,
                    net_pnl_usdt=summary.net_pnl,
                )
                self.ml_engine.record_outcome(self.current_prob, summary.net_pnl > 0)
                self.metrics.inc("trades_closed")
                self.metrics.inc("realized_net_pnl_usdt", summary.net_pnl)
                loss_veto = self.risk_engine.check_trade_loss_limits(
                    symbol=self.symbol,
                    consecutive_losses=self.pms.consecutive_losses,
                    daily_realized_pnl_usdt=self.pms.daily_realized_pnl_usdt,
                )
                if loss_veto is not None:
                    log.warning(f"[{self.symbol}] [RISK HALT] {loss_veto.code}: {loss_veto.reason}")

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
                    log.info(
                        f"[{self.symbol}] [Close] Reason={reason} (ALREADY_CLOSED) | "
                        f"Held={held_sec:.1f}s | Move={move_bps:+.2f}bps"
                    )
                    self._log_closed_trade_research(
                        side=self.current_side,
                        entry_price=self.entry_price,
                        exit_price=exit_price,
                        exit_ts_ms=exit_ts_ms,
                        exit_reason=reason,
                        held_sec=held_sec,
                        net_pnl_usdt=0.0,
                    )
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
                if self.pms.check_daily_reset():
                    self.risk_engine.reset_daily_halt()

                if self._is_kill_active():
                    self._handle_kill_switch()
                else:
                    self._kill_logged = False
                    with self._trade_lock:
                        amt = self.exchange.get_position(self.symbol)
                        if amt is not None:
                            if amt == 0.0:
                                self._position_sync_needed = False
                            if self.in_trade and amt == 0.0:
                                exit_p = self.exchange.get_price(self.symbol) or self.entry_price or 0.0
                                closed_side = self.current_side or "BUY"
                                closed_entry = self.entry_price or exit_p
                                closed_qty = self.current_qty or 0.0
                                held_sec = self._current_held_sec()
                                move_bps = self._calc_move_bps(closed_side, closed_entry, exit_p)
                                exit_ts_ms = self.market_data.book.last_event_ts_ms or int(time.time() * 1000)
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
                                        held_sec=held_sec,
                                    )
                                    self._log_closed_trade_research(
                                        side=closed_side,
                                        entry_price=closed_entry,
                                        exit_price=exit_p,
                                        exit_ts_ms=exit_ts_ms,
                                        exit_reason="BRACKET_TP_SL_OR_MANUAL",
                                        held_sec=held_sec,
                                        net_pnl_usdt=summary.net_pnl,
                                    )
                                    self.ml_engine.record_outcome(self.current_prob, summary.net_pnl > 0)
                                    self.metrics.inc("trades_closed")
                                    self.metrics.inc("realized_net_pnl_usdt", summary.net_pnl)
                                    loss_veto = self.risk_engine.check_trade_loss_limits(
                                        symbol=self.symbol,
                                        consecutive_losses=self.pms.consecutive_losses,
                                        daily_realized_pnl_usdt=self.pms.daily_realized_pnl_usdt,
                                    )
                                    if loss_veto is not None:
                                        log.warning(f"[{self.symbol}] [RISK HALT] {loss_veto.code}: {loss_veto.reason}")
                                else:
                                    log.info(
                                        f"[{self.symbol}] [Close] Reason=BRACKET_TP_SL_OR_MANUAL | "
                                        f"Held={held_sec:.1f}s | Move={move_bps:+.2f}bps"
                                    )
                                self._clear_trade_state()
                            elif amt != 0.0 and (
                                not self.in_trade or not self.current_side or not self.current_qty or not self.entry_price
                            ):
                                self._adopt_position(amt=amt)
            except Exception as e:
                log.warning(f"[{self.symbol}] Monitor check error: {e}")

            now_s = time.time()
            self._refresh_clock_skew_if_due(now_s)

            # Hourly loud warning when running live with --override-gate
            if self._gate_overridden and (now_s - self._last_override_warn_ts) >= 3600.0:
                self._last_override_warn_ts = now_s
                log.warning("=" * 80)
                log.warning(f"[{self.symbol}] LIVE START GATE OVERRIDDEN (--override-gate): {self._gate_override_reason}")
                log.warning("=" * 80)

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

            # Periodic 60s telemetry heartbeat so operator can confirm live tick flow, latencies & candidate counts
            if now_s - self._last_heartbeat_ts >= 60.0:
                self._last_heartbeat_ts = now_s
                snap = self.metrics.snapshot()
                ws_age = (now_s - self.ws_client.last_message_ts) if self.ws_client is not None else 0.0
                pos_side = self.current_side or "FLAT"
                pos_qty = self.current_qty or 0.0
                held_s = max(0.0, now_s - self._opened_wall_ts) if (self.in_trade and self._opened_wall_ts > 0.0) else 0.0
                max_hold_s = float(getattr(self.config, "max_hold_sec", 30.0))
                p50_ms, p99_ms = self._drain_proc_percentiles()
                steal_pct = self._read_cpu_steal_pct()
                steal_str = f"{steal_pct:.2f}%" if steal_pct is not None else "N/A"
                log.info(
                    f"[{self.symbol}] [HEARTBEAT] BookUpdates={snap['book_updates']} | MarketTicks={snap['trade_events']} | "
                    f"Candidates={snap['candidates_generated']} | ArbOK={snap['arb_approved']} | Vetoes={snap['risk_vetoes']} | "
                    f"Closed={snap['trades_closed']} | Spread={snap['last_spread_bps']:.3f}bps | "
                    f"Pos={pos_side}:{pos_qty} | Held={held_s:.1f}s | "
                    f"ProcP50={p50_ms:.2f}ms | ProcP99={p99_ms:.2f}ms | CpuSteal={steal_str} | "
                    f"BookSynced={self.market_data.book.synced} | WsIdle={ws_age:.1f}s | LastReject={self._last_reject_reason}"
                )
                if self.in_trade and held_s > (max_hold_s + 10.0):
                    log.warning(
                        f"[{self.symbol}] [HEARTBEAT] Position {pos_side} {pos_qty} held {held_s:.1f}s > "
                        f"max_hold_sec+10 ({max_hold_s + 10.0:.1f}s)"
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
        if trading_mode == "live":
            self.startup_sanity_check()
        if trading_mode in ("live", "testnet") or getattr(self.exchange, "_paper_mode", False) is True:
            self.exchange.set_leverage(symbol=self.symbol, leverage=self.config.leverage)
            if trading_mode in ("live", "testnet"):
                self._sync_equity_and_free_margin()
        self._refresh_clock_skew_if_due(time.time())
        self.preload_data()

        self.start_exec_worker()
        self._monitor_thread = threading.Thread(
            target=self.position_monitor, name=f"monitor-{self.symbol}", daemon=True
        )
        self._monitor_thread.start()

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

    def _flatten_and_cancel_on_shutdown(self) -> None:
        try:
            amt = self.exchange.get_position(self.symbol)
            if amt is not None and amt != 0.0:
                close_side = "SELL" if amt > 0 else "BUY"
                close_qty = abs(float(amt))
                ref_price = self.exchange.get_price(self.symbol) or self.entry_price or 0.0
                log.info(f"[{self.symbol}] Shutdown flattening {close_side} {close_qty} (reduceOnly)...")
                exit_order = self.ems.submit_reduce_only_exit(self.symbol, close_side, close_qty, ref_price)
                exit_ts_ms = int(getattr(exit_order, "fill_ts_ms", None) or time.time() * 1000)
                self._log_order_execution(
                    order=exit_order,
                    trade_id=self._active_trade_id,
                    order_role="EXIT",
                    signal_ts_ms=int(time.time() * 1000),
                    signal_mid=ref_price,
                    maker_taker="TAKER_MARKET",
                    requested_price=ref_price,
                )

                flat_confirmed = False
                for _ in range(5):
                    check_amt = self.exchange.get_position(self.symbol)
                    if check_amt == 0.0:
                        flat_confirmed = True
                        break
                    time.sleep(0.2)

                if not flat_confirmed:
                    log.warning(f"[{self.symbol}] Shutdown position still non-zero after reduceOnly exit")
                else:
                    held_sec = self._current_held_sec()
                    move_bps = self._calc_move_bps(self.current_side or close_side, self.entry_price, ref_price)
                    if self.in_trade and self.current_side and self.entry_price and self.current_qty:
                        try:
                            summary = self.post_trade.reconcile_closed_position(
                                side=self.current_side,
                                entry_price=self.entry_price,
                                exit_price=ref_price or self.entry_price,
                                quantity=self.current_qty,
                                exit_reason="SHUTDOWN",
                                leverage=int(getattr(self.config, "leverage", 3)),
                                duration_candles=1,
                                held_sec=held_sec,
                            )
                            self._log_closed_trade_research(
                                side=self.current_side,
                                entry_price=self.entry_price,
                                exit_price=ref_price or self.entry_price,
                                exit_ts_ms=exit_ts_ms,
                                exit_reason="SHUTDOWN",
                                held_sec=held_sec,
                                net_pnl_usdt=summary.net_pnl,
                            )
                            self.metrics.inc("trades_closed")
                            self.metrics.inc("realized_net_pnl_usdt", summary.net_pnl)
                        except Exception as re:
                            log.warning(f"[{self.symbol}] Shutdown reconcile warning: {re}")
                    else:
                        log.info(
                            f"[{self.symbol}] [Close] Reason=SHUTDOWN | Held={held_sec:.1f}s | Move={move_bps:+.2f}bps"
                        )
                    self._clear_trade_state()
            elif amt == 0.0 and self.in_trade:
                self._clear_trade_state()
        except Exception as e:
            log.error(f"[{self.symbol}] Shutdown flatten error: {e}")

        try:
            self.cancel_all_algo_orders()
        except Exception as e:
            log.warning(f"[{self.symbol}] Shutdown cancel orders warning: {e}")

    def stop(self) -> None:
        self.stop_event.set()
        if self.ws_client is not None:
            self.ws_client.stop()

        if self._exec_worker_active:
            try:
                self._exec_queue.put_nowait(None)
            except Exception:
                pass
        if (
            self._exec_worker_thread is not None
            and self._exec_worker_thread.is_alive()
            and threading.current_thread() is not self._exec_worker_thread
        ):
            self._exec_worker_thread.join(timeout=5.0)
        if (
            self._monitor_thread is not None
            and self._monitor_thread.is_alive()
            and threading.current_thread() is not self._monitor_thread
        ):
            self._monitor_thread.join(timeout=3.0)

        acquired = self._trade_lock.acquire(timeout=5.0)
        try:
            self._flatten_and_cancel_on_shutdown()
        finally:
            if acquired:
                self._trade_lock.release()
