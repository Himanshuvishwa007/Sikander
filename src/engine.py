"""
Sikander Institutional Quant + ML Trading Engine.
Orchestrates all institutional subsystems (excluding Monitoring for now):
  1. Market Data Platform  (Binance API REST/WS + IndicatorTracker + DB candles)
  2. Alpha Engine          (Quant Multi-Regime Setups + ML Meta-Labeling Filter)
  3. Portfolio Management  (PMS: equity, drawdown, daily PnL, position sizing)
  4. Risk Management       (Independent Risk Engine: pre-trade vetoes, TP 1.4% / SL 0.9%, trailing stops)
  5. Order Management      (Lightweight OMS: clientOrderId, order states, bracket linking)
  6. Execution Management  (Binance EMS: market entry & conditional algo orders)
  7. Post-Trade System     (Reconciliation, P&L & fee attribution, SQLite/CSV reporting)
"""

import time
import json
import logging
import threading
from typing import Optional, Any
from urllib.parse import urlparse

import websocket as ws_client

from src.indicators import IndicatorTracker
from src.exchange import BinanceExchange
from src.strategy import AdaptiveMultiRegimeStrategy
from src.ml_filter import MLMetaFilter
from src.storage.database import TradingDatabase
from src.market_data.feed import MarketDataPlatform
from src.alpha.alpha_engine import AlphaEngine, AlphaSignal
from src.pms.portfolio import PortfolioManager
from src.risk.risk_engine import IndependentRiskEngine, RiskTargets
from src.oms.order_manager import OrderManager
from src.ems.execution_engine import BinanceExecutionEngine
from src.post_trade.post_trade import PostTradeSystem
from src.recorder import DataRecorder

log = logging.getLogger("Sikander.Engine")


class SikanderEngine:
    """
    Autonomous institutional trading engine instance for a single symbol.
    """

    def __init__(
        self,
        symbol: str,
        config: Any,
        exchange: BinanceExchange,
        ml_filter: Optional[MLMetaFilter] = None,
        ml_model: Optional[Any] = None,
        db: Optional[TradingDatabase] = None,
    ):
        self.symbol = symbol.upper()
        self.config = config
        self.exchange = exchange

        # 1. Data Storage (SQLite / PostgreSQL-compatible)
        db_path = getattr(config, "db_path", "data/sikander.db")
        self.db = db if db is not None else TradingDatabase(db_path=db_path)

        # 2. Market Data Platform
        self.indicators = IndicatorTracker(
            vwap_period=config.vwap_period,
            band_multiplier=config.vwap_band_mult,
            rsi_period=config.rsi_period,
            adx_period=config.adx_period,
            ema_period=config.ema_slow_period,
            ema_fast_period=config.ema_fast_period,
            ema_macro_period=getattr(config, "ema_macro_period", 288),
            ema_slope_lookback=getattr(config, "ema_slope_lookback", 12),
        )
        self.market_data = MarketDataPlatform(
            symbol=self.symbol,
            config=config,
            exchange=exchange,
            indicators=self.indicators,
            db=self.db,
        )

        # 3. Alpha Engine (Quant Setup Generator + ML Meta-Filter)
        self.ml_filter = ml_filter or MLMetaFilter(
            model_path=getattr(config, "ml_model_path", "models/meta_model.joblib"),
            default_threshold=getattr(config, "ml_confidence_threshold", 0.52),
        )
        self.ml_model = ml_model  # Optional legacy reference
        self.alpha_engine = AlphaEngine(
            symbol=self.symbol,
            config=config,
            ml_filter=self.ml_filter,
            db=self.db,
        )
        self.strategy: AdaptiveMultiRegimeStrategy = self.alpha_engine.quant_strategy
        self.last_alpha_signal: Optional[AlphaSignal] = None

        # 4. Portfolio Management System (PMS)
        # In live/testnet modes, defer baseline equity until first exchange balance sync
        # so small live accounts do not trigger false drawdown halts against sim_wallet_balance.
        trading_mode = str(getattr(config, "trading_mode", "paper")).lower()
        init_bal = 0.0 if trading_mode in ("live", "testnet") else float(getattr(config, "sim_wallet_balance", 100.0))
        self.pms = PortfolioManager(config=config, initial_balance=init_bal, db=self.db)

        # 5. Independent Risk Management System (TP 1.4% / SL 0.9%)
        self.risk_engine = IndependentRiskEngine(config=config, db=self.db)

        # 6. Order Management System (OMS) & Execution Management System (EMS)
        self.oms = OrderManager(db=self.db)
        self.ems = BinanceExecutionEngine(exchange=exchange, oms=self.oms)

        # 7. Post-Trade System (Reconciliation, P&L & Reporting)
        self.recorder = DataRecorder(output_dir="data")
        self.post_trade = PostTradeSystem(
            symbol=self.symbol,
            pms=self.pms,
            oms=self.oms,
            db=self.db,
            recorder=self.recorder,
        )

        # State tracking
        self.in_trade: bool = False
        self.cooldown: int = 0
        self.sl_algo_id: Optional[str] = None
        self.tp_algo_id: Optional[str] = None
        self.entry_price: Optional[float] = None
        self.current_sl: Optional[float] = None
        self.current_qty: Optional[float] = None
        self.current_side: Optional[str] = None
        self.current_setup: str = "NONE"
        self.breakeven_locked: bool = False
        self.bars_in_trade: int = 0

        # Concurrency & lifecycle
        self._trade_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.last_candle_time: float = time.time()
        self._ws: Optional[ws_client.WebSocketApp] = None

        # Precision parameters (cached from exchange via EMS)
        filters = self.ems.get_filters(self.symbol)
        self.step: float = filters["step"]
        self.tick: float = filters["tick"]
        self.min_notional: float = filters["min_notional"]

    def cancel_all_algo_orders(self) -> None:
        """Cancels active TP and SL algo orders for this symbol via EMS & OMS."""
        orders_to_cancel = [self.sl_algo_id, self.tp_algo_id]
        self.sl_algo_id = None
        self.tp_algo_id = None
        self.ems.cancel_all_symbol_orders(self.symbol, orders_to_cancel)

    def position_monitor(self) -> None:
        """
        Background daemon thread.
        Polls position status, triggers 2-stage trailing stops via Risk Engine,
        and invokes Post-Trade reconciliation when a position closes.
        """
        log.info(f"[{self.symbol}] Position monitor started")
        while not self.stop_event.is_set():
            try:
                amt = self.exchange.get_position(self.symbol)
                if amt is not None:
                    with self._trade_lock:
                        if self.in_trade and amt == 0.0:
                            log.info(f"[{self.symbol}] Position closed (flat) — cancelling orphan orders & reconciling")
                            exit_p = self.exchange.get_price(self.symbol) or self.entry_price or 0.0
                            closed_side = self.current_side or "BUY"
                            closed_entry = self.entry_price or exit_p
                            closed_qty = self.current_qty or 0.0
                            bars_held = self.bars_in_trade

                            self.cancel_all_algo_orders()
                            if closed_qty > 0 and closed_entry > 0:
                                summary = self.post_trade.reconcile_closed_position(
                                    side=closed_side,
                                    entry_price=closed_entry,
                                    exit_price=exit_p,
                                    quantity=closed_qty,
                                    exit_reason="TP_SL_OR_MANUAL_CLOSE",
                                    leverage=int(getattr(self.config, "leverage", 3)),
                                    duration_candles=max(1, bars_held),
                                )
                                if summary.net_pnl < 0:
                                    loss_cool = int(getattr(self.config, "loss_cooldown_candles", 24))
                                    self.cooldown = max(self.cooldown, loss_cool)
                                    log.info(f"[{self.symbol}] Loss exit detected — enforcing {self.cooldown}-candle post-SL cooldown")
                            self.in_trade = False
                            self.entry_price = None
                            self.current_sl = None
                            self.current_qty = None
                            self.current_side = None
                            self.breakeven_locked = False
                            self.bars_in_trade = 0
                        elif not self.in_trade and amt != 0.0:
                            self.in_trade = True
                            self.post_trade.record_startup_sync(amt)
                            if not self.sl_algo_id and not self.tp_algo_id:
                                self.protect_existing_position(amt)
                        elif self.in_trade and amt != 0.0 and self.entry_price and self.current_sl and getattr(self.config, "enable_trailing_stop", False):
                            current_p = self.exchange.get_price(self.symbol)
                            if current_p and current_p > 0:
                                pos_side = "BUY" if amt > 0 else "SELL"
                                new_sl = self.risk_engine.check_trailing_stop(
                                    side=pos_side,
                                    entry_price=self.entry_price,
                                    current_price=current_p,
                                    current_sl=self.current_sl,
                                    tick_size=self.tick,
                                )
                                if new_sl is not None:
                                    close_side = "SELL" if pos_side == "BUY" else "BUY"
                                    qty = abs(amt)
                                    gain_pct = abs(current_p - self.entry_price) / self.entry_price
                                    tag = "PROFIT LOCK" if gain_pct >= getattr(self.config, "profit_lock_trigger_pct", 0.009) else "BREAK-EVEN"
                                    log.info(
                                        f"[{self.symbol}] {tag} TRIGGERED | Price={current_p:.2f} (+{gain_pct*100:.2f}%) | "
                                        f"Moving SL {self.current_sl:.2f} -> {new_sl:.2f}"
                                    )
                                    if self.sl_algo_id:
                                        try:
                                            self.ems.cancel_conditional_order(
                                                self.symbol, self.oms.active_sl_id, self.sl_algo_id
                                            )
                                        except Exception as ce:
                                            log.warning(f"[{self.symbol}] Failed to cancel prior SL {self.sl_algo_id}: {ce}")
                                    try:
                                        sl_order = self.ems.submit_conditional_bracket(
                                            symbol=self.symbol,
                                            side=close_side,
                                            order_type="STOP_MARKET",
                                            trigger_price=new_sl,
                                            qty=qty,
                                            parent_order_id=self.oms.active_entry_id,
                                        )
                                        self.sl_algo_id = sl_order.exchange_order_id
                                        self.oms.active_sl_id = sl_order.client_order_id
                                        self.current_sl = new_sl
                                        self.breakeven_locked = True
                                        log.info(f"[{self.symbol}] {tag} SL Order active: ID={self.sl_algo_id}")
                                    except Exception as pe:
                                        log.error(f"[{self.symbol}] Failed to place {tag} SL order: {pe}")
            except Exception as e:
                log.warning(f"[{self.symbol}] Monitor check error: {e}")

            self.stop_event.wait(self.config.position_poll_interval)

        log.info(f"[{self.symbol}] Position monitor stopped")

    def protect_existing_position(self, amt: float) -> None:
        """Protects an existing open position with Risk Engine TP (1.4%) and SL (0.9%) brackets."""
        try:
            entry = self.exchange.get_position_entry(self.symbol)
            if not entry or entry == 0:
                return

            side = "BUY" if amt > 0 else "SELL"
            close_side = "SELL" if side == "BUY" else "BUY"
            qty = abs(amt)

            targets: RiskTargets = self.risk_engine.calculate_targets(
                side=side,
                entry_price=entry,
                tick_size=self.tick,
            )

            log.info(
                f"[{self.symbol}] Protecting open {side} position | Entry={entry:.2f} | "
                f"TP={targets.take_profit:.2f} (+{targets.tp_pct*100:.2f}%) | "
                f"SL={targets.stop_loss:.2f} (-{targets.sl_pct*100:.2f}%) | Qty={qty}"
            )

            sl_order = self.ems.submit_conditional_bracket(
                symbol=self.symbol,
                side=close_side,
                order_type="STOP_MARKET",
                trigger_price=targets.stop_loss,
                qty=qty,
            )
            tp_order = self.ems.submit_conditional_bracket(
                symbol=self.symbol,
                side=close_side,
                order_type="TAKE_PROFIT_MARKET",
                trigger_price=targets.take_profit,
                qty=qty,
            )

            self.sl_algo_id = sl_order.exchange_order_id
            self.tp_algo_id = tp_order.exchange_order_id
            self.oms.register_bracket("existing_pos", sl_order.client_order_id, tp_order.client_order_id)

            self.entry_price = entry
            self.current_sl = targets.stop_loss
            self.current_qty = qty
            self.current_side = side
            self.breakeven_locked = False

        except Exception as e:
            log.warning(f"[{self.symbol}] Could not attach TP/SL to open position: {e}")

    def preload_data(self) -> None:
        """Preloads historical klines via MarketDataPlatform to initialize indicator buffers."""
        try:
            vals = self.market_data.preload_history(limit=self.config.vwap_period)
            vwap_str = f"{vals.vwap:.2f}" if vals.vwap else "NA"
            band_str = f"[{vals.lower_band:.2f} - {vals.upper_band:.2f}]" if vals.lower_band else "NA"
            rsi_str = f"{vals.rsi:.1f}" if vals.rsi else "NA"
            adx_str = f"{vals.adx:.1f}" if vals.adx else "NA"
            log.info(
                f"[{self.symbol}] Preload complete — VWAP={vwap_str} | Bands={band_str} | RSI={rsi_str} | ADX={adx_str}"
            )
        except Exception as e:
            log.error(f"[{self.symbol}] Failed to preload historical data: {e}")
            raise

    def place_trade(
        self,
        side: str,
        price: float,
        vwap_target: Optional[float] = None,
        ml_confidence: float = 0.55,
        quant_setup: str = "NONE",
    ) -> None:
        """
        Full Institutional Execution Pipeline:
          PMS Sizing -> Independent Risk Engine Check -> EMS Market Entry ->
          Risk Target Calculation (TP 1.4% / SL 0.9%) -> EMS Bracket Orders -> OMS + PostTrade Open
        """
        with self._trade_lock:
            exchange_pos = self.exchange.get_position(self.symbol)
            if exchange_pos is None:
                log.warning(f"[{self.symbol}] Exchange position query failed; skipping trade for safety")
                return
            if exchange_pos != 0:
                self.in_trade = True
                return

            balance = self.exchange.get_balance()
            self.pms.sync_balance(balance)
            if self.pms.check_daily_reset():
                self.risk_engine.reset_daily_halt()

            allocation = self.pms.compute_target_allocation(
                balance=balance,
                price=price,
                step_size=self.step,
                ml_confidence=ml_confidence,
            )
            qty = allocation.quantity

            risk_check = self.risk_engine.pre_trade_check(
                symbol=self.symbol,
                side=side,
                quantity=qty,
                price=price,
                balance=balance,
                min_notional=self.min_notional,
                in_trade=self.in_trade,
                cooldown=self.cooldown,
                exchange_position=exchange_pos,
                drawdown_pct=self.pms.current_drawdown_pct,
                daily_pnl_pct=self.pms.daily_pnl_pct,
            )
            if not risk_check.approved:
                log.warning(f"[{self.symbol}] [RISK VETO] {risk_check.code}: {risk_check.reason}")
                return

            close_side = "SELL" if side == "BUY" else "BUY"

            try:
                log.info(f"[{self.symbol}] [EMS] Submitting {side} MARKET order ({qty} units | {allocation.reason})...")
                entry_order = self.ems.submit_market_entry(
                    symbol=self.symbol,
                    side=side,
                    qty=qty,
                    ref_price=price,
                )

                time.sleep(0.5)

                entry = self.exchange.get_position_entry(self.symbol)
                if not entry or entry == 0:
                    log.error(f"[{self.symbol}] Could not fetch entry price — aborting SL/TP placement")
                    return

                targets: RiskTargets = self.risk_engine.calculate_targets(
                    side=side,
                    entry_price=entry,
                    tick_size=self.tick,
                )

                log.info(
                    f"[{self.symbol}] {side} FILLED | Entry={targets.entry_price:.2f} | "
                    f"TP={targets.take_profit:.2f} (+{targets.tp_pct*100:.2f}%) | "
                    f"SL={targets.stop_loss:.2f} (-{targets.sl_pct*100:.2f}%) | "
                    f"R:R={targets.risk_reward_ratio:.2f}:1 | Qty={qty}"
                )

                sl_order = self.ems.submit_conditional_bracket(
                    symbol=self.symbol,
                    side=close_side,
                    order_type="STOP_MARKET",
                    trigger_price=targets.stop_loss,
                    qty=qty,
                    parent_order_id=entry_order.client_order_id,
                )
                tp_order = self.ems.submit_conditional_bracket(
                    symbol=self.symbol,
                    side=close_side,
                    order_type="TAKE_PROFIT_MARKET",
                    trigger_price=targets.take_profit,
                    qty=qty,
                    parent_order_id=entry_order.client_order_id,
                )

                self.sl_algo_id = sl_order.exchange_order_id
                self.tp_algo_id = tp_order.exchange_order_id
                self.oms.register_bracket(
                    entry_order.client_order_id,
                    sl_order.client_order_id,
                    tp_order.client_order_id,
                )

                self.recorder.record_trade_open(
                    symbol=self.symbol,
                    side=side,
                    entry_price=targets.entry_price,
                    quantity=qty,
                    leverage=int(getattr(self.config, "leverage", 3)),
                    tp_price=targets.take_profit,
                    sl_price=targets.stop_loss,
                    balance=balance,
                    mode=str(getattr(self.config, "trading_mode", "paper")).upper(),
                )

                self.entry_price = targets.entry_price
                self.current_sl = targets.stop_loss
                self.current_qty = qty
                self.current_side = side
                self.current_setup = quant_setup
                self.breakeven_locked = False
                self.bars_in_trade = 0

                self.in_trade = True
                self.cooldown = self.config.cooldown_candles

            except Exception as e:
                log.error(f"[{self.symbol}] TRADE ERROR: {e}")
                self.cancel_all_algo_orders()

    def exit_position_on_regime_shift(self, close_price: float, reason: str) -> None:
        """Closes an active position when market behavior flips against the trade thesis."""
        with self._trade_lock:
            if not self.in_trade or not self.current_side or not self.current_qty or not self.entry_price:
                return
            close_side = "SELL" if self.current_side == "BUY" else "BUY"
            qty = self.current_qty
            try:
                log.info(f"[{self.symbol}] [REGIME_EXIT] Closing {self.current_side} @ {close_price:.2f} | {reason}")
                self.ems.submit_market_entry(
                    symbol=self.symbol,
                    side=close_side,
                    qty=qty,
                    ref_price=close_price,
                )
                self.cancel_all_algo_orders()
                summary = self.post_trade.reconcile_closed_position(
                    side=self.current_side,
                    entry_price=self.entry_price,
                    exit_price=close_price,
                    quantity=qty,
                    exit_reason=f"REGIME_SHIFT_EXIT:{reason}",
                    leverage=int(getattr(self.config, "leverage", 3)),
                    duration_candles=max(1, self.bars_in_trade),
                )
                self.in_trade = False
                self.entry_price = None
                self.current_sl = None
                self.current_qty = None
                self.current_side = None
                self.current_setup = "NONE"
                self.breakeven_locked = False
                self.bars_in_trade = 0
                if summary.net_pnl < 0:
                    loss_cool = int(getattr(self.config, "loss_cooldown_candles", 12))
                    self.cooldown = max(self.cooldown, loss_cool)
                else:
                    self.cooldown = int(getattr(self.config, "cooldown_candles", 1))
            except Exception as e:
                log.error(f"[{self.symbol}] REGIME_EXIT failed: {e}")

    def process_candle(
        self,
        open_p: float,
        high: float,
        low: float,
        close: float,
        volume: float,
        timestamp: Optional[int] = None,
    ) -> None:
        """Unified candle processing entrypoint for live feed and testing."""
        self.on_kline(open_p=open_p, high=high, low=low, close=close, volume=volume, timestamp=timestamp)

    def on_kline(
        self,
        open_p: float,
        high: float,
        low: float,
        close: float,
        volume: float,
        timestamp: Optional[int] = None,
    ) -> None:
        """Handles a newly closed candle through MarketData -> AlphaEngine -> Risk/PMS/OMS/EMS."""
        if self.pms.check_daily_reset():
            self.risk_engine.reset_daily_halt()

        vals = self.market_data.ingest_candle(
            open_p=open_p,
            high=high,
            low=low,
            close=close,
            volume=volume,
            timestamp=timestamp,
        )

        alpha_sig = self.alpha_engine.generate_signal(
            close=close,
            indicators=vals,
            open_price=open_p,
            high=high,
            low=low,
            volume=volume,
        )
        self.last_alpha_signal = alpha_sig

        rsi_str = f"{vals.rsi:.1f}" if vals.rsi else "NA"
        adx_str = f"{vals.adx:.1f}" if vals.adx else "NA"
        vwap_str = f"{vals.vwap:.2f}" if vals.vwap else "NA"
        ml_str = f"ML={alpha_sig.ml_probability*100:.1f}%" if alpha_sig.quant_setup != "NONE" else "ML=NA"

        log.info(
            f"[{self.symbol}] CLOSE={close:.2f} | REGIME={alpha_sig.regime.value} | "
            f"SETUP={alpha_sig.quant_setup} | {ml_str} | VWAP={vwap_str} | "
            f"RSI={rsi_str} | ADX={adx_str} | IN_TRADE={self.in_trade}"
        )

        if self.in_trade and self.current_side and self.entry_price:
            regime_exit_reason = self.alpha_engine.check_regime_exit(
                side=self.current_side,
                setup_name=self.current_setup,
                indicators=vals,
                bars_held=self.bars_in_trade,
                entry_price=self.entry_price,
                current_price=close,
            )
            if regime_exit_reason:
                self.exit_position_on_regime_shift(close_price=close, reason=regime_exit_reason)
                return

            max_hold = int(getattr(self.config, "max_hold_candles", 48))
            if max_hold > 0 and self.bars_in_trade >= max_hold:
                self.exit_position_on_regime_shift(
                    close_price=close,
                    reason=f"HORIZON_EXIT ({self.bars_in_trade} bars >= {max_hold})",
                )
                return

        if alpha_sig.signal:
            log.info(
                f"[{self.symbol}] *** TRIGGER {alpha_sig.signal} | Setup={alpha_sig.quant_setup} | "
                f"{alpha_sig.reason} ***"
            )
            self.place_trade(
                side=alpha_sig.signal,
                price=close,
                vwap_target=vals.vwap,
                ml_confidence=alpha_sig.confidence,
                quant_setup=alpha_sig.quant_setup,
            )

        with self._trade_lock:
            if self.in_trade:
                self.bars_in_trade += 1
            if self.cooldown > 0:
                self.cooldown -= 1

    def on_ws_message(self, message: str) -> None:
        """Parses Binance WebSocket message."""
        try:
            msg = json.loads(message)
            self.last_candle_time = time.time()

            if msg.get("e") == "kline":
                k = msg["k"]
                if not k.get("x", False):
                    return

                self.on_kline(
                    open_p=float(k["o"]),
                    high=float(k["h"]),
                    low=float(k["l"]),
                    close=float(k["c"]),
                    volume=float(k["v"]),
                    timestamp=int(k["t"]),
                )

        except Exception as e:
            log.error(f"[{self.symbol}] WS parse error: {e}")

    def start(self) -> None:
        """Starts the autonomous trading loop (alias for run)."""
        self.run()

    def run(self) -> None:
        """Main execution loop."""
        log.info(f"[{self.symbol}] Initializing leverage to {self.config.leverage}x...")
        self.exchange.set_leverage(symbol=self.symbol, leverage=self.config.leverage)
        live_bal = self.exchange.get_balance()
        if live_bal and live_bal > 0:
            self.pms.sync_balance(live_bal)
            log.info(f"[{self.symbol}] Synced account equity: {live_bal:.2f} USDT")
        self.preload_data()

        monitor_thread = threading.Thread(
            target=self.position_monitor,
            name=f"monitor-{self.symbol}",
            daemon=True,
        )
        monitor_thread.start()

        rr_str = f"{self.config.tp_pct_min / self.config.sl_pct:.2f}:1 R:R" if self.config.sl_pct else "NA"
        log.info(
            f"[{self.symbol}] BOT STARTED | Architecture=Quant+ML Meta-Labeling | "
            f"SL=-{self.config.sl_pct*100:.1f}% | TP=+{self.config.tp_pct_min*100:.1f}% ({rr_str}) | "
            f"BreakEven=+{self.config.breakeven_trigger_pct*100:.1f}% | ProfitLock=+{self.config.profit_lock_trigger_pct*100:.2f}%"
        )

        if self.config.data_feed == "rest":
            log.info(f"[{self.symbol}] Data Feed Mode: REST Polling (every 5s)")
            self.run_rest_polling(fallback_duration_sec=999999999)
            return

        stream_name = f"{self.symbol.lower()}@kline_{self.config.interval}"
        ws_url = f"{self.config.ws_base_url}/{stream_name}"

        consecutive_ws_failures = 0
        max_ws_failures = 3

        while not self.stop_event.is_set():
            if consecutive_ws_failures >= max_ws_failures:
                log.warning(
                    f"[{self.symbol}] WebSocket disconnected {consecutive_ws_failures}x. "
                    f"Switching to REST Polling Mode..."
                )
                self.run_rest_polling(fallback_duration_sec=3600)
                consecutive_ws_failures = 0
                continue

            self._ws = None
            wst = None
            ws_closed_event = threading.Event()
            connect_start_time = time.time()
            received_any_message = False

            try:
                def _on_message(_ws, message):
                    nonlocal received_any_message
                    received_any_message = True
                    self.on_ws_message(message)

                def _on_error(_ws, error):
                    log.error(f"[{self.symbol}] WS error: {error}")
                    ws_closed_event.set()

                def _on_open(_ws):
                    log.info(f"[{self.symbol}] WebSocket connected ({stream_name})")
                    self.last_candle_time = time.time()

                def _on_close(_ws, status_code, msg):
                    log.info(f"[{self.symbol}] WebSocket closed (Code: {status_code}, Msg: {msg})")
                    ws_closed_event.set()

                self._ws = ws_client.WebSocketApp(
                    ws_url,
                    on_message=_on_message,
                    on_error=_on_error,
                    on_open=_on_open,
                    on_close=_on_close,
                )

                run_kwargs = {"ping_interval": 20, "ping_timeout": 10}
                if getattr(self.config, "proxy", ""):
                    parsed = urlparse(self.config.proxy)
                    if parsed.hostname:
                        run_kwargs["http_proxy_host"] = parsed.hostname
                        run_kwargs["http_proxy_port"] = parsed.port or 8080
                        if parsed.username:
                            run_kwargs["http_proxy_auth"] = (parsed.username, parsed.password or "")

                wst = threading.Thread(
                    target=lambda: self._ws.run_forever(**run_kwargs),
                    name=f"ws-{self.symbol}",
                    daemon=True,
                )
                wst.start()
                self.last_candle_time = time.time()

                while not self.stop_event.is_set():
                    time.sleep(2)
                    if ws_closed_event.is_set() or not wst.is_alive():
                        log.info(f"[{self.symbol}] WebSocket disconnected — reconnecting...")
                        break
                    elapsed = time.time() - self.last_candle_time
                    if elapsed > self.config.watchdog_timeout_sec:
                        log.warning(f"[{self.symbol}] Watchdog: No candle data in {int(elapsed)}s — reconnecting...")
                        break

            except Exception as e:
                log.error(f"[{self.symbol}] WebSocket connection error: {e}")

            finally:
                if self._ws:
                    try:
                        self._ws.close()
                    except Exception:
                        pass
                if wst and wst.is_alive():
                    wst.join(timeout=2.0)

            session_duration = time.time() - connect_start_time
            if not received_any_message and session_duration < 10.0:
                consecutive_ws_failures += 1
            else:
                consecutive_ws_failures = 0

            if not self.stop_event.is_set():
                log.info(f"[{self.symbol}] Reconnecting WebSocket in 3 seconds...")
                self.stop_event.wait(3.0)

        log.info(f"[{self.symbol}] Bot run loop terminated")

    def run_rest_polling(self, fallback_duration_sec: int = 300) -> None:
        """Resilient REST Polling Fallback checking Binance every 5 seconds."""
        start_time = time.time()
        last_processed_ts = self.market_data.last_candle_ts
        log.info(f"[{self.symbol}] REST Polling active (checking every 5s)...")

        while not self.stop_event.is_set():
            if time.time() - start_time >= fallback_duration_sec:
                log.info(f"[{self.symbol}] REST Polling period elapsed. Retrying WebSocket stream...")
                break

            try:
                candle = self.market_data.fetch_latest_closed_candle()
                if candle is not None:
                    candle_ts, open_p, high, low, close, vol = candle
                    if candle_ts > last_processed_ts:
                        last_processed_ts = candle_ts
                        self.on_kline(
                            open_p=open_p,
                            high=high,
                            low=low,
                            close=close,
                            volume=vol,
                            timestamp=candle_ts,
                        )
            except Exception as e:
                log.warning(f"[{self.symbol}] REST Polling error: {e}")

            self.stop_event.wait(5.0)

    def stop(self) -> None:
        """Signals graceful shutdown and closes database connection."""
        log.info(f"[{self.symbol}] Stopping bot...")
        self.stop_event.set()
        if self._ws:
            try:
                self._ws.close()
            except Exception:
                pass
        try:
            self.db.close()
        except Exception:
            pass
