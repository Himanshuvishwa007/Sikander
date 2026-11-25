"""
Sikander quantitative trading engine module.
Orchestrates WebSocket / REST market feeds, indicator updates, position monitoring,
ML meta-model filtering, and risk-managed conditional execution.
"""

import time
import json
import logging
import threading
from typing import Optional, Any
from urllib.parse import urlparse

import websocket as ws_client
from binance.client import Client

from src.indicators import IndicatorTracker, IndicatorValues
from src.exchange import BinanceExchange
from src.strategy import MLAlphaStrategy, AdaptiveMultiRegimeStrategy, TradeTargets, MarketRegime
from src.ml_signal import MLDirectionalModel

log = logging.getLogger("Sikander.Engine")


class SikanderEngine:
    """
    Autonomous trading engine instance for a single symbol.
    Runs market data feed, real-time indicator tracking, ML-native directional prediction,
    and risk-managed conditional execution.
    """

    def __init__(
        self,
        symbol: str,
        config: Any,
        exchange: BinanceExchange,
        ml_model: Optional[MLDirectionalModel] = None,
        ml_filter: Optional[Any] = None
    ):
        self.symbol = symbol.upper()
        self.config = config
        self.exchange = exchange

        # Core modules
        self.indicators = IndicatorTracker(
            vwap_period=config.vwap_period,
            band_multiplier=config.vwap_band_mult,
            rsi_period=config.rsi_period,
            adx_period=config.adx_period,
            ema_period=config.ema_slow_period,
            ema_fast_period=config.ema_fast_period,
            ema_macro_period=getattr(config, "ema_macro_period", 288),
            ema_slope_lookback=getattr(config, "ema_slope_lookback", 12)
        )

        self.ml_model = ml_model or MLDirectionalModel(
            model_path=getattr(config, "ml_model_path", "models/ml_alpha_model.joblib"),
            default_threshold=getattr(config, "ml_confidence_threshold", 0.56),
            edge_margin=getattr(config, "ml_edge_margin", 0.03),
            min_atr_pct=getattr(config, "min_atr_pct", 0.0008)
        )
        self.ml_filter = ml_filter  # Legacy compat attribute
        self.strategy = MLAlphaStrategy(config=config, ml_model=self.ml_model)

        # State tracking
        self.in_trade: bool = False
        self.cooldown: int = 0
        self.sl_algo_id: Optional[str] = None
        self.tp_algo_id: Optional[str] = None
        self.entry_price: Optional[float] = None
        self.current_sl: Optional[float] = None
        self.current_qty: Optional[float] = None
        self.current_side: Optional[str] = None
        self.breakeven_locked: bool = False

        # Concurrency & lifecycle
        self._trade_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.last_candle_time: float = time.time()
        self._ws: Optional[ws_client.WebSocketApp] = None

        # Precision parameters (cached from exchange)
        filters = self.exchange.get_symbol_filters(self.symbol)
        self.step: float = filters["step"]
        self.tick: float = filters["tick"]
        self.min_notional: float = filters["min_notional"]

    def cancel_all_algo_orders(self) -> None:
        """Cancels active TP and SL algo orders for this symbol."""
        orders_to_cancel = [self.sl_algo_id, self.tp_algo_id]
        self.sl_algo_id = None
        self.tp_algo_id = None
        self.exchange.cancel_all_algo_orders(self.symbol, orders_to_cancel)

    def position_monitor(self) -> None:
        """
        Background daemon thread.
        Polls position status and cancels orphan TP/SL orders when a trade closes.
        Also attaches TP/SL to pre-existing open positions on startup.
        """
        log.info(f"[{self.symbol}] Position monitor started")
        while not self.stop_event.is_set():
            try:
                amt = self.exchange.get_position(self.symbol)
                if amt is not None:
                    with self._trade_lock:
                        if self.in_trade and amt == 0.0:
                            log.info(f"[{self.symbol}] Position closed (flat) — cancelling all open/orphan orders")
                            self.cancel_all_algo_orders()
                            self.in_trade = False
                            self.entry_price = None
                            self.current_sl = None
                            self.current_qty = None
                            self.current_side = None
                            self.breakeven_locked = False
                        elif not self.in_trade and amt != 0.0:
                            # Existing position detected on startup or manual trade
                            self.in_trade = True
                            if not self.sl_algo_id and not self.tp_algo_id:
                                self.protect_existing_position(amt)
                        elif self.in_trade and amt != 0.0 and self.entry_price and self.current_sl:
                            # Check Dynamic Trailing Stop (Break-Even or Profit Lock)
                            current_p = self.exchange.get_price(self.symbol)
                            if current_p and current_p > 0:
                                pos_side = "BUY" if amt > 0 else "SELL"
                                new_sl = self.strategy.check_breakeven_trigger(
                                    side=pos_side,
                                    entry_price=self.entry_price,
                                    current_price=current_p,
                                    current_sl=self.current_sl,
                                    tick_size=self.tick
                                )
                                if new_sl is not None:
                                    close_side = "SELL" if pos_side == "BUY" else "BUY"
                                    qty = abs(amt)
                                    gain_pct = abs(current_p - self.entry_price) / self.entry_price
                                    tag = "PROFIT LOCK" if gain_pct >= getattr(self.config, "profit_lock_trigger_pct", 0.009) else "BREAK-EVEN"
                                    log.info(
                                        f"[{self.symbol}] 🎯 {tag} TRIGGERED! Price={current_p:.2f} (+{gain_pct*100:.2f}%) | "
                                        f"Moving SL from {self.current_sl:.2f} to {new_sl:.2f} (Entry: {self.entry_price:.2f})"
                                    )
                                    if self.sl_algo_id:
                                        try:
                                            self.exchange.cancel_algo_order(self.symbol, self.sl_algo_id)
                                        except Exception as ce:
                                            log.warning(f"[{self.symbol}] Failed to cancel prior SL order {self.sl_algo_id}: {ce}")
                                    try:
                                        self.sl_algo_id = self.exchange.place_algo_order(
                                            symbol=self.symbol,
                                            side=close_side,
                                            order_type="STOP_MARKET",
                                            trigger_price=new_sl,
                                            qty=qty
                                        )
                                        self.current_sl = new_sl
                                        self.breakeven_locked = True
                                        log.info(f"[{self.symbol}] ✅ {tag} SL Order active: ID={self.sl_algo_id}")
                                    except Exception as pe:
                                        log.error(f"[{self.symbol}] Failed to place {tag} SL order: {pe}")
            except Exception as e:
                log.warning(f"[{self.symbol}] Monitor check error: {e}")

            self.stop_event.wait(self.config.position_poll_interval)

        log.info(f"[{self.symbol}] Position monitor stopped")

    def protect_existing_position(self, amt: float) -> None:
        """Protects an existing open position with TP and SL if none exist."""
        try:
            entry = self.exchange.get_position_entry(self.symbol)
            if not entry or entry == 0:
                return

            side = "BUY" if amt > 0 else "SELL"
            close_side = "SELL" if side == "BUY" else "BUY"
            qty = abs(amt)

            targets: TradeTargets = self.strategy.calculate_targets(
                side=side,
                entry_price=entry,
                tick_size=self.tick
            )

            log.info(
                f"[{self.symbol}] Protecting open {side} position | Entry={entry:.2f} | "
                f"TP={targets.take_profit:.2f} (+{targets.tp_pct*100:.2f}%) | "
                f"SL={targets.stop_loss:.2f} (-{targets.sl_pct*100:.2f}%) | Qty={qty}"
            )

            self.sl_algo_id = self.exchange.place_algo_order(
                symbol=self.symbol,
                side=close_side,
                order_type="STOP_MARKET",
                trigger_price=targets.stop_loss,
                qty=qty
            )
            log.info(f"[{self.symbol}] Attached SL order: ID={self.sl_algo_id}")

            self.tp_algo_id = self.exchange.place_algo_order(
                symbol=self.symbol,
                side=close_side,
                order_type="TAKE_PROFIT_MARKET",
                trigger_price=targets.take_profit,
                qty=qty
            )
            log.info(f"[{self.symbol}] Attached TP order: ID={self.tp_algo_id}")

            self.entry_price = entry
            self.current_sl = targets.stop_loss
            self.current_qty = qty
            self.current_side = side
            self.breakeven_locked = False

        except Exception as e:
            log.warning(f"[{self.symbol}] Could not attach TP/SL to open position: {e}")

    def preload_data(self) -> None:
        """Preloads historical klines to initialize indicator buffers."""
        log.info(f"[{self.symbol}] Preloading {self.config.vwap_period} historical candles ({self.config.interval})...")
        try:
            klines = self.exchange.fetch_klines(
                symbol=self.symbol,
                interval=self.config.interval,
                limit=self.config.vwap_period
            )
            vals = self.indicators.warmup(klines)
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

    def place_trade(self, side: str, price: float, vwap_target: Optional[float] = None) -> None:
        """
        Executes a market entry order and attaches conditional TP and SL algo orders.
        """
        with self._trade_lock:
            if self.in_trade:
                return
            if self.cooldown > 0:
                log.info(f"[{self.symbol}] In cooldown ({self.cooldown} candles remaining), skipping trade")
                return

            if self.exchange.get_position(self.symbol) != 0:
                self.in_trade = True
                return

            balance = self.exchange.get_balance()
            qty = self.strategy.calculate_quantity(
                balance=balance,
                price=price,
                step_size=self.step,
                min_notional=self.min_notional
            )

            if qty <= 0:
                log.warning(f"[{self.symbol}] Insufficient balance or quantity for trade (Balance: {balance:.2f} USDT)")
                return

            close_side = "SELL" if side == "BUY" else "BUY"

            try:
                log.info(f"[{self.symbol}] Executing {side} market order for {qty} units...")
                self.exchange.create_market_order(
                    symbol=self.symbol,
                    side=side,
                    qty=qty
                )

                time.sleep(0.5)

                entry = self.exchange.get_position_entry(self.symbol)
                if not entry or entry == 0:
                    log.error(f"[{self.symbol}] Could not fetch entry price — aborting SL/TP order placement")
                    return

                targets: TradeTargets = self.strategy.calculate_targets(
                    side=side,
                    entry_price=entry,
                    tick_size=self.tick,
                    vwap_target=vwap_target
                )

                log.info(
                    f"[{self.symbol}] {side} FILLED | Entry={targets.entry_price:.2f} | "
                    f"TP={targets.take_profit:.2f} (+{targets.tp_pct*100:.2f}%) | "
                    f"SL={targets.stop_loss:.2f} (-{targets.sl_pct*100:.2f}%) | Qty={qty}"
                )

                # Place Stop Loss algo order
                self.sl_algo_id = self.exchange.place_algo_order(
                    symbol=self.symbol,
                    side=close_side,
                    order_type="STOP_MARKET",
                    trigger_price=targets.stop_loss,
                    qty=qty
                )
                log.info(f"[{self.symbol}] SL algo order placed: ID={self.sl_algo_id}")

                # Place Take Profit algo order
                self.tp_algo_id = self.exchange.place_algo_order(
                    symbol=self.symbol,
                    side=close_side,
                    order_type="TAKE_PROFIT_MARKET",
                    trigger_price=targets.take_profit,
                    qty=qty
                )
                log.info(f"[{self.symbol}] TP algo order placed: ID={self.tp_algo_id}")

                self.entry_price = targets.entry_price
                self.current_sl = targets.stop_loss
                self.current_qty = qty
                self.current_side = side
                self.breakeven_locked = False

                self.in_trade = True
                self.cooldown = self.config.cooldown_candles

            except Exception as e:
                log.error(f"[{self.symbol}] TRADE ERROR: {e}")
                self.cancel_all_algo_orders()

    def process_candle(
        self,
        open_p: float,
        high: float,
        low: float,
        close: float,
        volume: float,
        timestamp: Optional[int] = None
    ) -> None:
        """Alias for on_kline to support unified testing and simulation interfaces."""
        self.on_kline(open_p=open_p, high=high, low=low, close=close, volume=volume)

    def on_kline(self, open_p: float, high: float, low: float, close: float, volume: float) -> None:
        """Handles a newly closed candle."""
        vals = self.indicators.update(
            close=close, volume=volume, high=high, low=low, open_price=open_p
        )

        vwap_str = f"{vals.vwap:.2f}" if vals.vwap else "NA"
        rsi_str = f"{vals.rsi:.1f}" if vals.rsi else "NA"
        adx_str = f"{vals.adx:.1f}" if vals.adx else "NA"
        lower_b_str = f"{vals.lower_band:.2f}" if vals.lower_band else "NA"
        upper_b_str = f"{vals.upper_band:.2f}" if vals.upper_band else "NA"

        regime = self.strategy.detect_regime(vals) if hasattr(self.strategy, "detect_regime") else "NEUTRAL"
        regime_str = regime.value if hasattr(regime, "value") else str(regime)

        signal = self.strategy.evaluate_signal(
            close=close, indicators=vals, open_price=open_p, high=high, low=low, volume=volume
        )

        pred = getattr(self.strategy, "last_prediction", None)
        ml_str = f"P_L={pred.p_long*100:.1f}% P_S={pred.p_short*100:.1f}%" if pred else "P_L=NA P_S=NA"
        atr_pct_str = f"{(vals.atr/close)*100:.2f}%" if (vals.atr and close > 0) else "NA"

        log.info(
            f"[{self.symbol}] CLOSE={close:.2f} | STATE={regime_str} | {ml_str} | "
            f"ATR%={atr_pct_str} | RSI={rsi_str} | ADX={adx_str} | IN_TRADE={self.in_trade}"
        )

        if signal:
            active_regime = getattr(self.strategy, "last_active_regime", regime)
            act_reg_str = active_regime.value if hasattr(active_regime, "value") else str(active_regime)
            log.info(f"[{self.symbol}] *** TRIGGER {signal} SIGNAL (State: {act_reg_str}) ***")
            self.place_trade(side=signal, price=close, vwap_target=vals.vwap)

        with self._trade_lock:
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

                open_p = float(k["o"])
                high = float(k["h"])
                low = float(k["l"])
                close = float(k["c"])
                volume = float(k["v"])

                self.on_kline(open_p=open_p, high=high, low=low, close=close, volume=volume)

        except Exception as e:
            log.error(f"[{self.symbol}] WS parse error: {e}")

    def start(self) -> None:
        """Starts the autonomous trading loop (alias for run)."""
        self.run()

    def run(self) -> None:
        """Main execution loop."""
        log.info(f"[{self.symbol}] Initializing leverage to {self.config.leverage}x...")
        self.exchange.set_leverage(symbol=self.symbol, leverage=self.config.leverage)
        self.preload_data()

        monitor_thread = threading.Thread(
            target=self.position_monitor,
            name=f"monitor-{self.symbol}",
            daemon=True
        )
        monitor_thread.start()

        rr_str = f"{self.config.tp_pct_min / self.config.sl_pct:.1f}:1 R:R" if self.config.sl_pct else "NA"
        strat_mode = getattr(self.config, "strategy_mode", "ml_alpha").upper()
        log.info(
            f"[{self.symbol}] BOT STARTED | Strategy={strat_mode} (ML-Native Direct Alpha) | "
            f"SL={self.config.sl_pct*100:.1f}% | TP={self.config.tp_pct_min*100:.1f}% ({rr_str}) | "
            f"BreakEven Lock=+{self.config.breakeven_trigger_pct*100:.1f}% profit"
        )

        if self.config.data_feed == "rest":
            log.info(f"[{self.symbol}] Data Feed Mode: REST Polling (evaluating candles every 5s, zero WebSocket disconnects)")
            self.run_rest_polling(fallback_duration_sec=999999999)
            return

        stream_name = f"{self.symbol.lower()}@kline_{self.config.interval}"
        ws_url = f"{self.config.ws_base_url}/{stream_name}"

        consecutive_ws_failures = 0
        max_ws_failures = 3

        while not self.stop_event.is_set():
            # If WebSocket fails repeatedly (e.g. on restricted EC2 instances or proxies without WS upgrade),
            # gracefully fall back to REST Polling Mode so trading continues 100% uninterrupted
            if consecutive_ws_failures >= max_ws_failures:
                log.warning(
                    f"[{self.symbol}] WebSocket disconnected {consecutive_ws_failures} times in a row. "
                    f"Switching to resilient REST Polling Mode (evaluating candles every 5s)..."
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

                # Configure keepalive ping/pong and optional proxy
                run_kwargs = {
                    "ping_interval": 20,
                    "ping_timeout": 10,
                }
                if self.config.proxy:
                    parsed = urlparse(self.config.proxy)
                    if parsed.hostname:
                        run_kwargs["http_proxy_host"] = parsed.hostname
                        run_kwargs["http_proxy_port"] = parsed.port or 8080
                        if parsed.username:
                            run_kwargs["http_proxy_auth"] = (parsed.username, parsed.password or "")

                wst = threading.Thread(
                    target=lambda: self._ws.run_forever(**run_kwargs),
                    name=f"ws-{self.symbol}",
                    daemon=True
                )
                wst.start()
                self.last_candle_time = time.time()

                while not self.stop_event.is_set():
                    time.sleep(2)
                    if ws_closed_event.is_set() or not wst.is_alive():
                        log.info(f"[{self.symbol}] WebSocket disconnected — reconnecting immediately...")
                        break
                    elapsed = time.time() - self.last_candle_time
                    if elapsed > self.config.watchdog_timeout_sec:
                        log.warning(
                            f"[{self.symbol}] Watchdog: No candle data received in {int(elapsed)}s — reconnecting..."
                        )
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

            # Check if this connection was dropped prematurely (< 10 seconds without messages)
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
        """
        Resilient REST Polling Fallback.
        Polls Binance REST API for candles when WebSocket is blocked by firewalls or cloud providers.
        Ensures 100% uninterrupted trade execution.
        """
        start_time = time.time()
        last_processed_ts = 0
        log.info(f"[{self.symbol}] REST Polling Fallback active (checking every 5 seconds)...")

        while not self.stop_event.is_set():
            if time.time() - start_time >= fallback_duration_sec:
                log.info(f"[{self.symbol}] REST Polling fallback period elapsed. Retrying WebSocket stream...")
                break

            try:
                klines = self.exchange.fetch_klines(
                    symbol=self.symbol,
                    interval=self.config.interval,
                    limit=3
                )
                if klines and len(klines) >= 2:
                    # klines[-2] is the most recently closed candle
                    closed_k = klines[-2]
                    candle_ts = int(closed_k[0])

                    if candle_ts > last_processed_ts:
                        last_processed_ts = candle_ts
                        open_p = float(closed_k[1])
                        high = float(closed_k[2])
                        low = float(closed_k[3])
                        close = float(closed_k[4])
                        vol = float(closed_k[5])
                        self.on_kline(open_p=open_p, high=high, low=low, close=close, volume=vol)

            except Exception as e:
                log.warning(f"[{self.symbol}] REST Polling error: {e}")

            self.stop_event.wait(5.0)

    def stop(self) -> None:
        """Signals graceful shutdown."""
        log.info(f"[{self.symbol}] Stopping bot...")
        self.stop_event.set()
        if self._ws:
            try:
                self._ws.close()
            except Exception:
                pass
