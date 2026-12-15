"""
Binance Futures Exchange interaction module.
Handles REST communication, symbol precision, account balances, position queries,
and signed conditional Algo Orders (/fapi/v1/algoOrder).
"""

import time
import hmac
import hashlib
import logging
import threading
from decimal import Decimal, ROUND_DOWN
from typing import Dict, Any, Optional, List, Tuple
from urllib.parse import urlencode

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from binance.client import Client

log = logging.getLogger("ProBot")


class BinanceExchange:
    """
    Unified client for Binance USDT-M Futures.
    Provides cached symbol filters, account queries, and signed algo orders.
    """

    def __init__(
        self,
        api_key: str,
        api_secret: str,
        base_url: str = "https://fapi.binance.com",
        testnet: bool = False,
        proxy: Optional[str] = None,
        paper_mode: bool = False,
        sim_balance: float = 5.0,
    ):
        self.api_key = api_key
        self.api_secret = api_secret
        self.base_url = base_url.rstrip("/")
        self.testnet = testnet
        self.proxy = proxy
        self._paper_mode = False

        # Initialize python-binance Client (used for public market data in paper mode; private+public in live/testnet)
        client_kwargs = {
            "api_key": self.api_key or "",
            "api_secret": self.api_secret or "",
            "testnet": self.testnet,
            "ping": False
        }
        if self.proxy:
            client_kwargs["requests_params"] = {
                "proxies": {
                    "http": self.proxy,
                    "https": self.proxy
                }
            }

        self.client = Client(**client_kwargs)
        if self.testnet:
            self.client.FUTURES_URL = f"{self.base_url}/fapi"

        # Shared HTTP session for custom REST requests (algoOrder)
        self.session = requests.Session()
        if self.proxy:
            self.session.proxies = {
                "http": self.proxy,
                "https": self.proxy
            }
        retry_strategy = Retry(
            total=3,
            backoff_factor=0.5,
            status_forcelist=[429, 500, 502, 503, 504],
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        self.session.mount("https://", adapter)
        self.session.mount("http://", adapter)

        # Cached symbol filters: {symbol: {"step": float, "tick": float, "min_notional": float}}
        self._symbol_filters: Dict[str, Dict[str, float]] = {}
        if paper_mode:
            self.enable_paper_mode(sim_balance=sim_balance)

    def _init_paper_state(self, sim_balance: float = 5.0) -> None:
        if not hasattr(self, "_paper_lock"):
            self._paper_lock = threading.RLock()
        if not hasattr(self, "_symbol_filters"):
            self._symbol_filters = {}
        self._paper_mode = True
        self._paper_balance: float = float(sim_balance)
        self._paper_positions: Dict[str, Dict[str, float]] = {}
        self._paper_leverage: Dict[str, int] = {}
        self._paper_orders: Dict[str, Dict[str, Any]] = {}
        self._paper_algo_orders: Dict[str, Dict[str, Any]] = {}
        self._paper_books: Dict[str, Tuple[float, float]] = {}
        self._paper_last_prices: Dict[str, float] = {}
        self._paper_order_seq: int = 0

    def enable_paper_mode(self, sim_balance: float = 5.0) -> None:
        """Enables pure in-memory execution/account simulation while keeping public market data real."""
        if getattr(self, "_paper_mode", False) and hasattr(self, "_paper_lock"):
            return
        self._init_paper_state(sim_balance=sim_balance)

    def _next_paper_id(self, prefix: str = "paper") -> str:
        self._paper_order_seq += 1
        return f"{prefix}-{int(time.time() * 1000)}-{self._paper_order_seq}"

    def on_paper_book_update(
        self, symbol: str, best_bid: float, best_ask: float, timestamp_ms: Optional[int] = None
    ) -> None:
        if not getattr(self, "_paper_mode", False):
            return
        sym = symbol.upper()
        with self._paper_lock:
            self._paper_books[sym] = (float(best_bid or 0.0), float(best_ask or 0.0))
            if best_bid and best_ask:
                self._paper_last_prices[sym] = 0.5 * (float(best_bid) + float(best_ask))

    def on_paper_market_trade(
        self, symbol: str, price: float, timestamp_ms: Optional[int] = None
    ) -> None:
        """Processes a real market trade for in-memory paper GTX fills and conditional brackets."""
        if not getattr(self, "_paper_mode", False):
            return
        sym = symbol.upper()
        trade_p = float(price)
        ts_ms = int(timestamp_ms) if timestamp_ms is not None else int(time.time() * 1000)
        with self._paper_lock:
            self._paper_last_prices[sym] = trade_p
            # 1. Post-only limit orders fill ONLY if market trades strictly through limit price
            for oid, ord_info in list(self._paper_orders.items()):
                if ord_info.get("symbol") != sym or ord_info.get("status") != "NEW":
                    continue
                side = ord_info["side"]
                limit_p = float(ord_info["price"])
                qty = float(ord_info["origQty"])
                reduce_only = bool(ord_info.get("reduceOnly", False))
                crossed_through = (trade_p < limit_p) if side == "BUY" else (trade_p > limit_p)
                if crossed_through:
                    filled = self._apply_paper_fill(
                        symbol=sym,
                        side=side,
                        qty=qty,
                        fill_price=limit_p,
                        fee_rate=0.0002,
                        reduce_only=reduce_only,
                    )
                    if filled > 0:
                        ord_info["status"] = "FILLED"
                        ord_info["executedQty"] = str(filled)
                        ord_info["avgPrice"] = str(limit_p)
                        ord_info["updateTime"] = ts_ms

            # 2. Check open simulated conditional SL/TP brackets
            pos = self._paper_positions.get(sym)
            if pos and pos.get("qty", 0.0) != 0.0:
                pos_qty = float(pos["qty"])
                triggered_algo = None
                for algo_id, algo in list(self._paper_algo_orders.items()):
                    if algo.get("symbol") != sym:
                        continue
                    trig = float(algo["triggerPrice"])
                    otype = algo["orderType"]
                    close_side = algo["side"]
                    if close_side == "SELL":  # Closing LONG
                        hit = (otype == "STOP_MARKET" and trade_p <= trig) or (
                            otype == "TAKE_PROFIT_MARKET" and trade_p >= trig
                        )
                    else:  # Closing SHORT
                        hit = (otype == "STOP_MARKET" and trade_p >= trig) or (
                            otype == "TAKE_PROFIT_MARKET" and trade_p <= trig
                        )
                    if hit:
                        triggered_algo = (algo_id, close_side, min(abs(pos_qty), float(algo["qty"])), trade_p)
                        break
                if triggered_algo is not None:
                    _, c_side, c_qty, c_p = triggered_algo
                    self._apply_paper_fill(
                        symbol=sym, side=c_side, qty=c_qty, fill_price=c_p, fee_rate=0.0005, reduce_only=True
                    )
                    for aid in [k for k, v in self._paper_algo_orders.items() if v.get("symbol") == sym]:
                        self._paper_algo_orders.pop(aid, None)

    def _apply_paper_fill(
        self,
        symbol: str,
        side: str,
        qty: float,
        fill_price: float,
        fee_rate: float = 0.0005,
        reduce_only: bool = False,
    ) -> float:
        sym = symbol.upper()
        signed_delta = float(qty) if side.upper() == "BUY" else -float(qty)
        pos = self._paper_positions.get(sym, {"qty": 0.0, "entry_price": 0.0})
        cur_q = float(pos["qty"])
        cur_entry = float(pos["entry_price"])

        if reduce_only:
            if cur_q == 0.0 or (cur_q > 0 and signed_delta > 0) or (cur_q < 0 and signed_delta < 0):
                return 0.0
            close_q = min(abs(cur_q), abs(signed_delta))
            signed_delta = -close_q if cur_q > 0 else close_q

        eff_qty = abs(signed_delta)
        if eff_qty <= 0.0:
            return 0.0

        fee = eff_qty * float(fill_price) * fee_rate
        realized = 0.0
        if cur_q == 0.0 or (cur_q > 0 and signed_delta > 0) or (cur_q < 0 and signed_delta < 0):
            new_q = cur_q + signed_delta
            new_entry = (
                (abs(cur_q) * cur_entry + eff_qty * float(fill_price)) / abs(new_q)
                if abs(new_q) > 0
                else 0.0
            )
        else:
            closed_q = min(abs(cur_q), eff_qty)
            if cur_q > 0:
                realized = (float(fill_price) - cur_entry) * closed_q
            else:
                realized = (cur_entry - float(fill_price)) * closed_q
            new_q = cur_q + signed_delta
            if abs(new_q) < 1e-12:
                new_q = 0.0
                new_entry = 0.0
            elif (cur_q > 0 and new_q > 0) or (cur_q < 0 and new_q < 0):
                new_entry = cur_entry
            else:
                new_entry = float(fill_price)

        self._paper_balance = max(0.0, self._paper_balance + realized - fee)
        if abs(new_q) < 1e-12:
            self._paper_positions.pop(sym, None)
        else:
            self._paper_positions[sym] = {"qty": new_q, "entry_price": new_entry}
        return eff_qty

    def get_symbol_filters(self, symbol: str) -> Dict[str, float]:
        """
        Retrieves stepSize, tickSize, and minNotional for a symbol.
        Caches exchange info to prevent redundant network calls.
        """
        if symbol in self._symbol_filters:
            return self._symbol_filters[symbol]

        log.info(f"Loading exchange filters for {symbol}...")
        info = self.client.futures_exchange_info()
        for s in info.get("symbols", []):
            sym = s["symbol"]
            step = 0.001
            tick = 0.01
            min_notional = 5.0

            for f in s.get("filters", []):
                if f["filterType"] == "LOT_SIZE":
                    step = float(f["stepSize"])
                elif f["filterType"] == "PRICE_FILTER":
                    tick = float(f["tickSize"])
                elif f["filterType"] == "MIN_NOTIONAL":
                    min_notional = float(f.get("notional", 5.0))

            self._symbol_filters[sym] = {
                "step": step,
                "tick": tick,
                "min_notional": min_notional,
            }

        if symbol not in self._symbol_filters:
            log.warning(f"Symbol {symbol} not found in exchange info, using default precision")
            self._symbol_filters[symbol] = {"step": 0.001, "tick": 0.01, "min_notional": 5.0}

        return self._symbol_filters[symbol]

    def round_qty(self, symbol: str, qty: float) -> float:
        """Rounds quantity down to the symbol's step size."""
        step = self.get_symbol_filters(symbol)["step"]
        return float(Decimal(str(qty)).quantize(Decimal(str(step)), rounding=ROUND_DOWN))

    def round_price(self, symbol: str, price: float) -> float:
        """Rounds price down to the symbol's tick size."""
        tick = self.get_symbol_filters(symbol)["tick"]
        return float(Decimal(str(price)).quantize(Decimal(str(tick)), rounding=ROUND_DOWN))

    def set_leverage(self, symbol: str, leverage: int) -> Dict[str, Any]:
        """Sets the account leverage for the given symbol."""
        if getattr(self, "_paper_mode", False) is True:
            sym = symbol.upper()
            with self._paper_lock:
                self._paper_leverage[sym] = int(leverage)
            return {"symbol": sym, "leverage": int(leverage)}
        try:
            return self.client.futures_change_leverage(symbol=symbol, leverage=leverage)
        except Exception as e:
            log.error(f"[{symbol}] Failed to set leverage to {leverage}x: {e}")
            raise

    @staticmethod
    def _extract_asset_entry(acc: Dict[str, Any], quote_asset: str = "USDT") -> Optional[Dict[str, Any]]:
        for item in acc.get("assets", []) or []:
            if str(item.get("asset", "")).upper() == quote_asset.upper():
                return item
        return None

    def get_balance(self, quote_asset: str = "USDT") -> float:
        """
        Returns free available quote-asset (USDT) margin balance.
        Reads the exact USDT row in Single-Asset Mode so non-USDT balances
        do not inflate ETHUSDT sizing and cause -2019 Margin is insufficient.
        """
        if getattr(self, "_paper_mode", False) is True:
            with self._paper_lock:
                equity = self.get_equity(quote_asset)
                locked = 0.0
                for sym, pos in self._paper_positions.items():
                    q = abs(float(pos.get("qty", 0.0)))
                    ep = float(pos.get("entry_price", 0.0))
                    lev = max(1, int(self._paper_leverage.get(sym, 5)))
                    locked += (q * ep) / lev
                return max(0.0, equity - locked)
        try:
            acc = self.client.futures_account()
            multi = bool(acc.get("multiAssetsMargin", False))
            usdt_row = self._extract_asset_entry(acc, quote_asset)
            if usdt_row is not None and not multi:
                return float(usdt_row.get("availableBalance", 0.0))
            return float(acc.get("availableBalance", 0.0))
        except Exception as e:
            log.error(f"Failed to fetch available balance: {e}")
            return 0.0

    def get_equity(self, quote_asset: str = "USDT") -> float:
        """
        Returns futures account equity (marginBalance = wallet + unrealized PnL)
        in quote asset (Single-Asset Mode) or totalMarginBalance (Multi-Assets Mode).
        """
        if getattr(self, "_paper_mode", False) is True:
            with self._paper_lock:
                unr = 0.0
                for sym, pos in self._paper_positions.items():
                    q = float(pos.get("qty", 0.0))
                    ep = float(pos.get("entry_price", 0.0))
                    mark = float(self._paper_last_prices.get(sym, ep))
                    if q != 0.0 and ep > 0.0 and mark > 0.0:
                        unr += (mark - ep) * q
                return max(0.0, self._paper_balance + unr)
        try:
            acc = self.client.futures_account()
            multi = bool(acc.get("multiAssetsMargin", False))
            usdt_row = self._extract_asset_entry(acc, quote_asset)
            if usdt_row is not None and not multi:
                for key in ("marginBalance", "walletBalance", "availableBalance"):
                    val = usdt_row.get(key)
                    if val is not None and float(val) > 0:
                        return float(val)
                return 0.0
            for key in ("totalMarginBalance", "totalWalletBalance", "availableBalance"):
                val = acc.get(key)
                if val is not None and float(val) > 0:
                    return float(val)
            return 0.0
        except Exception as e:
            log.error(f"Failed to fetch account equity: {e}")
            return 0.0

    def get_position(self, symbol: str) -> Optional[float]:
        """
        Returns active position amount for the symbol.
        Positive = Long, Negative = Short, 0.0 = Flat, None = API/Network Error.
        """
        if getattr(self, "_paper_mode", False) is True:
            with self._paper_lock:
                pos = self._paper_positions.get(symbol.upper())
                return float(pos["qty"]) if pos else 0.0
        try:
            positions = self.client.futures_position_information(symbol=symbol)
            for p in positions:
                amt = float(p.get("positionAmt", 0.0))
                if amt != 0:
                    return amt
            return 0.0
        except Exception as e:
            log.warning(f"[{symbol}] get_position error: {e}")
            return None

    def get_position_entry(self, symbol: str) -> Optional[float]:
        """Returns average entry price for the active position, or None if flat."""
        if getattr(self, "_paper_mode", False) is True:
            with self._paper_lock:
                pos = self._paper_positions.get(symbol.upper())
                if pos and float(pos.get("qty", 0.0)) != 0.0:
                    return float(pos["entry_price"])
                return None
        try:
            positions = self.client.futures_position_information(symbol=symbol)
            for p in positions:
                amt = float(p.get("positionAmt", 0.0))
                if amt != 0:
                    return float(p.get("entryPrice", 0.0))
        except Exception as e:
            log.warning(f"[{symbol}] get_position_entry error: {e}")
        return None

    def get_price(self, symbol: str) -> Optional[float]:
        """Returns current market price for the symbol."""
        try:
            ticker = self.client.futures_symbol_ticker(symbol=symbol)
            return float(ticker.get("price", 0.0))
        except Exception as e:
            log.warning(f"[{symbol}] get_price error: {e}")
            return None

    def get_server_time(self) -> Optional[int]:
        """Returns Binance Futures server epoch time in ms (public endpoint)."""
        try:
            res = self.client.futures_time()
            if isinstance(res, dict) and res.get("serverTime") is not None:
                return int(res["serverTime"])
        except Exception as e:
            log.warning(f"get_server_time error: {e}")
        return None

    def get_position_mode(self) -> Optional[Dict[str, Any]]:
        """Returns {'dualSidePosition': bool} for One-Way (False) vs Hedge Mode (True)."""
        if getattr(self, "_paper_mode", False) is True:
            return {"dualSidePosition": False}
        try:
            res = self.client.futures_get_position_mode()
            return res if isinstance(res, dict) else None
        except Exception as e:
            log.warning(f"get_position_mode error: {e}")
            return None

    def get_margin_mode(self, symbol: str) -> str:
        """Returns combined symbol marginType + account Single/Multi-Assets mode string."""
        if getattr(self, "_paper_mode", False) is True:
            return "CROSS / SINGLE_ASSET (PAPER)"
        margin_type = "UNKNOWN"
        asset_mode = "UNKNOWN"
        try:
            positions = self.client.futures_position_information(symbol=symbol)
            for p in positions or []:
                mt = p.get("marginType")
                if mt:
                    margin_type = str(mt).upper()
                    break
        except Exception as e:
            log.warning(f"[{symbol}] get_margin_mode position error: {e}")
        try:
            acc = self.client.futures_account()
            if isinstance(acc, dict) and "multiAssetsMargin" in acc:
                asset_mode = "MULTI_ASSET" if bool(acc.get("multiAssetsMargin")) else "SINGLE_ASSET"
        except Exception as e:
            log.warning(f"[{symbol}] get_margin_mode account error: {e}")
        return f"{margin_type} / {asset_mode}"

    def fetch_klines(self, symbol: str, interval: str, limit: int = 288) -> List[List]:
        """Fetches historical klines for indicator preloading."""
        return self.client.futures_klines(symbol=symbol, interval=interval, limit=limit)

    def fetch_order_book(self, symbol: str, limit: int = 1000) -> Dict[str, Any]:
        """Fetches REST L2 order book snapshot for sequence-validated local book sync."""
        return self.client.futures_order_book(symbol=symbol, limit=limit)

    def create_market_order(self, symbol: str, side: str, qty: float, reduce_only: bool = False) -> Dict[str, Any]:
        """Executes a market order (entry or reduce-only exit)."""
        if getattr(self, "_paper_mode", False) is True:
            sym = symbol.upper()
            side_u = side.upper()
            best_bid, best_ask = self._paper_books.get(sym, (0.0, 0.0))
            fill_p = best_ask if side_u == "BUY" else best_bid
            if fill_p <= 0.0:
                fill_p = float(self._paper_last_prices.get(sym, 0.0))
            if fill_p <= 0.0:
                fill_p = float(self.get_price(sym) or 0.0)
            if fill_p <= 0.0:
                raise RuntimeError(f"Paper market order failed: missing market price for {sym}")
            with self._paper_lock:
                filled_q = self._apply_paper_fill(
                    symbol=sym, side=side_u, qty=qty, fill_price=fill_p, fee_rate=0.0005, reduce_only=reduce_only
                )
                if reduce_only and filled_q <= 0.0:
                    raise RuntimeError("APIError(code=-2022): ReduceOnly Order is rejected.")
                oid = self._next_paper_id("pmkt")
                ts_ms = int(time.time() * 1000)
                rec = {
                    "orderId": oid,
                    "symbol": sym,
                    "side": side_u,
                    "type": "MARKET",
                    "status": "FILLED",
                    "origQty": str(qty),
                    "executedQty": str(filled_q),
                    "avgPrice": str(fill_p),
                    "updateTime": ts_ms,
                }
                self._paper_orders[oid] = rec
                return dict(rec)
        kwargs: Dict[str, Any] = {
            "symbol": symbol,
            "side": side,
            "type": "MARKET",
            "quantity": qty,
            "newOrderRespType": "RESULT",
        }
        if reduce_only:
            kwargs["reduceOnly"] = True
        return self.client.futures_create_order(**kwargs)

    def create_limit_order(
        self,
        symbol: str,
        side: str,
        qty: float,
        price: float,
        time_in_force: str = "GTX",
        reduce_only: bool = False,
    ) -> Dict[str, Any]:
        """Executes a LIMIT order (default Post-Only GTX maker) on Binance USDT-M Futures."""
        rounded_p = self.round_price(symbol, price)
        if getattr(self, "_paper_mode", False) is True:
            sym = symbol.upper()
            side_u = side.upper()
            tif_u = time_in_force.upper()
            with self._paper_lock:
                oid = self._next_paper_id("pgtx")
                best_bid, best_ask = self._paper_books.get(sym, (0.0, 0.0))
                ts_ms = int(time.time() * 1000)
                crossed = (
                    tif_u == "GTX"
                    and (
                        (side_u == "BUY" and best_ask > 0.0 and rounded_p >= best_ask)
                        or (side_u == "SELL" and best_bid > 0.0 and rounded_p <= best_bid)
                    )
                )
                rec = {
                    "orderId": oid,
                    "symbol": sym,
                    "side": side_u,
                    "type": "LIMIT",
                    "timeInForce": tif_u,
                    "price": str(rounded_p),
                    "origQty": str(qty),
                    "executedQty": "0",
                    "avgPrice": "0",
                    "reduceOnly": bool(reduce_only),
                    "status": "EXPIRED" if crossed else "NEW",
                    "updateTime": ts_ms,
                }
                self._paper_orders[oid] = rec
                return dict(rec)
        kwargs: Dict[str, Any] = {
            "symbol": symbol,
            "side": side,
            "type": "LIMIT",
            "timeInForce": time_in_force,
            "quantity": qty,
            "price": str(rounded_p),
        }
        if reduce_only:
            kwargs["reduceOnly"] = True
        return self.client.futures_create_order(**kwargs)

    def get_order_status(self, symbol: str, order_id: str) -> Dict[str, Any]:
        """Fetches standard order state (NEW, PARTIALLY_FILLED, FILLED, CANCELED, EXPIRED)."""
        if getattr(self, "_paper_mode", False) is True:
            with self._paper_lock:
                rec = self._paper_orders.get(str(order_id))
                if rec is None:
                    raise RuntimeError("APIError(code=-2013): Order does not exist.")
                return dict(rec)
        return self.client.futures_get_order(symbol=symbol, orderId=int(order_id))

    def cancel_order(self, symbol: str, order_id: str) -> Optional[Dict[str, Any]]:
        """Cancels a standard open order by ID."""
        if getattr(self, "_paper_mode", False) is True:
            with self._paper_lock:
                rec = self._paper_orders.get(str(order_id))
                if rec is None or rec.get("status") in ("FILLED", "CANCELED", "EXPIRED"):
                    return None
                rec["status"] = "CANCELED"
                rec["updateTime"] = int(time.time() * 1000)
                return dict(rec)
        try:
            return self.client.futures_cancel_order(symbol=symbol, orderId=int(order_id))
        except Exception as e:
            log.warning(f"[{symbol}] Cancel standard order {order_id} error: {e}")
            return None

    def get_open_orders(self, symbol: str) -> List[Dict[str, Any]]:
        """Fetches all open standard orders for REST reconciliation."""
        if getattr(self, "_paper_mode", False) is True:
            sym = symbol.upper()
            with self._paper_lock:
                return [
                    dict(o) for o in self._paper_orders.values()
                    if o.get("symbol") == sym and o.get("status") in ("NEW", "PARTIALLY_FILLED")
                ]
        try:
            return self.client.futures_get_open_orders(symbol=symbol)
        except Exception as e:
            log.warning(f"[{symbol}] get_open_orders error: {e}")
            return []

    # ==========================================
    # Binance Futures Algo Order API (/fapi/v1/algoOrder)
    # ==========================================
    def _sign_request(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Appends timestamp and HMAC-SHA256 signature to query parameters."""
        signed_params = dict(params)
        signed_params["timestamp"] = int(time.time() * 1000)
        query_string = urlencode(signed_params)
        signature = hmac.new(
            self.api_secret.encode("utf-8"),
            query_string.encode("utf-8"),
            hashlib.sha256
        ).hexdigest()
        signed_params["signature"] = signature
        return signed_params

    def place_algo_order(
        self,
        symbol: str,
        side: str,
        order_type: str,
        trigger_price: float,
        qty: float
    ) -> str:
        """
        Places a conditional algo order (e.g., STOP_MARKET, TAKE_PROFIT_MARKET).
        Returns the algoId as a string.
        """
        if getattr(self, "_paper_mode", False) is True:
            sym = symbol.upper()
            with self._paper_lock:
                aid = self._next_paper_id("palgo")
                self._paper_algo_orders[aid] = {
                    "algoId": aid,
                    "symbol": sym,
                    "side": side.upper(),
                    "orderType": order_type.upper(),
                    "triggerPrice": float(trigger_price),
                    "qty": float(qty),
                }
                return aid
        rounded_trigger = self.round_price(symbol, trigger_price) if hasattr(self, "filters_cache") and symbol in self.filters_cache else trigger_price
        params = {
            "symbol": symbol,
            "side": side,
            "type": order_type,
            "algoType": "CONDITIONAL",
            "quantity": str(qty),
            "triggerPrice": str(rounded_trigger),
            "workingType": "CONTRACT_PRICE",
            "reduceOnly": "true",
            "timeInForce": "GTC",
        }
        signed_params = self._sign_request(params)
        url = f"{self.base_url}/fapi/v1/algoOrder"
        headers = {"X-MBX-APIKEY": self.api_key}

        resp = self.session.post(url, headers=headers, params=signed_params, timeout=10)
        data = resp.json()

        if resp.status_code != 200 or "algoId" not in data:
            raise RuntimeError(f"Algo order failed [{resp.status_code}]: {data}")

        return str(data["algoId"])

    def cancel_algo_order(self, symbol: str, algo_id: str) -> Optional[Dict[str, Any]]:
        """Cancels a specific conditional algo order by ID."""
        if getattr(self, "_paper_mode", False) is True:
            with self._paper_lock:
                removed = self._paper_algo_orders.pop(str(algo_id), None)
            return {"algoId": algo_id, "algoStatus": "CANCELED" if removed else "NOT_FOUND"}
        try:
            params = {"symbol": symbol, "algoId": algo_id}
            signed_params = self._sign_request(params)
            url = f"{self.base_url}/fapi/v1/algoOrder"
            headers = {"X-MBX-APIKEY": self.api_key}

            resp = self.session.delete(url, headers=headers, params=signed_params, timeout=10)
            data = resp.json()
            log.info(f"[{symbol}] Cancelled algo order {algo_id}: {data.get('algoStatus', data)}")
            return data
        except Exception as e:
            log.warning(f"[{symbol}] Cancel algo order {algo_id} error: {e}")
            return None

    def cancel_all_algo_orders(self, symbol: str, algo_ids: Optional[List[Optional[str]]] = None) -> None:
        """
        Cancels all open algo and regular orders for the symbol.
        Wipes out any remaining TP or SL orders when a trade closes.
        """
        if getattr(self, "_paper_mode", False) is True:
            sym = symbol.upper()
            with self._paper_lock:
                for aid in [k for k, v in self._paper_algo_orders.items() if v.get("symbol") == sym]:
                    self._paper_algo_orders.pop(aid, None)
                for oid, o in self._paper_orders.items():
                    if o.get("symbol") == sym and o.get("status") in ("NEW", "PARTIALLY_FILLED"):
                        o["status"] = "CANCELED"
            return
        # 1. Cancel known specific algo order IDs
        if algo_ids:
            for algo_id in algo_ids:
                if algo_id:
                    self.cancel_algo_order(symbol, algo_id)

        # 2. Bulk cancel all open conditional algo orders (/fapi/v1/algoOpenOrders)
        try:
            params = {"symbol": symbol}
            signed_params = self._sign_request(params)
            url = f"{self.base_url}/fapi/v1/algoOpenOrders"
            headers = {"X-MBX-APIKEY": self.api_key}
            resp = self.session.delete(url, headers=headers, params=signed_params, timeout=10)
            log.info(f"[{symbol}] Bulk cancelled open algo orders: {resp.status_code}")
        except Exception as e:
            log.debug(f"[{symbol}] Bulk cancel algo orders notice: {e}")

        # 3. Bulk cancel any standard open orders on this symbol
        try:
            self.client.futures_cancel_all_open_orders(symbol=symbol)
            log.info(f"[{symbol}] Bulk cancelled standard open orders")
        except Exception as e:
            log.debug(f"[{symbol}] Bulk cancel standard orders notice: {e}")

    cancel_all_open_orders = cancel_all_algo_orders
