"""
Exchange Connectivity Layer — Binance Futures Combined WebSocket Multiplexer.
Streams individual @aggTrade ticks, @depth@100ms order book diffs, and 1m/5m/15m klines
with automatic reconnect, proxy support, and heartbeat watchdog.
"""

import json
import time
import logging
import threading
from typing import Callable, Dict, Any, Optional, Tuple
from urllib.parse import urlparse

import websocket as ws_client

log = logging.getLogger("Sikander.Connectivity")


class BinanceWebSocketClient:
    """Thread-safe multiplexed WebSocket subscriber for Binance USDT-M Futures."""

    def __init__(
        self,
        symbol: str,
        ws_base_url: str = "wss://fstream.binance.com",
        depth_speed: str = "100ms",
        intervals: Tuple[str, ...] = ("1m", "5m", "15m"),
        proxy: str = "",
        on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
        on_reconnect: Optional[Callable[[], None]] = None,
    ):
        self.symbol = symbol.upper()
        self.ws_base_url = ws_base_url.rstrip("/")
        if self.ws_base_url.endswith("/ws"):
            self.ws_base_url = self.ws_base_url[:-3]
        self.depth_speed = depth_speed
        self.intervals = intervals
        self.proxy = proxy
        self.on_event = on_event
        self.on_reconnect = on_reconnect

        self.stop_event = threading.Event()
        self.last_message_ts: float = time.time()
        self._ws: Optional[ws_client.WebSocketApp] = None
        self.reconnect_count: int = 0

    def build_stream_url(self) -> str:
        sym = self.symbol.lower()
        # Binance USDT-M Futures delivers active real-time executions on @trade (@aggTrade is silent/deprecated on fstream)
        streams = [f"{sym}@depth@{self.depth_speed}", f"{sym}@trade"]
        for iv in self.intervals:
            streams.append(f"{sym}@kline_{iv}")
        return f"{self.ws_base_url}/stream?streams={'/'.join(streams)}"

    def _proxy_kwargs(self) -> Dict[str, Any]:
        if not self.proxy:
            return {}
        parsed = urlparse(self.proxy)
        if parsed.hostname and parsed.port:
            kw: Dict[str, Any] = {
                "http_proxy_host": parsed.hostname,
                "http_proxy_port": parsed.port,
                "proxy_type": parsed.scheme or "http",
            }
            if parsed.username and parsed.password:
                kw["http_proxy_auth"] = (parsed.username, parsed.password)
            return kw
        return {}

    def _handle_message(self, _ws: Any, raw_msg: str) -> None:
        self.last_message_ts = time.time()
        try:
            payload = json.loads(raw_msg)
            data = payload.get("data", payload) if isinstance(payload, dict) else None
            if isinstance(data, dict) and self.on_event is not None:
                self.on_event(data)
        except Exception as e:
            log.error(f"[{self.symbol}] WS decode error: {e}")

    def _handle_error(self, _ws: Any, err: Any) -> None:
        log.warning(f"[{self.symbol}] WS transport error: {err}")

    def _handle_close(self, _ws: Any, code: Any, reason: Any) -> None:
        log.warning(f"[{self.symbol}] WS closed (code={code}, reason={reason})")

    def _handle_open(self, _ws: Any) -> None:
        self.last_message_ts = time.time()
        log.info(f"[{self.symbol}] Multiplex WS connected: {self.build_stream_url()}")
        if self.on_reconnect is not None:
            try:
                self.on_reconnect()
            except Exception as e:
                log.error(f"[{self.symbol}] Reconnect snapshot sync error: {e}")

    def run_forever(self) -> None:
        backoff = 1.0
        while not self.stop_event.is_set():
            url = self.build_stream_url()
            self._ws = ws_client.WebSocketApp(
                url,
                on_open=self._handle_open,
                on_message=self._handle_message,
                on_error=self._handle_error,
                on_close=self._handle_close,
            )
            try:
                self._ws.run_forever(ping_interval=20, ping_timeout=10, **self._proxy_kwargs())
            except Exception as e:
                log.error(f"[{self.symbol}] WS loop exception: {e}")

            if self.stop_event.is_set():
                break
            self.reconnect_count += 1
            log.info(f"[{self.symbol}] Reconnecting WS in {backoff:.1f}s (attempt #{self.reconnect_count})...")
            self.stop_event.wait(backoff)
            backoff = min(backoff * 2.0, 15.0)

    def stop(self) -> None:
        self.stop_event.set()
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
