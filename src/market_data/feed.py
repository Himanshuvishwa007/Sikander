"""
Market Data Platform (Binance API Real-Time & Historical Ingestion).
Decouples historical kline preloading, candle parsing, indicator tracking,
and relational candle storage from signal generation and execution.
"""

import logging
from typing import Optional, Any, List, Tuple
from src.indicators import IndicatorTracker, IndicatorValues

log = logging.getLogger("Sikander.MarketData")


class MarketDataPlatform:
    """
    Real-time and historical market data ingestion layer backed by Binance Futures API.
    """

    def __init__(
        self,
        symbol: str,
        config: Any,
        exchange: Any,
        indicators: Optional[IndicatorTracker] = None,
        db: Optional[Any] = None,
    ):
        self.symbol = symbol.upper()
        self.config = config
        self.exchange = exchange
        self.db = db
        self.indicators = indicators or IndicatorTracker(
            vwap_period=config.vwap_period,
            band_multiplier=config.vwap_band_mult,
            rsi_period=config.rsi_period,
            adx_period=config.adx_period,
            ema_period=config.ema_slow_period,
            ema_fast_period=config.ema_fast_period,
            ema_macro_period=getattr(config, "ema_macro_period", 288),
            ema_slope_lookback=getattr(config, "ema_slope_lookback", 12),
        )
        self.last_candle_ts: int = 0

    def preload_history(self, limit: Optional[int] = None) -> IndicatorValues:
        """Fetches historical klines from Binance REST API and warms up strictly closed candles."""
        lookback = limit or self.config.vwap_period
        log.info(f"[{self.symbol}] [MarketData] Preloading {lookback} historical candles ({self.config.interval})...")
        klines = self.exchange.fetch_klines(
            symbol=self.symbol,
            interval=self.config.interval,
            limit=lookback + 1,
        )
        # Exclude the trailing currently-forming (unclosed) candle so indicators stay strictly causal
        closed_klines = klines[:-1] if klines and len(klines) > 1 else klines
        vals = self.indicators.warmup(closed_klines)
        if closed_klines:
            last_k = closed_klines[-1]
            if isinstance(last_k, (list, tuple)) and len(last_k) > 0:
                self.last_candle_ts = int(last_k[0])
        return vals

    def ingest_candle(
        self,
        open_p: float,
        high: float,
        low: float,
        close: float,
        volume: float,
        timestamp: Optional[int] = None,
        persist: bool = True,
    ) -> IndicatorValues:
        """Processes a single closed candle, updates indicators causally, and persists to storage."""
        if timestamp is not None:
            self.last_candle_ts = int(timestamp)

        vals = self.indicators.update(
            close=close,
            volume=volume,
            high=high,
            low=low,
            open_price=open_p,
        )
        if persist and self.db is not None:
            ts = int(timestamp) if timestamp is not None else self.indicators.candle_count
            self.db.record_candle(ts, self.symbol, open_p, high, low, close, volume)
        return vals

    def fetch_latest_closed_candle(self) -> Optional[Tuple[int, float, float, float, float, float]]:
        """Polls Binance REST API for the most recently closed candle."""
        klines = self.exchange.fetch_klines(
            symbol=self.symbol,
            interval=self.config.interval,
            limit=3,
        )
        if not klines or len(klines) < 2:
            return None
        closed_k = klines[-2]
        return (
            int(closed_k[0]),
            float(closed_k[1]),
            float(closed_k[2]),
            float(closed_k[3]),
            float(closed_k[4]),
            float(closed_k[5]),
        )
