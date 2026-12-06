"""
Live Binance USDT-M Futures L2 Order Book & Trade Tick Recorder.
Connects to multiplexed @depth@100ms, @aggTrade, and 1m/5m/15m klines, validates sequence
continuity via MarketDataEngine, and persists normalized events into SQLite for
LightGBM training, calibration, and event-driven replay backtesting.
"""

import os
import sys
import time
import signal
import argparse
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import get_config
from src.exchange import BinanceExchange
from src.connectivity.ws_client import BinanceWebSocketClient
from src.market_data.feed import MarketDataEngine
from src.market_data.orderbook import DepthUpdateEvent, BookSnapshotEvent, TradeEvent, CandleEvent
from src.microstructure.features import MicrostructureEngine
from src.storage.database import TradingDatabase

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("TickRecorder")


def main():
    parser = argparse.ArgumentParser(description="Record live L2 Order Book & Trade ticks to SQLite")
    parser.add_argument("--symbol", type=str, default="ETHUSDT")
    parser.add_argument("--db", type=str, default="data/sikander_ticks.db")
    parser.add_argument("--duration-sec", type=int, default=0, help="0 = run until Ctrl+C")
    args = parser.parse_args()

    cfg = get_config("prod")
    cfg.record_ticks = True
    symbol = args.symbol.upper()
    db = TradingDatabase(db_path=args.db)
    ex = BinanceExchange(api_key="", api_secret="", base_url=cfg.base_url, proxy=cfg.proxy or None)
    md = MarketDataEngine(symbol=symbol, config=cfg, exchange=ex, db=db)
    micro_eng = MicrostructureEngine(depth_levels=cfg.depth_levels)

    log.info(f"Preloading initial REST depth snapshot & context klines for {symbol} -> {args.db}")
    md.preload_context_klines()
    md.sync_order_book_snapshot()

    def on_evt(raw):
        evt = md.process_raw_event(raw)
        if evt is None:
            return
        if isinstance(evt, (DepthUpdateEvent, BookSnapshotEvent)):
            feats = micro_eng.on_book_update(md.book, now_ms=evt.timestamp_ms)
            if feats is not None:
                db.record_microstructure_features(feats.timestamp_ms, symbol, feats.to_feature_dict())
        elif isinstance(evt, TradeEvent):
            micro_eng.on_trade(evt, md.book if md.book.synced else None)
        elif isinstance(evt, CandleEvent) and evt.is_closed:
            db.record_candle(evt.open_time_ms, symbol, evt.open, evt.high, evt.low, evt.close, evt.volume, interval=evt.interval)

    ws = BinanceWebSocketClient(
        symbol=symbol,
        ws_base_url=cfg.ws_base_url,
        depth_speed=cfg.depth_stream_speed,
        intervals=cfg.context_intervals,
        proxy=cfg.proxy,
        on_event=on_evt,
        on_reconnect=md.sync_order_book_snapshot,
    )

    def _stop(_sig=None, _frm=None):
        ws.stop()
        log.info(f"Recorder stopped. Counts: {db.get_counts()}")
        db.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    if args.duration_sec > 0:
        import threading
        threading.Timer(args.duration_sec, _stop).start()

    log.info(f"Streaming {symbol} @depth@{cfg.depth_stream_speed} + @aggTrade + klines into {args.db}...")
    ws.run_forever()


if __name__ == "__main__":
    main()
