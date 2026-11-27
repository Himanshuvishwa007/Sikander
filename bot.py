"""
Sikander Institutional Quant + ML Trading Engine — Production CLI Entrypoint.
Supports Dev (Paper), Test (Testnet), and Prod (Live Binance Futures) environments.
"""

import sys
import os
import argparse
import logging
import signal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config
from src.exchange import BinanceExchange
from src.engine import SikanderEngine
from src.ml_filter import MLMetaFilter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("Sikander.Main")


def parse_args():
    parser = argparse.ArgumentParser(description="Sikander Institutional Quant + ML Algorithmic Trading System")
    parser.add_argument("--env", type=str, default="dev", choices=["dev", "test", "prod"],
                        help="Target deployment environment (default: dev)")
    parser.add_argument("--mode", type=str, default=None, choices=["live", "testnet", "paper"],
                        help="Execution mode (overrides environment default)")
    parser.add_argument("--symbol", type=str, default=None,
                        help="Trading symbol pair (overrides env SYMBOL)")
    parser.add_argument("--leverage", type=int, default=None,
                        help="Futures margin leverage (overrides env LEVERAGE)")
    parser.add_argument("--threshold", type=float, default=None,
                        help="ML Meta-Filter confidence threshold (overrides env ML_CONFIDENCE_THRESHOLD)")
    parser.add_argument("--feed", type=str, default=None, choices=["auto", "ws", "rest"],
                        help="Market data ingestion feed (overrides env FEED_MODE)")
    return parser.parse_args()


def main():
    args = parse_args()
    config = get_config(args.env)

    if args.mode:
        config.trading_mode = args.mode
    if args.symbol:
        config.symbols = [args.symbol.upper()]
    if args.leverage:
        config.leverage = args.leverage
    if args.threshold is not None:
        config.ml_confidence_threshold = args.threshold
    if args.feed:
        config.data_feed = args.feed

    rr = config.tp_pct_min / config.sl_pct if config.sl_pct else 0.0
    log.info("=" * 76)
    log.info(f" SIKANDER QUANT + ML INSTITUTIONAL ENGINE — INITIALIZING [{config.app_env.upper()}]")
    log.info(f" Symbol: {config.symbols[0]} | Mode: {config.trading_mode.upper()} | Leverage: {config.leverage}x")
    log.info(f" Alpha: Quant Multi-Regime + ML Meta-Filter ({config.strategy_mode.upper()}) | Feed: {config.data_feed.upper()}")
    log.info(f" Risk: TP=+{config.tp_pct_min*100:.1f}% | SL=-{config.sl_pct*100:.1f}% (R:R={rr:.2f}:1)")
    log.info(f" Trailing: BreakEven @ +{config.breakeven_trigger_pct*100:.1f}%, ProfitLock @ +{config.profit_lock_trigger_pct*100:.1f}%")
    log.info(f" ML Meta-Filter Threshold: {config.ml_confidence_threshold*100:.1f}% | Storage: {config.db_path}")
    log.info("=" * 76)

    exchange = BinanceExchange(
        api_key=config.api_key,
        api_secret=config.api_secret,
        base_url=config.base_url,
        testnet=(config.trading_mode == "testnet"),
        proxy=getattr(config, "proxy", "") or None,
    )

    ml_filter = MLMetaFilter(
        model_path=config.ml_model_path,
        default_threshold=config.ml_confidence_threshold,
    )

    engine = SikanderEngine(
        symbol=config.symbols[0],
        config=config,
        exchange=exchange,
        ml_filter=ml_filter,
    )

    def handle_shutdown(signum, frame):
        log.info("Received shutdown signal. Stopping Sikander engine gracefully...")
        engine.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_shutdown)
    signal.signal(signal.SIGTERM, handle_shutdown)

    log.info(f"[{config.symbols[0]}] Starting autonomous Quant + ML trading loop...")
    try:
        engine.start()
    except KeyboardInterrupt:
        log.info("KeyboardInterrupt caught. Shutting down...")
        engine.stop()


if __name__ == "__main__":
    main()
