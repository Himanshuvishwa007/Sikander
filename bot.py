"""
Sikander Quantitative Trading Engine — Production CLI Entrypoint.
Supports Dev (Paper), Test (Testnet), and Prod (Live Binance Futures) environments.
"""

import sys
import os
import argparse
import logging
import signal
import time

# Add root directory to sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config
from src.exchange import BinanceExchange
from src.engine import SikanderEngine
from src.ml_filter import MLMetaFilter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
log = logging.getLogger("Sikander.Main")

def parse_args():
    parser = argparse.ArgumentParser(description="Sikander Quantitative Algorithmic Trading System")
    parser.add_argument("--env", type=str, default="dev", choices=["dev", "test", "prod"],
                        help="Target deployment environment (default: dev)")
    parser.add_argument("--mode", type=str, default=None, choices=["live", "testnet", "paper"],
                        help="Execution mode (overrides environment default)")
    parser.add_argument("--symbol", type=str, default="ETHUSDT",
                        help="Trading symbol pair (default: ETHUSDT)")
    parser.add_argument("--leverage", type=int, default=3,
                        help="Futures margin leverage (default: 3)")
    parser.add_argument("--ml", action="store_true", default=None,
                        help="Force enable ML Meta-Filter")
    parser.add_argument("--no-ml", action="store_true", default=None,
                        help="Force disable ML Meta-Filter")
    parser.add_argument("--feed", type=str, default="auto", choices=["auto", "ws", "rest"],
                        help="Market data ingestion feed (default: auto)")
    return parser.parse_args()

def main():
    args = parse_args()
    
    # Load environment configuration
    config = get_config(args.env)
    
    # CLI Overrides
    if args.mode:
        config.trading_mode = args.mode
    if args.symbol:
        config.symbols = [args.symbol.upper()]
    if args.leverage:
        config.leverage = args.leverage
    if args.ml is not None:
        config.use_ml_filter = True
    if args.no_ml:
        config.use_ml_filter = False
    if args.feed:
        config.data_feed = args.feed

    log.info("=" * 70)
    log.info(f" SIKANDER QUANTITATIVE ENGINE — INITIALIZING [{config.app_env.upper()}]")
    log.info(f" Symbol: {config.symbols[0]} | Mode: {config.trading_mode.upper()} | Leverage: {config.leverage}x")
    log.info(f" Take Profit: +{config.tp_pct_min*100:.1f}% | Stop Loss: -{config.sl_pct*100:.1f}%")
    log.info(f" Multi-Stage Trailing: BreakEven @ +{config.breakeven_trigger_pct*100:.1f}%, ProfitLock @ +{config.profit_lock_trigger_pct*100:.1f}%")
    log.info(f" Machine Learning Meta-Filter: {'ENABLED (Threshold: ' + str(config.ml_confidence_threshold) + ')' if config.use_ml_filter else 'DISABLED'}")
    log.info("=" * 70)

    # Initialize exchange connection
    exchange = BinanceExchange(
        api_key=config.api_key,
        api_secret=config.api_secret,
        base_url=config.base_url,
        testnet=(config.trading_mode == "testnet")
    )

    # Initialize ML Meta-Filter
    ml_filter = None
    if config.use_ml_filter:
        ml_filter = MLMetaFilter(
            model_path=config.ml_model_path,
            default_threshold=config.ml_confidence_threshold
        )

    # Instantiate engine
    engine = SikanderEngine(
        symbol=config.symbols[0],
        config=config,
        exchange=exchange,
        ml_filter=ml_filter
    )

    # Setup graceful termination handlers
    def handle_shutdown(signum, frame):
        log.info("Received shutdown signal. Stopping Sikander engine gracefully...")
        engine.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_shutdown)
    signal.signal(signal.SIGTERM, handle_shutdown)

    # Start autonomous trading loop
    log.info(f"[{config.symbols[0]}] Starting autonomous trading loop...")
    try:
        engine.start()
    except KeyboardInterrupt:
        log.info("KeyboardInterrupt caught. Shutting down...")
        engine.stop()

if __name__ == "__main__":
    main()
