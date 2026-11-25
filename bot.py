"""
Sikander Quantitative Trading Engine — Production CLI Entrypoint (Sikander 2.0 ML-Native).
Supports Dev (Paper), Test (Testnet), and Prod (Live Binance Futures) environments.
"""

import sys
import os
import argparse
import logging
import signal

# Add root directory to sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config
from src.exchange import BinanceExchange
from src.engine import SikanderEngine
from src.ml_signal import MLDirectionalModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
log = logging.getLogger("Sikander.Main")


def parse_args():
    parser = argparse.ArgumentParser(description="Sikander 2.0 ML-Native Algorithmic Trading System")
    parser.add_argument("--env", type=str, default="dev", choices=["dev", "test", "prod"],
                        help="Target deployment environment (default: dev)")
    parser.add_argument("--mode", type=str, default=None, choices=["live", "testnet", "paper"],
                        help="Execution mode (overrides environment default)")
    parser.add_argument("--symbol", type=str, default=None,
                        help="Trading symbol pair (overrides env SYMBOL)")
    parser.add_argument("--leverage", type=int, default=None,
                        help="Futures margin leverage (overrides env LEVERAGE)")
    parser.add_argument("--threshold", type=float, default=None,
                        help="ML confidence threshold (overrides env ML_CONFIDENCE_THRESHOLD)")
    parser.add_argument("--feed", type=str, default=None, choices=["auto", "ws", "rest"],
                        help="Market data ingestion feed (overrides env FEED_MODE)")
    return parser.parse_args()


def main():
    args = parse_args()

    # Load environment configuration
    config = get_config(args.env)

    # CLI Overrides (only apply when explicitly provided)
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

    log.info("=" * 72)
    log.info(f" SIKANDER 2.0 ML-NATIVE ALPHA ENGINE — INITIALIZING [{config.app_env.upper()}]")
    log.info(f" Symbol: {config.symbols[0]} | Mode: {config.trading_mode.upper()} | Leverage: {config.leverage}x")
    log.info(f" Strategy: {config.strategy_mode.upper()} | Feed: {config.data_feed.upper()}")
    log.info(f" Take Profit: +{config.tp_pct_min*100:.1f}% | Stop Loss: -{config.sl_pct*100:.1f}%")
    log.info(f" Multi-Stage Trailing: BreakEven @ +{config.breakeven_trigger_pct*100:.1f}%, ProfitLock @ +{config.profit_lock_trigger_pct*100:.1f}%")
    log.info(f" ML Confidence Threshold: {config.ml_confidence_threshold*100:.1f}% (Edge Margin: {config.ml_edge_margin*100:.1f}%)")
    log.info("=" * 72)

    # Initialize exchange connection
    exchange = BinanceExchange(
        api_key=config.api_key,
        api_secret=config.api_secret,
        base_url=config.base_url,
        testnet=(config.trading_mode == "testnet")
    )

    # Initialize ML-Native Alpha Model
    ml_model = MLDirectionalModel(
        model_path=config.ml_model_path,
        default_threshold=config.ml_confidence_threshold,
        edge_margin=config.ml_edge_margin,
        min_atr_pct=config.min_atr_pct
    )

    # Instantiate engine
    engine = SikanderEngine(
        symbol=config.symbols[0],
        config=config,
        exchange=exchange,
        ml_model=ml_model
    )

    # Setup graceful termination handlers
    def handle_shutdown(signum, frame):
        log.info("Received shutdown signal. Stopping Sikander engine gracefully...")
        engine.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, handle_shutdown)
    signal.signal(signal.SIGTERM, handle_shutdown)

    # Start autonomous trading loop
    log.info(f"[{config.symbols[0]}] Starting autonomous ML-Native trading loop...")
    try:
        engine.start()
    except KeyboardInterrupt:
        log.info("KeyboardInterrupt caught. Shutting down...")
        engine.stop()


if __name__ == "__main__":
    main()
