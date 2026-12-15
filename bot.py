"""
Sikander Event-Driven Order-Book & Microstructure Trading System — CLI Entrypoint.
Supports Dev (Paper), Test (Testnet), and Prod (Live Binance Futures) environments.
"""

import sys
import os
import argparse
import logging
import signal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config
from scripts.check_live_gate import check_live_gate
from src.exchange import BinanceExchange
from src.engine import SikanderEngine
from src.ml.lgbm_engine import LightGBMMetaEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
log = logging.getLogger("Sikander.Main")


def parse_args():
    parser = argparse.ArgumentParser(description="Sikander Event-Driven Microstructure Trading System")
    parser.add_argument("--env", type=str, default="dev", choices=["dev", "test", "prod"],
                        help="Target deployment environment (default: dev)")
    parser.add_argument("--mode", type=str, default=None, choices=["live", "testnet", "paper"],
                        help="Execution mode override")
    parser.add_argument("--symbol", type=str, default=None,
                        help="Trading symbol pair override")
    parser.add_argument("--leverage", type=int, default=None,
                        help="Futures margin leverage override")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Calibrated LightGBM threshold override")
    parser.add_argument("--feed", type=str, default=None, choices=["auto", "ws", "rest"],
                        help="Market data feed override")
    parser.add_argument("--override-gate", action="store_true",
                        help="Allow TRADING_MODE=live startup even if validation gate fails (logs WARNING)")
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

    gate_overridden = False
    gate_override_reason = ""
    if str(config.trading_mode).lower() == "live":
        gate_ok, gate_msg = check_live_gate(config)
        if not gate_ok:
            if not getattr(args, "override_gate", False):
                log.error(f"LIVE START GATE FAILED — refusing to start: {gate_msg}")
                sys.exit(2)
            gate_overridden = True
            gate_override_reason = gate_msg
            log.warning("=" * 80)
            log.warning(f" LIVE START GATE OVERRIDDEN (--override-gate): {gate_msg}")
            log.warning("=" * 80)
        else:
            log.info(gate_msg)

    symbol = config.symbols[0]
    log.info("=" * 80)
    log.info(f" SIKANDER EVENT-DRIVEN MICROSTRUCTURE ENGINE — INITIALIZING [{config.app_env.upper()}]")
    log.info(f" Symbol: {symbol} | Mode: {config.trading_mode.upper()} | Leverage: {config.leverage}x")
    log.info(f" Execution: {config.execution_mode.upper()} (Maker={config.maker_fee_bps}bps, Taker={config.taker_fee_bps}bps)")
    log.info(f" Horizon: TP=+{config.tp_bps}bps / SL=-{config.sl_bps}bps | MaxHold={config.max_hold_sec}s")
    log.info(f" ML Engine: LightGBM + Calibration ({config.ml_model_path}) | DB: {config.db_path}")
    log.info("=" * 80)

    exchange = BinanceExchange(
        api_key=config.api_key,
        api_secret=config.api_secret,
        base_url=config.base_url,
        testnet=(config.trading_mode == "testnet"),
        proxy=getattr(config, "proxy", "") or None,
        paper_mode=(config.trading_mode == "paper"),
        sim_balance=float(getattr(config, "sim_wallet_balance", 5.0)),
    )

    ml_engine = LightGBMMetaEngine(
        model_path=config.ml_model_path,
        default_threshold=config.ml_confidence_threshold,
    )

    engine = SikanderEngine(
        symbol=symbol,
        config=config,
        exchange=exchange,
        ml_engine=ml_engine,
        gate_overridden=gate_overridden,
        gate_override_reason=gate_override_reason,
    )

    shutting_down = {"active": False}

    def _shutdown(signum, frame):
        if shutting_down["active"]:
            return
        shutting_down["active"] = True
        log.info("Shutdown signal received — closing open positions, confirming flat, and cancelling orders...")
        engine.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    try:
        engine.start()
    except RuntimeError as e:
        log.error(f"Fatal startup/runtime error: {e}")
        sys.exit(2)


if __name__ == "__main__":
    main()
