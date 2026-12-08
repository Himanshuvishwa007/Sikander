"""
Sikander Event-Driven Microstructure Replay Backtester & Performance Auditor.
Replays recorded SQLite L2 order-book snapshots + aggTrade ticks (or realistic synthetic
multi-regime L2 tick streams when offline) sequentially through ALL layers:
  LocalOrderBook -> MicrostructureEngine (100ms/500ms/1s) -> ContextEngine (1m/5m/15m) ->
  AlphaEngine -> Calibrated LightGBM -> SignalArbitrator -> Risk Liquidity Checks -> Hybrid Execution.
"""

import os
import sys
import argparse
from typing import Dict, Any, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import get_config
from config.base_config import BaseConfig
from src.market_data.orderbook import LocalOrderBook
from src.microstructure.features import MicrostructureEngine
from src.context.context_engine import ContextEngine
from src.alpha.alpha_engine import AlphaEngine
from src.ml.lgbm_engine import LightGBMMetaEngine, MLPredictionResult
from src.arbitration.arbitrator import SignalArbitrator
from src.risk.risk_engine import IndependentRiskEngine
from scripts.train_lgbm_model import generate_synthetic_tick_stream, load_sqlite_event_stream


def run_event_replay(
    events: List[Tuple[str, Any]],
    config: BaseConfig,
    symbol: str = "ETHUSDT",
    ml_engine: Any = None,
) -> Dict[str, Any]:
    book = LocalOrderBook(symbol=symbol, max_levels=30)
    micro_eng = MicrostructureEngine(depth_levels=config.depth_levels)
    ctx_eng = ContextEngine()
    alpha = AlphaEngine(symbol=symbol, config=config)
    arbitrator = SignalArbitrator(config=config)
    risk = IndependentRiskEngine(config=config)
    ml = ml_engine or LightGBMMetaEngine(model_path=config.ml_model_path, default_threshold=config.ml_confidence_threshold)

    in_trade = False
    side = None
    setup = ""
    exec_mode = ""
    entry_p = 0.0
    entry_ts_ms = 0
    tp_p = 0.0
    sl_p = 0.0
    cooldown_until_ms = 0
    trades: List[Dict[str, Any]] = []
    conflicts_vetoed = 0
    risk_vetoes = 0

    balance = float(config.sim_wallet_balance)
    peak_eq = balance
    max_dd_pct = 0.0

    tp_frac = config.tp_bps / 10000.0
    sl_frac = config.sl_bps / 10000.0
    maker_fee_frac = config.maker_fee_bps / 10000.0
    taker_fee_frac = config.taker_fee_bps / 10000.0

    for idx, (kind, evt) in enumerate(events):
        if kind == "book":
            book.apply_snapshot(evt)
            micro = micro_eng.on_book_update(book, now_ms=evt.timestamp_ms)
        else:
            ctx_eng.on_trade(evt)
            micro = micro_eng.on_trade(evt, book if book.synced else None)

        if micro is None or not book.synced:
            continue

        if in_trade and side is not None:
            held_sec = max(0.0, (micro.timestamp_ms - entry_ts_ms) / 1000.0)
            ex_p = None
            ex_reason = None
            if side == "BUY":
                if micro.mid_price <= sl_p:
                    ex_p, ex_reason = sl_p, "STOP_LOSS"
                elif micro.mid_price >= tp_p:
                    ex_p, ex_reason = tp_p, "TAKE_PROFIT"
            else:
                if micro.mid_price >= sl_p:
                    ex_p, ex_reason = sl_p, "STOP_LOSS"
                elif micro.mid_price <= tp_p:
                    ex_p, ex_reason = tp_p, "TAKE_PROFIT"

            if ex_p is None:
                rx = alpha.check_microstructure_exit(side=side, micro=micro, held_sec=held_sec, entry_price=entry_p)
                if rx:
                    ex_p, ex_reason = micro.mid_price, rx

            if ex_p is not None:
                gross = (ex_p - entry_p) / entry_p if side == "BUY" else (entry_p - ex_p) / entry_p
                fee_f = maker_fee_frac if exec_mode == "MAKER_GTX" else (taker_fee_frac + micro.spread_bps / 10000.0)
                net_f = gross - fee_f
                pnl_pct = net_f * 100.0
                balance *= (1.0 + net_f * config.leverage)
                peak_eq = max(peak_eq, balance)
                dd_now = ((peak_eq - balance) / peak_eq) * 100.0 if peak_eq > 0 else 0.0
                max_dd_pct = max(max_dd_pct, dd_now)

                trades.append({
                    "side": side,
                    "setup": setup,
                    "execution_mode": exec_mode,
                    "held_sec": round(held_sec, 2),
                    "net_pct": pnl_pct,
                    "exit_reason": ex_reason,
                })
                in_trade = False
                cool_s = config.loss_cooldown_sec if pnl_pct < 0 else config.cooldown_sec
                cooldown_until_ms = micro.timestamp_ms + int(cool_s * 1000)
                continue
            continue

        if idx < 30:
            continue

        ctx = ctx_eng.latest_context
        cands = alpha.generate_candidates(micro=micro, ctx=ctx)
        if not cands:
            continue

        m_dict = micro.to_feature_dict()
        c_dict = ctx.to_feature_dict()
        ml_res: Dict[int, MLPredictionResult] = {
            c_i: ml.evaluate_candidate(
                micro_feats=m_dict,
                context_feats=c_dict,
                side=c.side,
                source=c.source,
                raw_score=c.raw_score,
                raw_expected_edge_bps=c.expected_edge_bps,
                tp_bps=config.tp_bps,
                sl_bps=config.sl_bps,
                threshold=config.ml_confidence_threshold,
            )
            for c_i, c in enumerate(cands)
        }
        decision = arbitrator.arbitrate(cands, ml_res, micro)
        if decision.conflict_detected and not decision.approved:
            conflicts_vetoed += 1
        if not decision.approved or not decision.side:
            continue

        depth = micro.ask_depth_usdt_5 if decision.side == "BUY" else micro.bid_depth_usdt_5
        notional = balance * config.leverage
        qty = notional / micro.mid_price if micro.mid_price > 0 else 0.0
        cool_rem = max(0.0, (cooldown_until_ms - micro.timestamp_ms) / 1000.0)
        rc = risk.pre_trade_check(
            symbol=symbol,
            side=decision.side,
            quantity=qty,
            price=micro.mid_price,
            balance=balance,
            min_notional=5.0,
            in_trade=in_trade,
            cooldown=0,
            exchange_position=0.0,
            spread_bps=micro.spread_bps,
            book_depth_usdt=depth,
            expected_net_edge_bps=decision.expected_net_edge_bps,
            cooldown_remaining_sec=cool_rem,
        )
        if not rc.approved:
            risk_vetoes += 1
            continue

        in_trade = True
        side = decision.side
        setup = decision.source
        exec_mode = decision.execution_mode
        entry_p = micro.mid_price
        entry_ts_ms = micro.timestamp_ms
        tp_p = entry_p * (1.0 + tp_frac) if side == "BUY" else entry_p * (1.0 - tp_frac)
        sl_p = entry_p * (1.0 - sl_frac) if side == "BUY" else entry_p * (1.0 + sl_frac)

    wins = sum(1 for t in trades if t["net_pct"] > 0)
    gp = sum(t["net_pct"] for t in trades if t["net_pct"] > 0)
    gl = sum(-t["net_pct"] for t in trades if t["net_pct"] <= 0)
    pf = gp / gl if gl > 1e-9 else (99.0 if gp > 0 else 0.0)
    net_ret = sum(t["net_pct"] for t in trades)
    avg_hold = (sum(t["held_sec"] for t in trades) / len(trades)) if trades else 0.0

    return {
        "trades_count": len(trades),
        "wins_count": wins,
        "losses_count": len(trades) - wins,
        "win_rate": (wins / len(trades) * 100.0) if trades else 0.0,
        "profit_factor": pf,
        "net_return": net_ret,
        "max_drawdown": max_dd_pct,
        "avg_hold_sec": round(avg_hold, 2),
        "conflicts_vetoed": conflicts_vetoed,
        "risk_vetoes": risk_vetoes,
        "trades": trades,
    }


def main():
    parser = argparse.ArgumentParser(description="Sikander Event-Driven Microstructure Replay Backtester")
    parser.add_argument("--env", type=str, default=None, choices=["dev", "test", "prod"],
                        help="Load configuration from specified environment")
    parser.add_argument("--db", type=str, default="data/sikander_ticks.db")
    parser.add_argument("--symbol", type=str, default="ETHUSDT")
    parser.add_argument("--no-ml", action="store_true", help="Disable ML filter & edge override (quant-only replay)")
    parser.add_argument("--synthetic", action="store_true", help="Run offline synthetic multi-regime L2 replay")
    args = parser.parse_args()

    cfg = get_config(args.env) if args.env else BaseConfig()
    if args.no_ml:
        cfg.use_ml_filter = False
    if not args.synthetic and os.path.exists(args.db):
        events = load_sqlite_event_stream(args.db, args.symbol.upper())
        source_label = f"RECORDED SQLITE ({len(events):,} events)"
    else:
        events = generate_synthetic_tick_stream(symbol=args.symbol.upper(), n_steps=4000)
        source_label = f"SYNTHETIC L2 REPLAY ({len(events):,} events)"

    res = run_event_replay(events, cfg, symbol=args.symbol.upper())
    print("=" * 82)
    print(f" SIKANDER MICROSTRUCTURE REPLAY | {source_label}")
    print(f" TP=+{cfg.tp_bps}bps / SL=-{cfg.sl_bps}bps | MaxHold={cfg.max_hold_sec}s | Mode={cfg.execution_mode.upper()}")
    print("=" * 82)
    print(f" Total Trades     : {res['trades_count']} (Wins={res['wins_count']}, Losses={res['losses_count']}, WR={res['win_rate']:.1f}%)")
    print(f" Avg Hold Time    : {res['avg_hold_sec']:.2f}s")
    print(f" Profit Factor    : {res['profit_factor']:.2f}")
    print(f" Net Return       : {res['net_return']:+.2f}%")
    print(f" Max Drawdown     : {res['max_drawdown']:.2f}%")
    print(f" Conflicts Vetoed : {res['conflicts_vetoed']} | Liquidity/Risk Vetoes: {res['risk_vetoes']}")
    print("=" * 82)


if __name__ == "__main__":
    main()
