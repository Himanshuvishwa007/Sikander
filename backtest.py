"""
Sikander 2.0 Comparative Backtesting & Performance Auditor.
Simulates historical Binance 5m candles WITH realistic Binance Futures taker fees (0.08% round-trip).
Audits the reframed ML-Native Strategy (MLAlphaStrategy) against the Legacy Rules Baseline.
"""

import sys
import os
import json
import argparse
from typing import Dict, Any, List, Optional
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.base_config import BaseConfig
from src.indicators import IndicatorTracker
from src.strategy import MLAlphaStrategy, AdaptiveMultiRegimeStrategy
from src.ml_signal import MLDirectionalModel


def run_simulation(
    candles: List[List[Any]],
    config: BaseConfig,
    strategy_type: str = "ml_alpha",
    ml_model: Optional[MLDirectionalModel] = None,
    fee_rt: float = 0.0008,
    eval_start_idx: int = 300,
    max_hold_bars: int = 48
) -> Dict[str, Any]:
    """
    Executes a realistic candle-by-candle simulation with 2-stage trailing stops,
    cooldown enforcement, and Binance round-trip trading fee deduction.
    Uses vectorized ML batch scoring for rapid simulation with 100% live parity.
    """
    tracker = IndicatorTracker(
        vwap_period=config.vwap_period,
        band_multiplier=config.vwap_band_mult,
        rsi_period=config.rsi_period,
        adx_period=config.adx_period,
        ema_period=config.ema_slow_period,
        ema_fast_period=config.ema_fast_period,
        ema_macro_period=config.ema_macro_period,
        ema_slope_lookback=config.ema_slope_lookback
    )

    if strategy_type == "legacy":
        strat = AdaptiveMultiRegimeStrategy(config=config, ml_filter=None)
        active_model = None
    else:
        active_model = ml_model or MLDirectionalModel(
            model_path=config.ml_model_path,
            default_threshold=config.ml_confidence_threshold,
            edge_margin=getattr(config, "ml_edge_margin", 0.03),
            min_atr_pct=getattr(config, "min_atr_pct", 0.0008)
        )
        strat = MLAlphaStrategy(config=config, ml_model=active_model)

    # Pass 1: Causal feature extraction across all candles
    n = len(candles)
    indicator_list = [None] * n
    batch_indices = []
    batch_vectors = []
    batch_atrs = []

    for i, c in enumerate(candles):
        open_p, high, low, close, vol = float(c[1]), float(c[2]), float(c[3]), float(c[4]), float(c[5])
        vals = tracker.update(close=close, volume=vol, high=high, low=low, open_price=open_p)
        indicator_list[i] = vals
        if strategy_type != "legacy" and i >= eval_start_idx and vals.is_alpha_ready:
            feat_dict = vals.to_alpha_feature_dict()
            vec = [float(feat_dict[col]) for col in active_model.feature_columns]
            batch_indices.append(i)
            batch_vectors.append(vec)
            batch_atrs.append(float(feat_dict.get("atr_pct", 0.0)))

    # Batch ML inference (vectorized, ~50x faster than single-row calls)
    precomputed_signals: Dict[int, Optional[str]] = {}
    if strategy_type != "legacy" and batch_vectors and active_model is not None and active_model.is_loaded:
        X_batch = np.array(batch_vectors, dtype=np.float64)
        p_long_arr, p_short_arr = active_model.predict_batch(X_batch)
        th = config.ml_confidence_threshold
        margin = getattr(config, "ml_edge_margin", 0.03)
        for idx_pos, bar_i in enumerate(batch_indices):
            pred = active_model.decide_from_probs(
                p_long=float(p_long_arr[idx_pos]),
                p_short=float(p_short_arr[idx_pos]),
                atr_pct=batch_atrs[idx_pos],
                threshold=th,
                edge_margin=margin
            )
            precomputed_signals[bar_i] = pred.signal

    # Pass 2: Sequential execution & trailing stop simulation
    in_trade = False
    side = None
    entry_price = 0.0
    tp_target = 0.0
    sl_target = 0.0
    cooldown = 0
    bars_held = 0
    trades = []
    equity = 0.0
    peak_equity = 0.0
    max_drawdown = 0.0

    for i in range(eval_start_idx, n):
        c = candles[i]
        open_p, high, low, close, vol = float(c[1]), float(c[2]), float(c[3]), float(c[4]), float(c[5])
        vals = indicator_list[i]

        if in_trade:
            bars_held += 1
            best_price = high if side == "BUY" else low
            new_sl = strat.check_breakeven_trigger(side, entry_price, best_price, sl_target, 0.01)
            if new_sl is not None:
                if side == "BUY" and new_sl > sl_target:
                    sl_target = new_sl
                elif side == "SELL" and new_sl < sl_target:
                    sl_target = new_sl

            exit_p = None
            exit_reason = None
            if side == "BUY":
                if low <= sl_target:
                    exit_p = sl_target
                    exit_reason = "STOP_LOSS"
                elif high >= tp_target:
                    exit_p = tp_target
                    exit_reason = "TAKE_PROFIT"
            else:
                if high >= sl_target:
                    exit_p = sl_target
                    exit_reason = "STOP_LOSS"
                elif low <= tp_target:
                    exit_p = tp_target
                    exit_reason = "TAKE_PROFIT"

            if exit_p is None and max_hold_bars > 0 and bars_held >= max_hold_bars:
                exit_p = close
                exit_reason = "HORIZON_EXIT"

            if exit_p is not None:
                gross_pct = (exit_p - entry_price) / entry_price if side == "BUY" else (entry_price - exit_p) / entry_price
                net_pct = (gross_pct - fee_rt) * 100.0
                trades.append({
                    "side": side,
                    "entry_price": entry_price,
                    "exit_price": exit_p,
                    "gross_pct": gross_pct * 100.0,
                    "net_pct": net_pct,
                    "pnl_pct": net_pct,
                    "exit_reason": exit_reason
                })
                equity += net_pct
                peak_equity = max(peak_equity, equity)
                max_drawdown = max(max_drawdown, peak_equity - equity)
                in_trade = False
                cooldown = config.cooldown_candles
                continue

        if cooldown > 0:
            cooldown -= 1
            continue

        if strategy_type == "legacy":
            sig = strat.evaluate_signal(close=close, indicators=vals, open_price=open_p, high=high, low=low, volume=vol)
        else:
            sig = precomputed_signals.get(i)

        if sig:
            in_trade = True
            side = sig
            entry_price = close
            bars_held = 0
            targets = strat.calculate_targets(side, entry_price, 0.01, vwap_target=vals.vwap)
            tp_target = targets.take_profit
            sl_target = targets.stop_loss

    wins = [t for t in trades if t["net_pct"] > 0.02]
    breakevens = [t for t in trades if -0.05 <= t["net_pct"] <= 0.02]
    losses = [t for t in trades if t["net_pct"] < -0.05]
    total_gross = sum(t["gross_pct"] for t in trades)
    total_net = sum(t["net_pct"] for t in trades)
    total_fees = len(trades) * fee_rt * 100.0
    wr = (len(wins) / len(trades) * 100.0) if trades else 0.0
    non_loss_rate = ((len(wins) + len(breakevens)) / len(trades) * 100.0) if trades else 0.0

    return {
        "trades_count": len(trades),
        "wins_count": len(wins),
        "breakevens_count": len(breakevens),
        "losses_count": len(losses),
        "win_rate": wr,
        "non_loss_rate": non_loss_rate,
        "gross_return": total_gross,
        "fees_paid": total_fees,
        "net_return": total_net,
        "max_drawdown": max_drawdown,
        "trades": trades,
    }


def main():
    parser = argparse.ArgumentParser(description="Sikander 2.0 ML-Native Backtest Auditor")
    parser.add_argument("--dataset", type=str, default="data/ethusdt_5m_6months.json",
                        help="Path to candle dataset JSON")
    parser.add_argument("--threshold", type=float, default=0.56,
                        help="ML confidence threshold (default: 0.56)")
    parser.add_argument("--fee", type=float, default=0.0008,
                        help="Round-trip trading fee fraction (default: 0.0008 = 0.08%)")
    parser.add_argument("--oos", action="store_true",
                        help="Audit strictly on the unseen 30% Out-of-Sample period using leak-free OOS model")
    parser.add_argument("--model", type=str, default=None,
                        help="Override ML model path")
    args = parser.parse_args()

    if not os.path.exists(args.dataset):
        print(f"Error: Dataset not found at {args.dataset}")
        sys.exit(1)

    with open(args.dataset, "r") as f:
        candles = json.load(f)

    cfg = BaseConfig()
    cfg.ml_confidence_threshold = args.threshold

    if args.model:
        model_path = args.model
    elif args.oos:
        model_path = "models/ml_alpha_oos_eval.joblib"
    else:
        model_path = cfg.ml_model_path

    eval_start = int(len(candles) * 0.70) if args.oos else 300
    period_label = f"UNSEEN 30% OOS ({len(candles) - eval_start:,} Candles)" if args.oos else f"FULL ARCHIVE ({len(candles):,} Candles)"

    ml_model = MLDirectionalModel(
        model_path=model_path,
        default_threshold=args.threshold,
        edge_margin=cfg.ml_edge_margin,
        min_atr_pct=cfg.min_atr_pct
    )

    print("=" * 88)
    print(f" SIKANDER 2.0 BACKTEST AUDIT | {period_label} | Fee={args.fee*100:.2f}% RT")
    print("=" * 88)

    res_legacy = run_simulation(candles, cfg, strategy_type="legacy", fee_rt=args.fee, eval_start_idx=eval_start)
    res_ml = run_simulation(candles, cfg, strategy_type="ml_alpha", ml_model=ml_model, fee_rt=args.fee, eval_start_idx=eval_start)

    alpha_boost = res_ml["net_return"] - res_legacy["net_return"]

    print(f"{'Metric':<35} | {'Legacy Rules Baseline':<22} | {'Sikander 2.0 ML-Native':<22}")
    print("-" * 88)
    print(f"{'Total Trades Executed':<35} | {res_legacy['trades_count']:<22} | {res_ml['trades_count']:<22}")
    print(f"{'Profitable Exits':<35} | {res_legacy['wins_count']:<22} | {res_ml['wins_count']:<22}")
    print(f"{'Break-Even Exits (Protected)':<35} | {res_legacy['breakevens_count']:<22} | {res_ml['breakevens_count']:<22}")
    print(f"{'Losing Exits':<35} | {res_legacy['losses_count']:<22} | {res_ml['losses_count']:<22}")
    print(f"{'Capital-Preserved Rate (Win+BE)':<35} | {res_legacy['non_loss_rate']:<21.1f}% | {res_ml['non_loss_rate']:<21.1f}%")
    print(f"{'Gross Return (Before Fees)':<35} | {res_legacy['gross_return']:<+21.2f}% | {res_ml['gross_return']:<+21.2f}%")
    print(f"{'Binance Fees Paid':<35} | -{res_legacy['fees_paid']:<20.2f}% | -{res_ml['fees_paid']:<20.2f}%")
    print(f"{'Net Strategy Return (After Fees)':<35} | {res_legacy['net_return']:<+21.2f}% | {res_ml['net_return']:<+21.2f}%")
    print(f"{'Max Drawdown':<35} | {res_legacy['max_drawdown']:<21.2f}% | {res_ml['max_drawdown']:<21.2f}%")
    print("-" * 88)
    print(f"** Net ML-Native Alpha Improvement: {alpha_boost:+.2f}% **")
    print("=" * 88)


if __name__ == "__main__":
    main()
