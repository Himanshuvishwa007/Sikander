"""
Sikander Institutional Quant + ML Comparative Backtester & Performance Auditor.
Simulates historical Binance 5m candles WITH realistic Binance Futures taker fees (0.08% round-trip),
Independent Risk Management (TP +1.4% / SL -0.9% + 2-stage trailing stops + drawdown circuit breakers),
and audits Quant-Only Baseline vs Quant + ML Meta-Labeling (Scikit-learn / XGBoost).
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
from src.strategy import AdaptiveMultiRegimeStrategy
from src.ml_filter import MLMetaFilter
from src.risk.risk_engine import IndependentRiskEngine
from src.research.quant_research import compute_quant_metrics


def run_simulation(
    candles: List[List[Any]],
    config: BaseConfig,
    use_ml: bool = True,
    ml_filter: Optional[MLMetaFilter] = None,
    fee_rt: float = 0.0008,
    eval_start_idx: int = 300,
    max_hold_bars: int = 96,
    strategy_type: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Executes a realistic candle-by-candle simulation with Quant candidate setups,
    ML Meta-Filter gating, Risk Engine TP 1.4% / SL 0.9% + 2-stage trailing stops,
    and Binance round-trip fee deduction.
    """
    if strategy_type == "legacy":
        use_ml = False

    tracker = IndicatorTracker(
        vwap_period=config.vwap_period,
        band_multiplier=config.vwap_band_mult,
        rsi_period=config.rsi_period,
        adx_period=config.adx_period,
        ema_period=config.ema_slow_period,
        ema_fast_period=config.ema_fast_period,
        ema_macro_period=config.ema_macro_period,
        ema_slope_lookback=config.ema_slope_lookback,
    )

    active_filter = (ml_filter or MLMetaFilter(
        model_path=config.ml_model_path,
        default_threshold=config.ml_confidence_threshold,
    )) if use_ml else None

    strat = AdaptiveMultiRegimeStrategy(config=config, ml_filter=active_filter)
    risk_engine = IndependentRiskEngine(config=config)

    n = len(candles)
    indicator_list = [None] * n
    quant_candidates: Dict[int, tuple] = {}
    batch_indices = []
    batch_vectors = []

    for i, c in enumerate(candles):
        open_p, high, low, close, vol = float(c[1]), float(c[2]), float(c[3]), float(c[4]), float(c[5])
        vals = tracker.update(close=close, volume=vol, high=high, low=low, open_price=open_p)
        indicator_list[i] = vals
        if i >= eval_start_idx and vals.is_complete:
            raw_sig = strat.evaluate_quant_candidate(
                close=close, indicators=vals, open_price=open_p, high=high, low=low, volume=vol
            )
            if raw_sig:
                regime = strat.last_active_regime
                regime_code = strat.regime_to_code(regime)
                quant_candidates[i] = (raw_sig, strat.last_setup_name, regime_code)
                if use_ml and active_filter is not None and active_filter.is_loaded:
                    vec = active_filter.extract_features(vals, close, vol, raw_sig, regime_code=regime_code)
                    if vec is not None:
                        batch_indices.append(i)
                        batch_vectors.append(vec[0])

    # Vectorized ML batch scoring for Quant candidates
    ml_probs: Dict[int, float] = {}
    if use_ml and batch_vectors and active_filter is not None and active_filter.is_loaded:
        X_batch = np.array(batch_vectors, dtype=np.float32)
        probs = active_filter.evaluate_batch(X_batch)
        for pos, bar_i in enumerate(batch_indices):
            ml_probs[bar_i] = float(probs[pos])

    in_trade = False
    side = None
    entry_price = 0.0
    tp_target = 0.0
    sl_target = 0.0
    cooldown = 0
    bars_held = 0
    trades = []
    th = float(getattr(config, "ml_confidence_threshold", 0.48))
    min_atr_pct = float(getattr(config, "min_atr_pct", 0.0008))

    for i in range(eval_start_idx, n):
        c = candles[i]
        open_p, high, low, close, vol = float(c[1]), float(c[2]), float(c[3]), float(c[4]), float(c[5])
        vals = indicator_list[i]

        if in_trade:
            bars_held += 1
            best_price = high if side == "BUY" else low
            new_sl = risk_engine.check_trailing_stop(side, entry_price, best_price, sl_target, 0.01)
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
                    "exit_reason": exit_reason,
                })
                in_trade = False
                loss_cool = int(getattr(config, "loss_cooldown_candles", 24))
                cooldown = loss_cool if net_pct < 0 else config.cooldown_candles
                continue

        if cooldown > 0:
            cooldown -= 1
            continue

        cand = quant_candidates.get(i)
        if not cand:
            continue

        # Minimum volatility floor to ensure edge covers Binance fees
        if vals and vals.atr and close > 0 and (vals.atr / close) < min_atr_pct:
            continue

        raw_sig, setup_name, _ = cand
        if use_ml and active_filter is not None and active_filter.is_loaded:
            prob = ml_probs.get(i, 0.5)
            if prob < th:
                continue

        in_trade = True
        side = raw_sig
        entry_price = close
        bars_held = 0
        targets = risk_engine.calculate_targets(side, entry_price, 0.01)
        tp_target = targets.take_profit
        sl_target = targets.stop_loss

    report = compute_quant_metrics(trades, fee_rt=fee_rt)
    return {
        "trades_count": report.trades_count,
        "wins_count": report.wins_count,
        "breakevens_count": report.breakevens_count,
        "losses_count": report.losses_count,
        "win_rate": report.win_rate,
        "non_loss_rate": report.non_loss_rate,
        "gross_return": report.gross_return_pct,
        "fees_paid": report.fees_paid_pct,
        "net_return": report.net_return_pct,
        "max_drawdown": report.max_drawdown_pct,
        "profit_factor": report.profit_factor,
        "expectancy_pct": report.expectancy_pct,
        "sharpe_per_trade": report.sharpe_per_trade,
        "trades": trades,
    }


def main():
    parser = argparse.ArgumentParser(description="Sikander Quant + ML Backtest Auditor (TP 1.4% / SL 0.9%)")
    parser.add_argument("--dataset", type=str, default="data/ethusdt_5m_6months.json",
                        help="Path to candle dataset JSON")
    parser.add_argument("--threshold", type=float, default=0.48,
                        help="ML Meta-Filter confidence threshold (default: 0.48)")
    parser.add_argument("--fee", type=float, default=0.0008,
                        help="Round-trip trading fee fraction (default: 0.0008 = 0.08%%)")
    parser.add_argument("--oos", action="store_true",
                        help="Audit strictly on the unseen 30%% Out-of-Sample period")
    parser.add_argument("--model", type=str, default=None,
                        help="Override ML Meta-Model path")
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
    elif args.oos and os.path.exists("models/meta_model_oos_eval.joblib"):
        model_path = "models/meta_model_oos_eval.joblib"
    else:
        model_path = cfg.ml_model_path

    eval_start = int(len(candles) * 0.70) if args.oos else 300
    period_label = f"UNSEEN 30% OOS ({len(candles) - eval_start:,} Candles)" if args.oos else f"FULL ARCHIVE ({len(candles):,} Candles)"

    ml_filter = MLMetaFilter(model_path=model_path, default_threshold=args.threshold)

    print("=" * 88)
    print(f" SIKANDER QUANT + ML BACKTEST | {period_label} | TP=+1.4% / SL=-0.9% | Fee={args.fee*100:.2f}%")
    print("=" * 88)

    res_quant = run_simulation(candles, cfg, use_ml=False, fee_rt=args.fee, eval_start_idx=eval_start)
    res_hybrid = run_simulation(candles, cfg, use_ml=True, ml_filter=ml_filter, fee_rt=args.fee, eval_start_idx=eval_start)

    alpha_boost = res_hybrid["net_return"] - res_quant["net_return"]

    print(f"{'Metric':<35} | {'Quant Rules Baseline':<22} | {'Quant + ML Hybrid':<22}")
    print("-" * 88)
    print(f"{'Total Trades Executed':<35} | {res_quant['trades_count']:<22} | {res_hybrid['trades_count']:<22}")
    print(f"{'Profitable Exits':<35} | {res_quant['wins_count']:<22} | {res_hybrid['wins_count']:<22}")
    print(f"{'Break-Even Exits (Protected)':<35} | {res_quant['breakevens_count']:<22} | {res_hybrid['breakevens_count']:<22}")
    print(f"{'Losing Exits':<35} | {res_quant['losses_count']:<22} | {res_hybrid['losses_count']:<22}")
    print(f"{'Capital-Preserved Rate (Win+BE)':<35} | {res_quant['non_loss_rate']:<21.1f}% | {res_hybrid['non_loss_rate']:<21.1f}%")
    print(f"{'Profit Factor':<35} | {res_quant['profit_factor']:<22.2f} | {res_hybrid['profit_factor']:<22.2f}")
    print(f"{'Gross Return (Before Fees)':<35} | {res_quant['gross_return']:<+21.2f}% | {res_hybrid['gross_return']:<+21.2f}%")
    print(f"{'Binance Fees Paid':<35} | -{res_quant['fees_paid']:<20.2f}% | -{res_hybrid['fees_paid']:<20.2f}%")
    print(f"{'Net Strategy Return (After Fees)':<35} | {res_quant['net_return']:<+21.2f}% | {res_hybrid['net_return']:<+21.2f}%")
    print(f"{'Max Drawdown':<35} | {res_quant['max_drawdown']:<21.2f}% | {res_hybrid['max_drawdown']:<21.2f}%")
    print("-" * 88)
    print(f"** ML Meta-Filter Net Improvement: {alpha_boost:+.2f}% **")
    print("=" * 88)


if __name__ == "__main__":
    main()
