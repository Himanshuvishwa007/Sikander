"""
Sikander Backtesting & Comparative Performance Auditor.
Executes high-fidelity simulation on historical Binance 5m candles.
Directly compares Rules-Only Baseline vs. Hybrid (Rules + LightGBM Meta-Labeler).
"""

import sys
import os
import json
import argparse
from typing import Dict, Any, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.base_config import BaseConfig
from src.indicators import IndicatorTracker
from src.strategy import AdaptiveMultiRegimeStrategy
from src.ml_filter import MLMetaFilter

def run_simulation(
    candles: List[List[Any]],
    config: BaseConfig,
    use_ml: bool = False,
    ml_filter: MLMetaFilter = None
) -> Dict[str, Any]:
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
    
    cfg = BaseConfig()
    cfg.use_ml_filter = use_ml
    cfg.ml_confidence_threshold = config.ml_confidence_threshold
    
    active_ml_filter = ml_filter if use_ml else None
    strat = AdaptiveMultiRegimeStrategy(config=cfg, ml_filter=active_ml_filter)
    
    in_trade = False
    side = None
    entry_price = 0.0
    tp_target = 0.0
    sl_target = 0.0
    cooldown = 0
    trades = []
    
    for i, c in enumerate(candles):
        open_time = int(c[0])
        open_p = float(c[1])
        high = float(c[2])
        low = float(c[3])
        close = float(c[4])
        vol = float(c[5])
        
        vals = tracker.update(close=close, volume=vol, high=high, low=low, open_price=open_p)
        if i < 300:
            continue
            
        if in_trade:
            best_price = high if side == "BUY" else low
            new_sl = strat.check_breakeven_trigger(side, entry_price, best_price, sl_target, 0.01)
            if new_sl is not None:
                if side == "BUY" and new_sl > sl_target: sl_target = new_sl
                elif side == "SELL" and new_sl < sl_target: sl_target = new_sl
                
            exit_p = None
            exit_reason = None
            if side == "BUY":
                if high >= tp_target:
                    exit_p = tp_target
                    exit_reason = "TAKE_PROFIT"
                elif low <= sl_target:
                    exit_p = sl_target
                    exit_reason = "STOP_LOSS"
            else:
                if low <= tp_target:
                    exit_p = tp_target
                    exit_reason = "TAKE_PROFIT"
                elif high >= sl_target:
                    exit_p = sl_target
                    exit_reason = "STOP_LOSS"
                    
            if exit_p:
                pnl = (exit_p - entry_price)/entry_price if side == "BUY" else (entry_price - exit_p)/entry_price
                trades.append({
                    "side": side,
                    "entry_price": entry_price,
                    "exit_price": exit_p,
                    "pnl_pct": pnl * 100,
                    "exit_reason": exit_reason
                })
                in_trade = False
                cooldown = 1
                continue
                
        if cooldown > 0:
            cooldown -= 1
            continue
            
        sig = strat.evaluate_signal(close=close, indicators=vals, open_price=open_p, high=high, low=low, volume=vol)
        if sig:
            in_trade = True
            side = sig
            entry_price = close
            targets = strat.calculate_targets(side, entry_price, 0.01, vwap_target=vals.vwap)
            tp_target = targets.take_profit
            sl_target = targets.stop_loss
            
    wins = [t for t in trades if t["pnl_pct"] > 0]
    losses = [t for t in trades if t["pnl_pct"] <= 0]
    total_ret = sum(t["pnl_pct"] for t in trades)
    wr = len(wins)/len(trades)*100 if trades else 0.0
    
    return {
        "trades_count": len(trades),
        "wins_count": len(wins),
        "losses_count": len(losses),
        "win_rate": wr,
        "net_return": total_ret,
        "trades": trades
    }

def main():
    parser = argparse.ArgumentParser(description="Sikander Quantitative Backtest Auditor")
    parser.add_argument("--dataset", type=str, default="data/ethusdt_5m_nov08_nov22.json",
                        help="Path to candle dataset JSON")
    parser.add_argument("--threshold", type=float, default=0.60,
                        help="ML confidence threshold (default: 0.60)")
    args = parser.parse_args()
    
    if not os.path.exists(args.dataset):
        print(f"Error: Dataset not found at {args.dataset}")
        sys.exit(1)
        
    with open(args.dataset, "r") as f:
        candles = json.load(f)
        
    cfg = BaseConfig()
    cfg.ml_confidence_threshold = args.threshold
    ml_filter = MLMetaFilter(model_path="models/meta_model.joblib", default_threshold=args.threshold)
    
    print("=" * 80)
    print(f" SIKANDER BACKTEST PERFORMANCE AUDIT | Candles: {len(candles)} | Dataset: {os.path.basename(args.dataset)}")
    print("=" * 80)
    
    # Run Rules-Only
    res_rules = run_simulation(candles, cfg, use_ml=False, ml_filter=None)
    
    # Run Hybrid (Rules + ML)
    res_hybrid = run_simulation(candles, cfg, use_ml=True, ml_filter=ml_filter)
    
    alpha_boost = res_hybrid["net_return"] - res_rules["net_return"]
    
    print(f"{'Metric':<35} | {'Rules-Only Engine':<18} | {'Hybrid (Rules + ML)':<18}")
    print("-" * 80)
    print(f"{'Total Trades Executed':<35} | {res_rules['trades_count']:<18} | {res_hybrid['trades_count']:<18}")
    print(f"{'Profitable / Preserved Exits':<35} | {res_rules['wins_count']:<18} | {res_hybrid['wins_count']:<18}")
    print(f"{'Stop Loss Hits':<35} | {res_rules['losses_count']:<18} | {res_hybrid['losses_count']:<18}")
    print(f"{'Win / Capital-Preserved Rate':<35} | {res_rules['win_rate']:<17.1f}% | {res_hybrid['win_rate']:<17.1f}%")
    print(f"{'Net Strategy Return':<35} | {res_rules['net_return']:<+17.2f}% | {res_hybrid['net_return']:<+17.2f}%")
    print("-" * 80)
    print(f"** Net ML Alpha Boost: {alpha_boost:+.2f}% **")
    print("=" * 80)

if __name__ == "__main__":
    main()
