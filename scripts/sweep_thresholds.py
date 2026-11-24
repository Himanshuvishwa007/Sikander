"""
Sweeps ML confidence thresholds on the 52,500 6-month continuous candle archive.
"""
import sys
import os
import json

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from config.base_config import BaseConfig
from src.ml_filter import MLMetaFilter
from backtest import run_simulation

def main():
    dataset_path = os.path.join(REPO_ROOT, "data", "ethusdt_5m_6months.json")
    with open(dataset_path, "r") as f:
        candles = json.load(f)

    cfg = BaseConfig()
    print("Running Rules-Only Baseline...")
    res_rules = run_simulation(candles, cfg, use_ml=False)

    print("\n" + "=" * 90)
    print(" SIKANDER ML CONFIDENCE THRESHOLD SENSITIVITY AUDIT (52,500 Candles: May 26 - Nov 24, 2026)")
    print("=" * 90)
    print(f"Rules-Only Baseline: {res_rules['trades_count']} Trades | WinRate: {res_rules['win_rate']:.1f}% | Losses: {res_rules['losses_count']} | Net Return: {res_rules['net_return']:+.2f}%\n")
    print(f"{'Threshold':<11} | {'Trades':<8} | {'Wins':<6} | {'Losses (SL)':<12} | {'Win Rate':<10} | {'Net Return':<12} | {'Alpha Boost':<12}")
    print("-" * 90)

    for th in [0.42, 0.45, 0.48, 0.50, 0.52, 0.55, 0.60]:
        cfg.ml_confidence_threshold = th
        ml_filter = MLMetaFilter(model_path=os.path.join(REPO_ROOT, "models", "meta_model.joblib"), default_threshold=th)
        res = run_simulation(candles, cfg, use_ml=True, ml_filter=ml_filter)
        alpha = res["net_return"] - res_rules["net_return"]
        print(f"{th:<11.2f} | {res['trades_count']:<8} | {res['wins_count']:<6} | {res['losses_count']:<12} | {res['win_rate']:<9.1f}% | {res['net_return']:<+11.2f}% | {alpha:<+11.2f}%")

    print("=" * 90)

def audit_out_of_sample():
    dataset_path = os.path.join(REPO_ROOT, "data", "ethusdt_5m_6months.json")
    with open(dataset_path, "r") as f:
        candles = json.load(f)

    split_idx = int(len(candles) * 0.70)
    oos_candles = candles[split_idx:]

    cfg = BaseConfig()
    res_rules = run_simulation(oos_candles, cfg, use_ml=False)

    print("\n" + "=" * 90)
    print(f" PURE OUT-OF-SAMPLE TEST PERIOD AUDIT (Oct 01 - Nov 24, 2026 | {len(oos_candles)} Candles)")
    print("=" * 90)
    print(f"{'Engine':<25} | {'Trades':<8} | {'Wins':<6} | {'Losses (SL)':<12} | {'Win Rate':<10} | {'Net Return':<12}")
    print("-" * 90)
    print(f"{'Rules-Only Baseline':<25} | {res_rules['trades_count']:<8} | {res_rules['wins_count']:<6} | {res_rules['losses_count']:<12} | {res_rules['win_rate']:<9.1f}% | {res_rules['net_return']:<+11.2f}%")

    for th in [0.48, 0.50, 0.52, 0.55]:
        cfg.ml_confidence_threshold = th
        ml_filter = MLMetaFilter(model_path=os.path.join(REPO_ROOT, "models", "meta_model.joblib"), default_threshold=th)
        res_hybrid = run_simulation(oos_candles, cfg, use_ml=True, ml_filter=ml_filter)
        print(f"{'Hybrid ML (th=' + str(th) + ')':<25} | {res_hybrid['trades_count']:<8} | {res_hybrid['wins_count']:<6} | {res_hybrid['losses_count']:<12} | {res_hybrid['win_rate']:<9.1f}% | {res_hybrid['net_return']:<+11.2f}%")

    print("=" * 90)


if __name__ == "__main__":
    audit_out_of_sample()
