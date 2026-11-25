"""
Generates the interactive Jupyter Notebook 01_ml_alpha_strategy_training.ipynb
Updated for Sikander 2.0: Reframed ML-Native Direct Alpha Ensemble over 28 Multi-Timeframe Features.
"""

import os
import nbformat as nbf

notebook_path = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "notebooks",
    "01_meta_labeling_model_training.ipynb"
)

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(r"""# Sikander 2.0 Quantitative Trading System
## Research Notebook 01: Reframed ML-Native Direct Alpha Strategy
**Paradigm Shift: Eliminating Rigid Legacy Rules in Favor of Direct Multi-Timeframe ML Signal Prediction**

---

### Why Reframe Away From Legacy Rules + Meta-Filter?
In the previous architecture, three rigid rule systems (`MeanReversion`, `VwapBreakout`, `TrendPullback`) required narrow `RSI` bounds, `TouchEMA` wick touches, and `ADX` regime buckets before ML was even consulted. During high-volatility breakouts and cascades, those rules blocked ~97% of candles and missed fast opportunities.

**Sikander 2.0 (`MLAlphaStrategy`)** completely replaces the old structure:
1. **28-Feature O(1) Microstructure & Multi-Timeframe State Vector**: Captures volatility expansion (`atr_ratio`, `atr_rank_24h`), volume surges (`volume_ratio`), candle conviction (`body_ratio`, `upper_wick`, `lower_wick`), directional pressure (`di_diff`), and 2h/8h/24h Donchian channel positions.
2. **Direct Asymmetric ML Ensemble**: Two dedicated ensembles (`gb_long` + `lr_long` and `gb_short` + `lr_short`, 65% Regularized HistGB + 35% L2 Logistic Regression) evaluate **every active candle** directly and output `BUY`, `SELL`, or `HOLD`.
3. **2-Stage Trailing Protection & Fee-Aware Calibration**: Trained directly on exact trailing-stop payoffs (`+1.5% TP`, `-1.0% SL`, `+0.6% Break-Even`, `+1.0% -> +0.4% Profit Lock`) net of **0.08% round-trip Binance fees**.
"""))

cells.append(nbf.v4.new_code_cell("""import sys
import os
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

PROJECT_ROOT = os.path.dirname(os.path.abspath(""))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.base_config import BaseConfig
from src.indicators import ALPHA_FEATURE_COLUMNS
from scripts.train_ml_alpha import (
    build_feature_matrix,
    compute_trailing_payoffs,
    fit_directional_bundle,
    predict_bundle_probs,
    fast_sim_array,
)

print("Sikander 2.0 ML-Native Environment Ready | Features:", len(ALPHA_FEATURE_COLUMNS))
"""))

cells.append(nbf.v4.new_markdown_cell("""---
### 1. Ingest 6-Month Binance Futures 5m Candles & Extract 28 Features
We extract all 28 features strictly causally via `src.indicators.IndicatorTracker` to guarantee 100% parity between research and EC2 live trading.
"""))

cells.append(nbf.v4.new_code_cell("""cfg = BaseConfig()
dataset_path = os.path.join(PROJECT_ROOT, "data", "ethusdt_5m_6months.json")
with open(dataset_path, "r") as f:
    candles = json.load(f)

df, highs, lows, closes = build_feature_matrix(candles, cfg)
df = compute_trailing_payoffs(
    df, highs, lows, closes,
    tp_p=cfg.tp_pct_min, sl_p=cfg.sl_pct,
    be_trig=cfg.breakeven_trigger_pct, be_buf=cfg.breakeven_buffer_pct,
    pl_trig=cfg.profit_lock_trigger_pct, pl_tgt=cfg.profit_lock_target_pct,
    horizon=48, fee_rt=0.0008
)
print(df[ALPHA_FEATURE_COLUMNS[:8]].head())
"""))

cells.append(nbf.v4.new_markdown_cell("""---
### 2. Strict Chronological 70% Train / 50-Bar Purge / 30% Unseen Out-of-Sample Split
To guarantee zero lookahead leakage, the final 30% of the dataset (`Oct 01 – Nov 24, 2026`, including the Nov 08–22 high-volatility cascade) is completely held out from training.
"""))

cells.append(nbf.v4.new_code_cell("""split_idx = int(len(df) * 0.70)
df_train = df.iloc[:split_idx - 50].copy().reset_index(drop=True)
df_test = df.iloc[split_idx:].copy().reset_index(drop=True)

X_train = df_train[ALPHA_FEATURE_COLUMNS].values
y_train_l = (df_train["l_ret"].values > 0.002).astype(int)
y_train_s = (df_train["s_ret"].values > 0.002).astype(int)

X_test = df_test[ALPHA_FEATURE_COLUMNS].values
y_test_l = (df_test["l_ret"].values > 0.002).astype(int)
y_test_s = (df_test["s_ret"].values > 0.002).astype(int)

oos_bundle = fit_directional_bundle(X_train, y_train_l, y_train_s)
pl_te, ps_te = predict_bundle_probs(oos_bundle, X_test)

print(f"OOS AUC Long:  {roc_auc_score(y_test_l, pl_te):.3f}")
print(f"OOS AUC Short: {roc_auc_score(y_test_s, ps_te):.3f}")

for th in [0.55, 0.56, 0.57, 0.58]:
    res = fast_sim_array(df_test, highs, lows, closes, pl_te, ps_te, th=th)
    print(f"Unseen 30% OOS (th={th:.2f}, after 0.08% fee) -> Trades={res['trades']} | WR={res['win_rate']}% | NetRet={res['net_return_pct']:+.2f}%")
"""))

cells.append(nbf.v4.new_markdown_cell("""---
### 3. Production Model Metadata & Walk-Forward Audit
Inspect `models/ml_alpha_metadata.json` for Walk-Forward Folds 1–3 and OOS Permutation Feature Importances.
"""))

cells.append(nbf.v4.new_code_cell("""meta_path = os.path.join(PROJECT_ROOT, "models", "ml_alpha_metadata.json")
if os.path.exists(meta_path):
    with open(meta_path, "r") as f:
        meta = json.load(f)
    print("Walk-Forward CV (th=0.56, after 0.08% fee):", json.dumps(meta["walk_forward_cv_th_056"], indent=2))
    print("Top 10 OOS Features:", list(meta["oos_feature_importances"].items())[:10])
"""))

nb["cells"] = cells
with open(notebook_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Interactive ML-Native notebook written to: {notebook_path}")
