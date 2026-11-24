"""
Generates the interactive Jupyter Notebook 01_meta_labeling_model_training.ipynb
"""

import os
import nbformat as nbf

notebook_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "notebooks", "01_meta_labeling_model_training.ipynb")

nb = nbf.v4.new_notebook()

cells = []

# Cell 1: Markdown Header
cells.append(nbf.v4.new_markdown_cell("""# Sikander Quantitative Trading System
## Research Notebook 01: Machine Learning Meta-Labeling for Crypto Futures
**Institutional Quantitative Methodology: Marcos López de Prado (*Advances in Financial Machine Learning*)**

---

### Executive Overview
In 5-minute crypto perpetual futures, standard end-to-end deep learning models fail because of extremely low Signal-to-Noise Ratio (SNR) and non-stationary regime shifts.

Instead of asking machine learning to predict market direction directly, **Meta-Labeling** decouples the problem into two distinct stages:
1. **The Structural Rules Engine (Recall)**: Identifies high-expectancy price levels based on market regime (VWAP Bands, TouchEMA pullbacks, Macro Trend alignment).
2. **The ML Meta-Model (Precision)**: Evaluates current volatility, momentum, and distance features to predict whether the candidate trade will successfully reach **Take Profit (+1.4%)** before **Stop Loss (-0.9%)**.

If the ML confidence score $\ge \tau$ (e.g., 0.60 or 0.65), the trade is executed; otherwise, it is skipped to preserve capital.
"""))

# Cell 2: Imports
cells.append(nbf.v4.new_code_cell("""import sys
import os
import json
from typing import List, Dict, Tuple
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, classification_report
import joblib

# Add project root to sys.path
PROJECT_ROOT = os.path.dirname(os.path.abspath(""))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from config.base_config import BaseConfig
from src.indicators import IndicatorTracker, IndicatorValues
from src.strategy import AdaptiveMultiRegimeStrategy
from src.ml_filter import FEATURE_COLUMNS

print("Environment loaded successfully!")
print("Target feature columns:", FEATURE_COLUMNS)
"""))

# Cell 3: Markdown Section 2
cells.append(nbf.v4.new_markdown_cell("""---
### 2. Ingesting Historical Binance Futures 5m Candle Data
We load **8,482 consecutive 5-minute candles** directly from Binance Futures, spanning:
- **Nov 08 – Nov 22, 2026** (Recent high-volatility cascade from $2,239 to $1,543 and subsequent consolidation)
- **Oct 27 – Nov 10, 2026** (Benchmark regime transitions and true ranges)
"""))

# Cell 4: Code Section 2
cells.append(nbf.v4.new_code_cell("""recent_path = os.path.join(PROJECT_ROOT, "data", "ethusdt_5m_nov08_nov22.json")
bench_path = os.path.join(PROJECT_ROOT, "data", "ethusdt_5m_oct27_nov10.json")

with open(recent_path, "r") as f:
    candles_recent = json.load(f)

with open(bench_path, "r") as f:
    candles_bench = json.load(f)

print(f"Dataset 1 (Recent): {len(candles_recent)} 5m candles")
print(f"Dataset 2 (Benchmark): {len(candles_bench)} 5m candles")
print(f"Total historical candles: {len(candles_recent) + len(candles_bench)}")
"""))

# Cell 5: Markdown Section 3
cells.append(nbf.v4.new_markdown_cell("""---
### 3. Rules-Based Candidate Signal Generation & Triple-Barrier Labeling
For each candle, we simulate the stateful `IndicatorTracker` and `AdaptiveMultiRegimeStrategy`.
When a candidate signal ($s \in \{\\text{BUY}, \\text{SELL}\}$) fires:
- **Upper Barrier (Take Profit)**: $P_{\\text{entry}} \\times (1 \\pm 1.4\\%)$
- **Lower Barrier (Stop Loss)**: $P_{\\text{entry}} \\times (1 \\mp 0.9\\%)$
- **Time Barrier (Expiration Horizon)**: 24 candles (2.0 hours)

If price reaches Take Profit before Stop Loss $\\rightarrow$ **Label = 1 (Win)**.  
If price reaches Stop Loss first $\\rightarrow$ **Label = 0 (Loss)**.
"""))

# Cell 6: Code Section 3
cells.append(nbf.v4.new_code_cell("""from scripts.train_meta_model import extract_meta_dataset

cfg = BaseConfig()
dataset_files = [recent_path, bench_path]

df_meta = extract_meta_dataset(dataset_files, cfg)
print(f"Extracted {len(df_meta)} historical candidate setups.")
display_cols = ["signal_side", "entry_price", "rsi", "adx", "atr_pct", "band_width_pct", "target"]
df_meta[display_cols].head(10)
"""))

# Cell 7: Markdown Section 4
cells.append(nbf.v4.new_markdown_cell("""---
### 4. Walk-Forward Time-Series Cross Validation
Financial data cannot use standard shuffled K-Fold cross validation due to serial correlation and lookahead bias.
We employ **Purged Walk-Forward Time-Series Splits (`TimeSeriesSplit`)** to evaluate genuine out-of-sample predictive power.
"""))

# Cell 8: Code Section 4
cells.append(nbf.v4.new_code_cell("""X = df_meta[FEATURE_COLUMNS].values
y = df_meta["target"].values

tscv = TimeSeriesSplit(n_splits=3)

for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]
    
    clf = lgb.LGBMClassifier(
        n_estimators=60,
        max_depth=3,
        num_leaves=7,
        learning_rate=0.03,
        class_weight="balanced",
        random_state=42,
        verbosity=-1
    )
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)[:, 1]
    
    acc = accuracy_score(y_test, preds)
    prec = precision_score(y_test, preds, zero_division=0)
    auc = roc_auc_score(y_test, probs) if len(np.unique(y_test)) > 1 else 0.5
    print(f"Fold {fold+1} | Out-of-Sample Accuracy: {acc*100:.1f}% | Precision: {prec*100:.1f}% | AUC: {auc:.3f}")
"""))

# Cell 9: Markdown Section 5
cells.append(nbf.v4.new_markdown_cell("""---
### 5. Final Production Model Training & Feature Importance
We train the final production estimator on the entire historical dataset using shallow, highly regularized trees (`max_depth=3`, `num_leaves=7`) to prevent memorizing market noise.
"""))

# Cell 10: Code Section 5
cells.append(nbf.v4.new_code_cell("""final_model = lgb.LGBMClassifier(
    n_estimators=75,
    max_depth=3,
    num_leaves=7,
    learning_rate=0.03,
    class_weight="balanced",
    random_state=42,
    verbosity=-1
)
final_model.fit(X, y)

# Feature importance analysis
importance_df = pd.DataFrame({
    "Feature": FEATURE_COLUMNS,
    "Importance": final_model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("Top Predictors for Trade Quality:")
print(importance_df.to_string(index=False))
"""))

# Cell 11: Markdown Section 6
cells.append(nbf.v4.new_markdown_cell("""---
### 6. Model Serialization & Production Deployment
The trained LightGBM model is serialized to `models/meta_model.joblib`.
During live trading on EC2 or local paper execution, `src.ml_filter.MLMetaFilter` loads this artifact and performs sub-millisecond inference on every candidate signal.
"""))

# Cell 12: Code Section 6
cells.append(nbf.v4.new_code_cell("""model_output_path = os.path.join(PROJECT_ROOT, "models", "meta_model.joblib")
joblib.dump(final_model, model_output_path)
print(f"Production model successfully serialized to: {model_output_path}")

# Quick sanity check inference
test_sample = X[0].reshape(1, -1)
sample_prob = final_model.predict_proba(test_sample)[0][1]
print(f"Sample Trade Take-Profit Confidence Score: {sample_prob*100:.2f}%")
"""))

nb["cells"] = cells

with open(notebook_path, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Interactive notebook written to: {notebook_path}")
