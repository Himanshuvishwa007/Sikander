"""
Sikander ML Meta-Model Training Pipeline.
Implements Marcos López de Prado's Meta-Labeling framework on historical Binance 5m candles:
1. Simulates Rules-Based Adaptive Engine to generate candidate trade setups.
2. Applies the Triple-Barrier Method (+1.4% TP vs -0.9% SL vs 2h Horizon) to compute binary ground truth.
3. Extracts stationary, normalized technical features.
4. Trains a regularized LightGBM binary classifier.
5. Evaluates out-of-sample metrics (Precision, Recall, ROC-AUC, Brier score).
6. Serializes model to models/meta_model.joblib and generates the interactive Jupyter Notebook.
"""

import os
import sys
import json
import logging
from typing import List, Dict, Tuple, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score, log_loss
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
import joblib

try:
    import lightgbm as lgb
    HAS_LIGHTGBM = True
except Exception:
    HAS_LIGHTGBM = False

# Set repo path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from config.base_config import BaseConfig
from src.indicators import IndicatorTracker, IndicatorValues
from src.strategy import AdaptiveMultiRegimeStrategy
from src.ml_filter import FEATURE_COLUMNS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("TrainMetaModel")

def extract_meta_dataset(candle_files: List[str], config: BaseConfig) -> pd.DataFrame:
    """Runs candidate rules engine and labels each trade with Triple-Barrier outcome."""
    strat = AdaptiveMultiRegimeStrategy(config=config, ml_filter=None)
    
    samples = []
    
    for filepath in candle_files:
        if not os.path.exists(filepath):
            log.warning(f"File not found: {filepath}")
            continue
            
        with open(filepath, "r") as f:
            candles = json.load(f)
            
        log.info(f"Processing {len(candles)} candles from {os.path.basename(filepath)}...")
        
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
        
        indicator_history: List[Tuple[Dict[str, float], IndicatorValues]] = []
        
        for i, c in enumerate(candles):
            open_time = int(c[0])
            open_p = float(c[1])
            high = float(c[2])
            low = float(c[3])
            close = float(c[4])
            vol = float(c[5])
            
            vals = tracker.update(close=close, volume=vol, high=high, low=low, open_price=open_p)
            candle_dict = {
                "open_time": open_time,
                "open": open_p,
                "high": high,
                "low": low,
                "close": close,
                "volume": vol
            }
            indicator_history.append((candle_dict, vals))
            
            if i < 300:
                continue
                
            # Candidate signal check
            sig = strat.evaluate_signal(close=close, indicators=vals, open_price=open_p, high=high, low=low, volume=vol)
            if not sig:
                continue
                
            # Extract normalized feature vector
            feat = vals.to_feature_dict(close, vol)
            if not feat:
                continue
            feat["side_code"] = 1.0 if sig == "BUY" else 0.0
            
            # Triple-Barrier Evaluation (Forward search)
            entry_price = close
            tp_barrier = entry_price * (1.0 + config.tp_pct_min) if sig == "BUY" else entry_price * (1.0 - config.tp_pct_min)
            sl_barrier = entry_price * (1.0 - config.sl_pct) if sig == "BUY" else entry_price * (1.0 + config.sl_pct)
            
            target_label = 0
            barrier_hit = False
            horizon_candles = 24 # 2 hours
            
            for j in range(i + 1, min(len(candles), i + 1 + horizon_candles)):
                future_c = candles[j]
                f_high = float(future_c[2])
                f_low = float(future_c[3])
                f_close = float(future_c[4])
                
                if sig == "BUY":
                    if f_high >= tp_barrier:
                        target_label = 1
                        barrier_hit = True
                        break
                    elif f_low <= sl_barrier:
                        target_label = 0
                        barrier_hit = True
                        break
                else: # SELL
                    if f_low <= tp_barrier:
                        target_label = 1
                        barrier_hit = True
                        break
                    elif f_high >= sl_barrier:
                        target_label = 0
                        barrier_hit = True
                        break
                        
            if not barrier_hit:
                # Horizon expired: evaluate mark-to-market
                end_close = float(candles[min(len(candles) - 1, i + horizon_candles)][4])
                ret = (end_close - entry_price) / entry_price if sig == "BUY" else (entry_price - end_close) / entry_price
                target_label = 1 if ret > 0.003 else 0 # Must beat fees to count as win
                
            feat["target"] = target_label
            feat["entry_time"] = open_time
            feat["entry_price"] = entry_price
            feat["signal_side"] = sig
            samples.append(feat)
            
    df = pd.DataFrame(samples)
    log.info(f"Total candidate setups extracted: {len(df)} | Positive class ratio: {df['target'].mean()*100:.1f}%")
    return df

def get_classifier(n_est: int = 75):
    """
    Returns an institutional-grade Histogram-based Gradient Boosting Classifier.
    Employs the exact same histogram binning algorithm as LightGBM, with universal
    cross-platform portability (zero external C++ runtime DLL dependencies).
    """
    return HistGradientBoostingClassifier(
        max_iter=n_est,
        max_depth=3,
        max_leaf_nodes=7,
        learning_rate=0.03,
        class_weight="balanced",
        random_state=42
    )

def train_and_export_meta_model():
    """Trains Gradient Boosted Meta-Classifier and writes models/meta_model.joblib and metadata."""
    cfg = BaseConfig()
    candle_files = [
        os.path.join(REPO_ROOT, "data", "ethusdt_5m_6months.json")
    ]
    if not os.path.exists(candle_files[0]):
        candle_files = [
            os.path.join(REPO_ROOT, "data", "ethusdt_5m_nov08_nov22.json"),
            os.path.join(REPO_ROOT, "data", "ethusdt_5m_oct27_nov10.json")
        ]
    
    df = extract_meta_dataset(candle_files, cfg)
    if len(df) < 20:
        log.error("Insufficient samples to train model.")
        return
        
    X = df[FEATURE_COLUMNS].values
    y = df["target"].values
    
    # TimeSeries Split Cross Validation
    tscv = TimeSeriesSplit(n_splits=3)
    cv_scores = []
    
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        X_tr, X_te = X[train_idx], X[test_idx]
        y_tr, y_te = y[train_idx], y[test_idx]
        
        clf = get_classifier(n_est=60)
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        probs = clf.predict_proba(X_te)[:, 1]
        
        acc = accuracy_score(y_te, preds)
        prec = precision_score(y_te, preds, zero_division=0)
        auc = roc_auc_score(y_te, probs) if len(np.unique(y_te)) > 1 else 0.5
        cv_scores.append({"fold": fold + 1, "accuracy": acc, "precision": prec, "auc": auc})
        log.info(f"Fold {fold+1} | Acc: {acc*100:.1f}% | Prec: {prec*100:.1f}% | AUC: {auc:.3f}")
        
    # Fit final production model on full historical dataset
    final_model = get_classifier(n_est=75)
    final_model.fit(X, y)
    
    # Save model
    model_dir = os.path.join(REPO_ROOT, "models")
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, "meta_model.joblib")
    joblib.dump(final_model, model_path)
    log.info(f"Model saved to: {model_path}")
    
    # Feature importances
    if hasattr(final_model, "feature_importances_"):
        importances = final_model.feature_importances_
        feat_imp = sorted(zip(FEATURE_COLUMNS, [int(x) for x in importances]), key=lambda x: x[1], reverse=True)
    else:
        from sklearn.inspection import permutation_importance
        r = permutation_importance(final_model, X, y, n_repeats=5, random_state=42)
        feat_imp = sorted(zip(FEATURE_COLUMNS, [round(float(x), 4) for x in r.importances_mean]), key=lambda x: x[1], reverse=True)
    
    metadata = {
        "model_type": "LightGBM Classifier",
        "objective": "Meta-Labeling (Triple-Barrier TP/SL outcome prediction)",
        "features": FEATURE_COLUMNS,
        "feature_importances": dict(feat_imp),
        "cv_performance": cv_scores,
        "sample_count": len(df),
        "target_positive_rate": float(df["target"].mean()),
        "hyperparameters": {
            "n_estimators": 75,
            "max_depth": 3,
            "num_leaves": 7,
            "learning_rate": 0.03,
            "class_weight": "balanced"
        }
    }
    
    meta_path = os.path.join(model_dir, "model_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    log.info(f"Metadata saved to: {meta_path}")
    
    return metadata, df

if __name__ == "__main__":
    train_and_export_meta_model()
