"""
Sikander Quant + ML Meta-Model Training Pipeline (Scikit-learn + XGBoost).
Implements Marcos López de Prado's Meta-Labeling framework on historical Binance 5m candles:
1. Runs Quantitative Multi-Regime Strategy (MeanReversion, VwapBreakout, TrendPullback)
   to generate candidate trade setups.
2. Labels each Quant setup with exact Risk Engine outcomes (TP +1.4% / SL -0.9% + 2-stage trailing,
   net of 0.08% Binance round-trip fees).
3. Extracts 30 stationary multi-timeframe & quant-regime features (28 Alpha features + side_code + regime_code).
4. Enforces strict 70% Train / 30% Out-of-Sample Holdout Split with a 50-bar purge gap.
5. Trains regularized Scikit-learn (HistGradientBoosting) + XGBoost (XGBClassifier) ensemble.
6. Exports models/meta_model.joblib, models/meta_model_oos_eval.joblib, and models/model_metadata.json.
"""

import os
import sys
import json
import logging
from typing import List, Dict, Tuple, Any
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, roc_auc_score, confusion_matrix, brier_score_loss
)
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
import joblib

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    XGBClassifier = None
    HAS_XGB = False

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from config.base_config import BaseConfig
from src.indicators import IndicatorTracker
from src.strategy import AdaptiveMultiRegimeStrategy
from src.ml_filter import META_ALPHA_FEATURE_COLUMNS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("TrainMetaModel")


def simulate_setup_outcome(
    candles: List[List[Any]],
    idx: int,
    side: str,
    config: BaseConfig,
    fee_rt: float = 0.0008,
    horizon_candles: int = 96,
) -> float:
    """Simulates exact TP +1.4% / SL -0.9% + 2-stage trailing stop return net of fees."""
    entry = float(candles[idx][4])
    tp_p = float(config.tp_pct_min)
    sl_p = float(config.sl_pct)
    be_trig = float(config.breakeven_trigger_pct)
    be_buf = float(config.breakeven_buffer_pct)
    pl_trig = float(config.profit_lock_trigger_pct)
    pl_tgt = float(config.profit_lock_target_pct)

    tp = entry * (1.0 + tp_p) if side == "BUY" else entry * (1.0 - tp_p)
    sl = entry * (1.0 - sl_p) if side == "BUY" else entry * (1.0 + sl_p)

    end_j = min(len(candles), idx + 1 + horizon_candles)
    exit_p = float(candles[end_j - 1][4])

    for j in range(idx + 1, end_j):
        h = float(candles[j][2])
        l = float(candles[j][3])
        if side == "BUY":
            g = (h - entry) / entry
            if g >= pl_trig:
                sl = max(sl, entry * (1.0 + pl_tgt))
            elif g >= be_trig:
                sl = max(sl, entry * (1.0 + be_buf))
            if l <= sl:
                exit_p = sl
                break
            if h >= tp:
                exit_p = tp
                break
        else:
            g = (entry - l) / entry
            if g >= pl_trig:
                sl = min(sl, entry * (1.0 - pl_tgt))
            elif g >= be_trig:
                sl = min(sl, entry * (1.0 - be_buf))
            if h >= sl:
                exit_p = sl
                break
            if l <= tp:
                exit_p = tp
                break

    gross = (exit_p - entry) / entry if side == "BUY" else (entry - exit_p) / entry
    return gross - fee_rt


def extract_meta_dataset(candle_files: List[str], config: BaseConfig) -> pd.DataFrame:
    """Runs Quant Multi-Regime Strategy and labels each setup with exact Risk Engine outcome."""
    strat = AdaptiveMultiRegimeStrategy(config=config, ml_filter=None)
    samples = []

    for filepath in candle_files:
        if not os.path.exists(filepath):
            log.warning(f"File not found: {filepath}")
            continue

        with open(filepath, "r") as f:
            candles = json.load(f)

        log.info(f"Processing {len(candles):,} candles from {os.path.basename(filepath)}...")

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

        for i, c in enumerate(candles):
            open_time = int(c[0])
            open_p, high, low, close, vol = float(c[1]), float(c[2]), float(c[3]), float(c[4]), float(c[5])

            vals = tracker.update(close=close, volume=vol, high=high, low=low, open_price=open_p)
            if i < 300 or not vals.is_alpha_ready:
                continue

            sig = strat.evaluate_quant_candidate(
                close=close, indicators=vals, open_price=open_p, high=high, low=low, volume=vol
            )
            if not sig:
                continue

            feat = vals.to_alpha_feature_dict()
            if not feat:
                continue

            feat["side_code"] = 1.0 if sig == "BUY" else 0.0
            feat["regime_code"] = strat.regime_to_code(strat.last_active_regime)

            net_ret = simulate_setup_outcome(candles, i, sig, config, fee_rt=0.0008, horizon_candles=96)
            feat["net_ret"] = net_ret
            feat["target"] = 1 if net_ret > 0.0002 else 0
            feat["candle_idx"] = i
            feat["entry_time"] = open_time
            feat["entry_price"] = close
            feat["signal_side"] = sig
            feat["setup_name"] = strat.last_setup_name
            samples.append(feat)

    df = pd.DataFrame(samples)
    log.info(f"Total Quant setups extracted: {len(df)} | Positive net-of-fee rate: {df['target'].mean()*100:.1f}%")
    return df


def fit_meta_ensemble(X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
    """Fits regularized Scikit-learn HistGradientBoosting + XGBoost meta-ensemble."""
    hgb = HistGradientBoostingClassifier(
        max_iter=70,
        max_depth=3,
        max_leaf_nodes=6,
        learning_rate=0.03,
        min_samples_leaf=30,
        l2_regularization=10.0,
        class_weight="balanced",
        random_state=42,
    )
    hgb.fit(X, y)

    xgb_model = None
    if HAS_XGB and XGBClassifier is not None:
        pos = max(int(np.sum(y == 1)), 1)
        neg = max(int(np.sum(y == 0)), 1)
        scale_pw = neg / pos
        xgb_model = XGBClassifier(
            n_estimators=75,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=15,
            reg_lambda=8.0,
            scale_pos_weight=scale_pw,
            eval_metric="logloss",
            random_state=42,
        )
        xgb_model.fit(X, y)

    return {
        "xgb_model": xgb_model,
        "hgb_model": hgb,
        "xgb_weight": 0.50 if xgb_model is not None else 0.0,
        "hgb_weight": 0.50 if xgb_model is not None else 1.0,
        "feature_columns": list(META_ALPHA_FEATURE_COLUMNS),
    }


def predict_ensemble(bundle: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    p_hgb = bundle["hgb_model"].predict_proba(X)[:, 1]
    if bundle.get("xgb_model") is not None:
        p_xgb = bundle["xgb_model"].predict_proba(X)[:, 1]
        return np.clip(bundle["xgb_weight"] * p_xgb + bundle["hgb_weight"] * p_hgb, 0.0, 1.0)
    return np.clip(p_hgb, 0.0, 1.0)


def train_and_export_meta_model():
    """Trains Quant + ML Meta-Classifier and writes production & OOS models + metadata."""
    cfg = BaseConfig()
    candle_files = [os.path.join(REPO_ROOT, "data", "ethusdt_5m_6months.json")]
    if not os.path.exists(candle_files[0]):
        candle_files = [
            os.path.join(REPO_ROOT, "data", "ethusdt_5m_nov08_nov22.json"),
            os.path.join(REPO_ROOT, "data", "ethusdt_5m_oct27_nov10.json"),
        ]

    with open(candle_files[0], "r") as f:
        total_candles = len(json.load(f))
    oos_candle_boundary = int(total_candles * 0.70)

    df = extract_meta_dataset(candle_files, cfg)
    if len(df) < 50:
        log.error("Insufficient Quant setups to train model.")
        return

    # Strict chronological split aligned with 70% candle boundary & 50-bar purge gap
    df_train = df[df["candle_idx"] < (oos_candle_boundary - 50)].copy().reset_index(drop=True)
    df_test = df[df["candle_idx"] >= oos_candle_boundary].copy().reset_index(drop=True)

    log.info(
        f"Chronological Split (Purge=50 bars): Train={len(df_train)} Quant setups, "
        f"Unseen 30% OOS Test={len(df_test)} Quant setups"
    )

    X_train = df_train[META_ALPHA_FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_train = df_train["target"].to_numpy(dtype=np.int64)
    X_test = df_test[META_ALPHA_FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_test = df_test["target"].to_numpy(dtype=np.int64)

    # Walk-Forward Cross Validation on Train Split
    tscv = TimeSeriesSplit(n_splits=3)
    cv_scores = []
    for fold, (tr_idx, val_idx) in enumerate(tscv.split(X_train)):
        bundle_cv = fit_meta_ensemble(X_train[tr_idx], y_train[tr_idx])
        probs = predict_ensemble(bundle_cv, X_train[val_idx])
        preds = (probs >= 0.50).astype(int)

        acc = accuracy_score(y_train[val_idx], preds)
        prec = precision_score(y_train[val_idx], preds, zero_division=0)
        rec = recall_score(y_train[val_idx], preds, zero_division=0)
        auc = roc_auc_score(y_train[val_idx], probs) if len(np.unique(y_train[val_idx])) > 1 else 0.5
        cv_scores.append({
            "fold": fold + 1,
            "accuracy": round(acc, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "auc": round(auc, 4),
        })
        log.info(f"Train Fold {fold+1} | Acc={acc*100:.1f}% | Prec={prec*100:.1f}% | Rec={rec*100:.1f}% | AUC={auc:.3f}")

    # Train OOS evaluation bundle strictly on 70% Train set
    oos_bundle = fit_meta_ensemble(X_train, y_train)
    test_probs = predict_ensemble(oos_bundle, X_test)
    test_preds = (test_probs >= 0.50).astype(int)

    test_acc = accuracy_score(y_test, test_preds)
    test_prec = precision_score(y_test, test_preds, zero_division=0)
    test_rec = recall_score(y_test, test_preds, zero_division=0)
    test_auc = roc_auc_score(y_test, test_probs) if len(np.unique(y_test)) > 1 else 0.5
    test_brier = brier_score_loss(y_test, test_probs)
    cm = confusion_matrix(y_test, test_preds).tolist()

    log.info("=== UNSEEN 30% OOS TEST RESULTS ===")
    log.info(f"Acc={test_acc*100:.1f}% | Prec={test_prec*100:.1f}% | Rec={test_rec*100:.1f}% | ROC-AUC={test_auc:.3f} | Brier={test_brier:.4f}")
    log.info(f"Confusion Matrix [TN, FP; FN, TP]: {cm}")

    model_dir = os.path.join(REPO_ROOT, "models")
    os.makedirs(model_dir, exist_ok=True)
    oos_model_path = os.path.join(model_dir, "meta_model_oos_eval.joblib")
    joblib.dump(oos_bundle, oos_model_path)

    # Fit final production bundle on full history
    X_full = df[META_ALPHA_FEATURE_COLUMNS].to_numpy(dtype=np.float32)
    y_full = df["target"].to_numpy(dtype=np.int64)
    final_bundle = fit_meta_ensemble(X_full, y_full)

    model_path = os.path.join(model_dir, "meta_model.joblib")
    joblib.dump(final_bundle, model_path)
    log.info(f"Production Quant+ML Meta-Model saved to: {model_path}")

    r = permutation_importance(final_bundle["hgb_model"], X_full, y_full, n_repeats=5, random_state=42)
    feat_imp = sorted(
        zip(META_ALPHA_FEATURE_COLUMNS, [round(float(x), 4) for x in r.importances_mean]),
        key=lambda x: x[1],
        reverse=True,
    )

    metadata = {
        "model_type": "Scikit-learn HistGradientBoosting + XGBoost Ensemble" if HAS_XGB else "Scikit-learn HistGradientBoosting",
        "framework": "Quant Multi-Regime + Marcos López de Prado Meta-Labeling (TP 1.4% / SL 0.9%)",
        "risk_parameters": {
            "tp_pct": cfg.tp_pct_min,
            "sl_pct": cfg.sl_pct,
            "breakeven_trigger_pct": cfg.breakeven_trigger_pct,
            "profit_lock_trigger_pct": cfg.profit_lock_trigger_pct,
        },
        "features": META_ALPHA_FEATURE_COLUMNS,
        "feature_importances": dict(feat_imp),
        "dataset_summary": {
            "total_candles": total_candles,
            "total_quant_setups": len(df),
            "train_samples": len(df_train),
            "test_samples": len(df_test),
            "target_positive_rate": round(float(df["target"].mean()), 4),
        },
        "train_cross_validation_scores": cv_scores,
        "out_of_sample_test_metrics": {
            "accuracy": round(test_acc, 4),
            "precision": round(test_prec, 4),
            "recall": round(test_rec, 4),
            "roc_auc": round(test_auc, 4),
            "brier_score": round(test_brier, 4),
            "confusion_matrix": cm,
        },
    }

    meta_path = os.path.join(model_dir, "model_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    log.info(f"Metadata saved to: {meta_path}")
    return metadata, df


if __name__ == "__main__":
    train_and_export_meta_model()
