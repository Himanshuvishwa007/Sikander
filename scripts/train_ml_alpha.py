"""
Sikander 2.0 ML-Native Alpha Training Pipeline.
Trains asymmetric Long & Short Ensemble Estimators (65% Regularized HistGB + 35% L2 Logistic Regression)
directly on 28 O(1) multi-timeframe microstructure, volatility, and momentum features.

Guarantees 100% live/training feature parity by using src.indicators.IndicatorTracker directly,
and enforces strict chronological Train/Test splitting with purge gaps to eliminate lookahead bias.
"""

import os
import sys
import json
import time
import logging
from typing import List, Dict, Any, Tuple
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score
from sklearn.inspection import permutation_importance
import joblib

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from config.base_config import BaseConfig
from src.indicators import IndicatorTracker, ALPHA_FEATURE_COLUMNS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("TrainMLAlpha")


def build_feature_matrix(candles: List[List[Any]], config: BaseConfig) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Extracts exact 28-feature vectors using IndicatorTracker (100% live-inference parity)."""
    t0 = time.time()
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

    n = len(candles)
    highs = np.zeros(n, dtype=np.float64)
    lows = np.zeros(n, dtype=np.float64)
    closes = np.zeros(n, dtype=np.float64)
    rows: List[Dict[str, Any]] = []

    for i, c in enumerate(candles):
        ts = int(c[0])
        o, h, l, cl, vol = float(c[1]), float(c[2]), float(c[3]), float(c[4]), float(c[5])
        highs[i] = h
        lows[i] = l
        closes[i] = cl

        vals = tracker.update(close=cl, volume=vol, high=h, low=l, open_price=o)
        if i >= 300 and vals.is_alpha_ready:
            feat = vals.to_alpha_feature_dict()
            feat["idx"] = i
            feat["ts"] = ts
            feat["close"] = cl
            rows.append(feat)

    df = pd.DataFrame(rows)
    log.info(f"Extracted {len(df):,} feature vectors ({len(ALPHA_FEATURE_COLUMNS)} features) in {time.time()-t0:.2f}s")
    return df, highs, lows, closes


def compute_trailing_payoffs(
    df: pd.DataFrame,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    tp_p: float = 0.015,
    sl_p: float = 0.010,
    be_trig: float = 0.006,
    be_buf: float = 0.0008,
    pl_trig: float = 0.010,
    pl_tgt: float = 0.004,
    horizon: int = 48,
    fee_rt: float = 0.0008
) -> pd.DataFrame:
    """Computes exact simulated Long & Short net returns (including 2-stage trailing locks and fees)."""
    t0 = time.time()
    n_c = len(highs)
    idxs = df["idx"].to_numpy(dtype=np.int64)
    n = len(idxs)
    l_ret = np.zeros(n, dtype=np.float64)
    s_ret = np.zeros(n, dtype=np.float64)

    for k in range(n):
        i = int(idxs[k])
        entry = closes[i]
        end_j = min(n_c, i + 1 + horizon)

        # LONG outcome
        tp, sl = entry * (1.0 + tp_p), entry * (1.0 - sl_p)
        ep = closes[end_j - 1]
        for j in range(i + 1, end_j):
            h, l = highs[j], lows[j]
            g = (h - entry) / entry
            if g >= pl_trig:
                sl = max(sl, entry * (1.0 + pl_tgt))
            elif g >= be_trig:
                sl = max(sl, entry * (1.0 + be_buf))
            if l <= sl:
                ep = sl
                break
            if h >= tp:
                ep = tp
                break
        l_ret[k] = (ep - entry) / entry - fee_rt

        # SHORT outcome
        tp, sl = entry * (1.0 - tp_p), entry * (1.0 + sl_p)
        ep = closes[end_j - 1]
        for j in range(i + 1, end_j):
            h, l = highs[j], lows[j]
            g = (entry - l) / entry
            if g >= pl_trig:
                sl = min(sl, entry * (1.0 - pl_tgt))
            elif g >= be_trig:
                sl = min(sl, entry * (1.0 - be_buf))
            if h >= sl:
                ep = sl
                break
            if l <= tp:
                ep = tp
                break
        s_ret[k] = (entry - ep) / entry - fee_rt

    df = df.copy()
    df["l_ret"] = l_ret
    df["s_ret"] = s_ret
    log.info(f"Labeled {n:,} exact trailing outcomes in {time.time()-t0:.2f}s")
    return df


def fit_directional_bundle(X: np.ndarray, y_long: np.ndarray, y_short: np.ndarray) -> Dict[str, Any]:
    """Fits the regularized 65% HistGB + 35% L2 Logistic Regression Long/Short ensemble."""
    gb_long = HistGradientBoostingClassifier(
        max_iter=80, max_depth=3, max_leaf_nodes=6, learning_rate=0.03,
        min_samples_leaf=80, l2_regularization=20.0, class_weight="balanced", random_state=42
    )
    gb_short = HistGradientBoostingClassifier(
        max_iter=80, max_depth=3, max_leaf_nodes=6, learning_rate=0.03,
        min_samples_leaf=80, l2_regularization=20.0, class_weight="balanced", random_state=42
    )
    lr_long = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, class_weight="balanced", max_iter=500))
    lr_short = make_pipeline(StandardScaler(), LogisticRegression(C=0.01, class_weight="balanced", max_iter=500))

    gb_long.fit(X, y_long)
    gb_short.fit(X, y_short)
    lr_long.fit(X, y_long)
    lr_short.fit(X, y_short)

    return {
        "gb_long": gb_long,
        "lr_long": lr_long,
        "gb_short": gb_short,
        "lr_short": lr_short,
        "gb_weight": 0.65,
        "lr_weight": 0.35,
        "feature_columns": list(ALPHA_FEATURE_COLUMNS),
    }


def predict_bundle_probs(bundle: Dict[str, Any], X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    gw = bundle["gb_weight"]
    lw = bundle["lr_weight"]
    pl = gw * bundle["gb_long"].predict_proba(X)[:, 1] + lw * bundle["lr_long"].predict_proba(X)[:, 1]
    ps = gw * bundle["gb_short"].predict_proba(X)[:, 1] + lw * bundle["lr_short"].predict_proba(X)[:, 1]
    return pl, ps


def fast_sim_array(
    df_slice: pd.DataFrame,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    p_l: np.ndarray,
    p_s: np.ndarray,
    th: float = 0.56,
    margin: float = 0.03,
    min_atr: float = 0.0008,
    tp_p: float = 0.015,
    sl_p: float = 0.010,
    be_trig: float = 0.006,
    be_buf: float = 0.0008,
    pl_trig: float = 0.010,
    pl_tgt: float = 0.004,
    fee_rt: float = 0.0008
) -> Dict[str, Any]:
    idxs = df_slice["idx"].to_numpy(dtype=np.int64)
    atrs = df_slice["atr_pct"].to_numpy(dtype=np.float64)
    idx_to_pos = {int(idxs[k]): k for k in range(len(idxs))}
    in_trade = False
    side = 0
    entry = tp = sl = 0.0
    cooldown = 0
    bars = 0
    trades = []

    for i in range(int(idxs[0]), int(idxs[-1]) + 1):
        h, l, cl = highs[i], lows[i], closes[i]
        if in_trade:
            bars += 1
            if side == 1:
                g = (h - entry) / entry
                if g >= pl_trig:
                    sl = max(sl, entry * (1.0 + pl_tgt))
                elif g >= be_trig:
                    sl = max(sl, entry * (1.0 + be_buf))
                if l <= sl:
                    trades.append(((sl - entry) / entry - fee_rt) * 100.0)
                    in_trade = False; cooldown = 1; continue
                elif h >= tp:
                    trades.append(((tp - entry) / entry - fee_rt) * 100.0)
                    in_trade = False; cooldown = 1; continue
            else:
                g = (entry - l) / entry
                if g >= pl_trig:
                    sl = min(sl, entry * (1.0 - pl_tgt))
                elif g >= be_trig:
                    sl = min(sl, entry * (1.0 - be_buf))
                if h >= sl:
                    trades.append(((entry - sl) / entry - fee_rt) * 100.0)
                    in_trade = False; cooldown = 1; continue
                elif l <= tp:
                    trades.append(((entry - tp) / entry - fee_rt) * 100.0)
                    in_trade = False; cooldown = 1; continue
            if bars >= 48:
                r = ((cl - entry) / entry if side == 1 else (entry - cl) / entry) - fee_rt
                trades.append(r * 100.0)
                in_trade = False; cooldown = 1; continue

        if cooldown > 0:
            cooldown -= 1
            continue

        k = idx_to_pos.get(i)
        if k is None or atrs[k] < min_atr:
            continue
        pl, ps = p_l[k], p_s[k]
        sig = 1 if (pl >= th and pl - ps >= margin) else (2 if (ps >= th and ps - pl >= margin) else 0)
        if sig:
            in_trade = True; side = sig; entry = cl; bars = 0
            tp = entry * (1.0 + tp_p) if sig == 1 else entry * (1.0 - tp_p)
            sl = entry * (1.0 - sl_p) if sig == 1 else entry * (1.0 + sl_p)

    wins = sum(1 for x in trades if x > 0)
    return {
        "trades": len(trades),
        "wins": wins,
        "losses": len(trades) - wins,
        "win_rate": round((wins / len(trades) * 100.0) if trades else 0.0, 2),
        "net_return_pct": round(float(sum(trades)), 2),
    }


def train_and_export_alpha_model():
    cfg = BaseConfig()
    dataset_path = os.path.join(REPO_ROOT, "data", "ethusdt_5m_6months.json")
    with open(dataset_path, "r") as f:
        candles = json.load(f)

    log.info(f"Loaded {len(candles):,} candles from {os.path.basename(dataset_path)}")
    df, highs, lows, closes = build_feature_matrix(candles, cfg)
    df = compute_trailing_payoffs(
        df, highs, lows, closes,
        tp_p=cfg.tp_pct_min, sl_p=cfg.sl_pct,
        be_trig=cfg.breakeven_trigger_pct, be_buf=cfg.breakeven_buffer_pct,
        pl_trig=cfg.profit_lock_trigger_pct, pl_tgt=cfg.profit_lock_target_pct,
        horizon=48, fee_rt=0.0008
    )

    # 70% Train / 50-bar Purge Gap / 30% Unseen OOS Holdout
    split_idx = int(len(df) * 0.70)
    df_train = df.iloc[:split_idx - 50].copy().reset_index(drop=True)
    df_test = df.iloc[split_idx:].copy().reset_index(drop=True)

    X_train = df_train[ALPHA_FEATURE_COLUMNS].values
    y_train_l = (df_train["l_ret"].values > 0.002).astype(int)
    y_train_s = (df_train["s_ret"].values > 0.002).astype(int)

    X_test = df_test[ALPHA_FEATURE_COLUMNS].values
    y_test_l = (df_test["l_ret"].values > 0.002).astype(int)
    y_test_s = (df_test["s_ret"].values > 0.002).astype(int)

    # 1. Walk-Forward Cross Validation on Train split
    tscv = TimeSeriesSplit(n_splits=3)
    cv_results = []
    for fold, (ti, vi) in enumerate(tscv.split(X_train)):
        ti_p = ti[:-50]
        if len(ti_p) < 500:
            continue
        bundle_cv = fit_directional_bundle(X_train[ti_p], y_train_l[ti_p], y_train_s[ti_p])
        pl_v, ps_v = predict_bundle_probs(bundle_cv, X_train[vi])
        sim_v = fast_sim_array(df_train.iloc[vi], highs, lows, closes, pl_v, ps_v, th=0.56)
        cv_results.append({"fold": fold + 1, **sim_v})
        log.info(f"CV Fold {fold+1} | Trades={sim_v['trades']} | WR={sim_v['win_rate']}% | NetRet(after fee)={sim_v['net_return_pct']:+.2f}%")

    # 2. Train OOS Evaluation Model (Strictly 70% Train -> Never sees Test 30%)
    oos_bundle = fit_directional_bundle(X_train, y_train_l, y_train_s)
    pl_te, ps_te = predict_bundle_probs(oos_bundle, X_test)
    auc_l = roc_auc_score(y_test_l, pl_te)
    auc_s = roc_auc_score(y_test_s, ps_te)
    oos_sim_56 = fast_sim_array(df_test, highs, lows, closes, pl_te, ps_te, th=0.56)
    oos_sim_57 = fast_sim_array(df_test, highs, lows, closes, pl_te, ps_te, th=0.57)
    log.info(f"=== UNSEEN 30% OOS TEST (Oct 01 - Nov 24) | AUC_L={auc_l:.3f} AUC_S={auc_s:.3f} ===")
    log.info(f"OOS th=0.56 | Trades={oos_sim_56['trades']} | WR={oos_sim_56['win_rate']}% | NetRet(after fee)={oos_sim_56['net_return_pct']:+.2f}%")
    log.info(f"OOS th=0.57 | Trades={oos_sim_57['trades']} | WR={oos_sim_57['win_rate']}% | NetRet(after fee)={oos_sim_57['net_return_pct']:+.2f}%")

    model_dir = os.path.join(REPO_ROOT, "models")
    os.makedirs(model_dir, exist_ok=True)
    oos_model_path = os.path.join(model_dir, "ml_alpha_oos_eval.joblib")
    joblib.dump(oos_bundle, oos_model_path)
    log.info(f"Saved leak-free OOS evaluation bundle to: {oos_model_path}")

    # 3. Train Full Production Model (All 52,500 candles up to Nov 24 for EC2 Live)
    X_full = df[ALPHA_FEATURE_COLUMNS].values
    y_full_l = (df["l_ret"].values > 0.002).astype(int)
    y_full_s = (df["s_ret"].values > 0.002).astype(int)
    prod_bundle = fit_directional_bundle(X_full, y_full_l, y_full_s)

    prod_model_path = os.path.join(model_dir, "ml_alpha_model.joblib")
    joblib.dump(prod_bundle, prod_model_path)
    log.info(f"Saved live production ML Alpha bundle to: {prod_model_path}")

    # Permutation importance on OOS test set (honest generalization importance!)
    imp_l = permutation_importance(oos_bundle["gb_long"], X_test, y_test_l, n_repeats=3, random_state=42)
    imp_s = permutation_importance(oos_bundle["gb_short"], X_test, y_test_s, n_repeats=3, random_state=42)
    combined_imp = (imp_l.importances_mean + imp_s.importances_mean) / 2.0
    feat_imp = sorted(zip(ALPHA_FEATURE_COLUMNS, [round(float(x), 5) for x in combined_imp]), key=lambda x: x[1], reverse=True)

    metadata = {
        "architecture": "Sikander 2.0 ML-Native Direct Alpha Ensemble",
        "estimators": "65% HistGradientBoosting + 35% L2 Logistic Regression (Asymmetric Long/Short)",
        "feature_count": len(ALPHA_FEATURE_COLUMNS),
        "features": ALPHA_FEATURE_COLUMNS,
        "oos_feature_importances": dict(feat_imp),
        "dataset_summary": {
            "total_candles": len(candles),
            "warm_samples": len(df),
            "train_samples": len(df_train),
            "purge_gap_bars": 50,
            "test_samples": len(df_test),
        },
        "walk_forward_cv_th_056": cv_results,
        "out_of_sample_metrics": {
            "auc_long": round(float(auc_l), 4),
            "auc_short": round(float(auc_s), 4),
            "oos_backtest_th_056": oos_sim_56,
            "oos_backtest_th_057": oos_sim_57,
            "fee_assumed_roundtrip_pct": 0.08,
        },
    }
    meta_path = os.path.join(model_dir, "ml_alpha_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)
    log.info(f"Saved ML Alpha metadata to: {meta_path}")
    return metadata


if __name__ == "__main__":
    train_and_export_alpha_model()
