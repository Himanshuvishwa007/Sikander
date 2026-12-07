"""
ML Engine — LightGBM Meta-Labeling + Probability Calibration (Isotonic / Sigmoid).
Evaluates candidate microstructure setups to output well-calibrated win probabilities
and calibrated Expected Edge (bps), with seamless Scikit-learn HistGradientBoosting
fallback when native lib_lightgbm is unavailable on the host OS.
"""

import os
import logging
from collections import deque
from dataclasses import dataclass
from typing import Dict, Any, Optional, List, Tuple
import numpy as np
import joblib

from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import brier_score_loss, roc_auc_score

try:
    from lightgbm import LGBMClassifier  # noqa: F401
    HAS_LGBM = True
except Exception:
    LGBMClassifier = None
    HAS_LGBM = False

from src.microstructure.features import MICROSTRUCTURE_FEATURE_COLUMNS

log = logging.getLogger("Sikander.ML")

CONTEXT_ML_COLUMNS: List[str] = [
    "momentum_1m_bps",
    "rsi_1m",
    "ema_bias_1m_bps",
    "adx_5m",
    "atr_5m_bps",
    "realized_vol_5m_bps",
    "regime_5m_code",
    "trend_15m_bias",
    "vwap_zscore_15m",
]

SIGNAL_META_COLUMNS: List[str] = [
    "side_code",
    "source_code",
    "raw_score",
    "raw_expected_edge_bps",
]

MICROSTRUCTURE_ML_COLUMNS: List[str] = list(MICROSTRUCTURE_FEATURE_COLUMNS) + CONTEXT_ML_COLUMNS + SIGNAL_META_COLUMNS

SIGNAL_SOURCE_CODES: Dict[str, float] = {
    "MOMENTUM_FLOW": 0.0,
    "ORDERBOOK_MEAN_REV": 1.0,
    "STAT_ZSCORE_MICRO": 2.0,
}


@dataclass(frozen=True)
class MLPredictionResult:
    probability: float
    expected_edge_bps: float
    approved: bool
    calibrated: bool
    reason: str


class LightGBMMetaEngine:
    """
    Production LightGBM + CalibratedClassifierCV inference & training wrapper.
    Tracks online Brier score across realized outcomes to monitor calibration health.
    """

    def __init__(self, model_path: str = "models/lgbm_meta_model.joblib", default_threshold: float = 0.54):
        self.model_path = model_path
        self.default_threshold = float(default_threshold)
        self.model: Any = None
        self.backend_name: str = "unloaded"
        self.feature_columns: List[str] = list(MICROSTRUCTURE_ML_COLUMNS)
        self.calibration_method: str = "isotonic"
        self.is_loaded: bool = False
        self._live_outcomes: deque = deque(maxlen=200)   # (prob, y_true)
        self._load_model()

    def _load_model(self) -> None:
        if not os.path.exists(self.model_path):
            repo_root = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
            alt = os.path.join(repo_root, self.model_path)
            if os.path.exists(alt):
                self.model_path = alt

        if os.path.exists(self.model_path):
            try:
                bundle = joblib.load(self.model_path)
                if isinstance(bundle, dict):
                    self.model = bundle.get("model")
                    self.feature_columns = list(bundle.get("feature_columns", MICROSTRUCTURE_ML_COLUMNS))
                    self.backend_name = str(bundle.get("backend", "lightgbm"))
                    self.calibration_method = str(bundle.get("calibration_method", "isotonic"))
                else:
                    self.model = bundle
                    self.backend_name = "custom"
                self.is_loaded = self.model is not None
                log.info(f"[ML] Loaded calibrated model ({self.backend_name}, {self.calibration_method}) from {self.model_path}")
            except Exception as e:
                hint = ""
                if "libgomp" in str(e):
                    hint = " (Ubuntu/Debian fix: sudo apt-get update && sudo apt-get install -y libgomp1 — using heuristic passthrough meanwhile)"
                log.warning(f"[ML] Failed loading model at {self.model_path}: {e}{hint}")
                self.is_loaded = False
        else:
            log.info(f"[ML] No trained LGBM bundle at {self.model_path} — running in heuristic calibration passthrough")
            self.is_loaded = False

    @staticmethod
    def build_feature_vector(
        micro_feats: Dict[str, float],
        context_feats: Dict[str, float],
        side: str,
        source: str,
        raw_score: float,
        raw_expected_edge_bps: float,
        columns: Optional[List[str]] = None,
    ) -> Optional[np.ndarray]:
        merged: Dict[str, float] = {}
        merged.update(micro_feats)
        merged.update(context_feats)
        merged["side_code"] = 1.0 if side.upper() == "BUY" else 0.0
        merged["source_code"] = SIGNAL_SOURCE_CODES.get(source, 9.0)
        merged["raw_score"] = float(raw_score)
        merged["raw_expected_edge_bps"] = float(raw_expected_edge_bps)

        cols = columns or MICROSTRUCTURE_ML_COLUMNS
        try:
            vec = [float(merged.get(c, 0.0)) for c in cols]
            arr = np.array(vec, dtype=np.float32).reshape(1, -1)
            if not np.all(np.isfinite(arr)):
                return None
            return arr
        except Exception:
            return None

    def evaluate_candidate(
        self,
        micro_feats: Dict[str, float],
        context_feats: Dict[str, float],
        side: str,
        source: str,
        raw_score: float,
        raw_expected_edge_bps: float,
        tp_bps: float = 18.0,
        sl_bps: float = 12.0,
        threshold: Optional[float] = None,
    ) -> MLPredictionResult:
        th = self.default_threshold if threshold is None else float(threshold)

        if not self.is_loaded or self.model is None:
            # Deterministic smooth prior when LightGBM model hasn't been trained on ticks yet
            heur_prob = float(np.clip(0.50 + 0.14 * np.tanh(raw_score), 0.35, 0.85))
            return MLPredictionResult(
                probability=heur_prob,
                expected_edge_bps=float(raw_expected_edge_bps),
                approved=True,
                calibrated=False,
                reason=f"PASSTHROUGH_PRIOR (P={heur_prob*100:.1f}%, Edge={raw_expected_edge_bps:.2f}bps)",
            )

        X = self.build_feature_vector(
            micro_feats=micro_feats,
            context_feats=context_feats,
            side=side,
            source=source,
            raw_score=raw_score,
            raw_expected_edge_bps=raw_expected_edge_bps,
            columns=self.feature_columns,
        )
        if X is None:
            return MLPredictionResult(0.5, 0.0, False, True, "INVALID_FEATURE_VECTOR")

        prob = float(np.clip(self.model.predict_proba(X)[0][1], 0.01, 0.99))
        exp_edge = prob * float(tp_bps) - (1.0 - prob) * float(sl_bps)
        approved = prob >= th
        tag = "APPROVED" if approved else "VETOED"
        return MLPredictionResult(
            probability=prob,
            expected_edge_bps=exp_edge,
            approved=approved,
            calibrated=True,
            reason=f"{tag} ({self.backend_name}/{self.calibration_method} P={prob*100:.1f}% Edge={exp_edge:+.2f}bps)",
        )

    def record_outcome(self, predicted_prob: float, won: bool) -> None:
        self._live_outcomes.append((float(predicted_prob), 1 if won else 0))

    def calibration_stats(self) -> Dict[str, Any]:
        if len(self._live_outcomes) < 10:
            return {"samples": len(self._live_outcomes), "brier": None, "auc": None}
        probs = np.array([p for p, _ in self._live_outcomes], dtype=np.float64)
        ys = np.array([y for _, y in self._live_outcomes], dtype=np.int64)
        brier = float(brier_score_loss(ys, probs))
        auc = float(roc_auc_score(ys, probs)) if len(np.unique(ys)) > 1 else None
        return {"samples": len(self._live_outcomes), "brier": round(brier, 4), "auc": round(auc, 4) if auc is not None else None}

    @classmethod
    def fit_calibrated_classifier(
        cls,
        X: np.ndarray,
        y: np.ndarray,
        calibration_method: str = "sigmoid",
        n_splits: int = 3,
    ) -> Tuple[Any, str]:
        """
        Trains a regularized LightGBM classifier (or sklearn HistGradientBoosting fallback)
        wrapped in TimeSeriesSplit CalibratedClassifierCV so output probabilities are calibrated.
        """
        if HAS_LGBM and LGBMClassifier is not None:
            base = LGBMClassifier(
                n_estimators=120,
                max_depth=3,
                num_leaves=7,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                min_child_samples=max(5, len(X) // 30),
                reg_lambda=5.0,
                random_state=42,
                verbose=-1,
            )
            backend = "lightgbm"
        else:
            base = HistGradientBoostingClassifier(
                max_iter=120,
                max_depth=3,
                learning_rate=0.05,
                min_samples_leaf=max(5, len(X) // 30),
                l2_regularization=5.0,
                random_state=42,
            )
            backend = "hist_gradient_boosting"

        eff_splits = max(2, min(n_splits, len(X) // 15))
        if len(X) >= 40 and eff_splits >= 2:
            cv = TimeSeriesSplit(n_splits=eff_splits)
            cal = CalibratedClassifierCV(estimator=base, method=calibration_method, cv=cv)
            cal.fit(X, y)
            return cal, backend

        base.fit(X, y)
        return base, backend

    @classmethod
    def save_bundle(
        cls,
        output_path: str,
        model: Any,
        backend: str,
        calibration_method: str = "sigmoid",
        feature_columns: Optional[List[str]] = None,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        parent = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(parent, exist_ok=True)
        joblib.dump(
            {
                "model": model,
                "backend": backend,
                "calibration_method": calibration_method,
                "feature_columns": list(feature_columns or MICROSTRUCTURE_ML_COLUMNS),
                "metrics": metrics or {},
            },
            output_path,
        )
