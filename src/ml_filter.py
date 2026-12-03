import os
import logging
from typing import Dict, Any, Optional, Tuple, List
import numpy as np

from src.indicators import ALPHA_FEATURE_COLUMNS

log = logging.getLogger("Sikander.MLFilter")

FEATURE_COLUMNS = [
    "rsi",
    "adx",
    "atr_pct",
    "vwap_delta_atr",
    "upper_dist_atr",
    "lower_dist_atr",
    "band_width_pct",
    "ema_fast_dist_atr",
    "ema_slow_dist_atr",
    "ema_macro_dist_atr",
    "ema_slope_norm",
    "side_code",  # 1 for BUY, 0 for SELL
]

COMPACT_META_FEATURE_COLUMNS = [
    "atr_pct",
    "rsi",
    "adx",
    "atr_ratio",
    "vwap_zscore",
    "ema_slow_dist_atr",
    "ret_48_atr",
    "side_code",
]

META_ALPHA_FEATURE_COLUMNS = list(ALPHA_FEATURE_COLUMNS) + ["side_code", "regime_code"]


class MLMetaFilter:
    """
    Quantitative Machine Learning Meta-Filter (Scikit-learn / XGBoost Meta-Labeling).
    Evaluates candidate trade signals from the Quant Rules Engine and estimates
    the probability of achieving Take Profit (+1.4%) before Stop Loss (-0.9%).
    """

    def __init__(self, model_path: str = "models/meta_model.joblib", default_threshold: float = 0.48):
        self.model_path = model_path
        self.default_threshold = default_threshold
        self.model: Any = None
        self.xgb_model: Any = None
        self.hgb_model: Any = None
        self.lr_model: Any = None
        self.xgb_weight: float = 0.5
        self.hgb_weight: float = 0.0
        self.lr_weight: float = 0.5
        self.feature_columns: List[str] = list(FEATURE_COLUMNS)
        self.is_loaded = False
        self._load_model()

    def _load_model(self) -> None:
        """Loads serialized Scikit-learn / XGBoost meta-model or ensemble bundle from disk."""
        if not os.path.exists(self.model_path):
            repo_root = os.path.dirname(os.path.dirname(__file__))
            alt_path = os.path.join(repo_root, self.model_path)
            if os.path.exists(alt_path):
                self.model_path = alt_path

        if os.path.exists(self.model_path):
            try:
                import joblib
                loaded = joblib.load(self.model_path)
                if isinstance(loaded, dict) and any(k in loaded for k in ("xgb_model", "hgb_model", "lr_model")):
                    self.xgb_model = loaded.get("xgb_model")
                    self.hgb_model = loaded.get("hgb_model")
                    self.lr_model = loaded.get("lr_model")
                    self.xgb_weight = float(loaded.get("xgb_weight", 0.5 if self.xgb_model else 0.0))
                    self.hgb_weight = float(loaded.get("hgb_weight", 0.5 if self.hgb_model else 0.0))
                    self.lr_weight = float(loaded.get("lr_weight", 0.5 if self.lr_model else 0.0))
                    self.feature_columns = list(loaded.get("feature_columns", COMPACT_META_FEATURE_COLUMNS))
                    self.model = self.xgb_model or self.lr_model or self.hgb_model
                else:
                    self.model = loaded
                    self.feature_columns = list(FEATURE_COLUMNS)
                self.is_loaded = self.model is not None
                log.info(f"Loaded ML Meta-Model from: {self.model_path} ({len(self.feature_columns)} features)")
            except Exception as e:
                log.warning(f"Could not load ML Meta-Model from {self.model_path}: {e}")
                self.is_loaded = False
        else:
            log.warning(f"ML Meta-Model file not found at: {self.model_path} (Filter will passthrough until trained)")
            self.is_loaded = False

    def extract_features(
        self,
        indicators: Any,
        close: float,
        volume: float,
        side: str,
        regime_code: float = 0.0,
    ) -> Optional[np.ndarray]:
        """Converts indicator values into the exact ordered feature vector expected by the loaded model."""
        if indicators is None:
            return None

        feat_dict: Dict[str, float] = {}
        if set(self.feature_columns) == set(FEATURE_COLUMNS):
            if not hasattr(indicators, "to_feature_dict"):
                return None
            feat_dict = indicators.to_feature_dict(close, volume)
        else:
            if hasattr(indicators, "to_alpha_feature_dict"):
                feat_dict = indicators.to_alpha_feature_dict()
            if not feat_dict and hasattr(indicators, "to_feature_dict"):
                feat_dict = indicators.to_feature_dict(close, volume)

        if not feat_dict:
            return None

        feat_dict["side_code"] = 1.0 if side.upper() == "BUY" else 0.0
        feat_dict["regime_code"] = float(regime_code)

        try:
            vec = [float(feat_dict[col]) for col in self.feature_columns]
            arr = np.array(vec, dtype=np.float32).reshape(1, -1)
            if not np.all(np.isfinite(arr)):
                return None
            return arr
        except KeyError as ke:
            log.error(f"Missing required ML feature: {ke}")
            return None

    def _predict_proba_matrix(self, X: np.ndarray) -> np.ndarray:
        """Predicts class-1 probabilities using single estimator or Scikit-learn + XGBoost ensemble."""
        weighted_sum = np.zeros(len(X), dtype=np.float64)
        total_w = 0.0
        if self.xgb_model is not None and self.xgb_weight > 0:
            weighted_sum += self.xgb_weight * self.xgb_model.predict_proba(X)[:, 1]
            total_w += self.xgb_weight
        if self.lr_model is not None and self.lr_weight > 0:
            weighted_sum += self.lr_weight * self.lr_model.predict_proba(X)[:, 1]
            total_w += self.lr_weight
        if self.hgb_model is not None and self.hgb_weight > 0:
            weighted_sum += self.hgb_weight * self.hgb_model.predict_proba(X)[:, 1]
            total_w += self.hgb_weight

        if total_w > 0:
            return np.clip(weighted_sum / total_w, 0.0, 1.0)
        return np.clip(self.model.predict_proba(X)[:, 1], 0.0, 1.0)

    def evaluate_trade(
        self,
        indicators: Any,
        close: float,
        volume: float,
        side: str,
        threshold: Optional[float] = None,
        regime_code: float = 0.0,
    ) -> Tuple[bool, float, str]:
        """
        Evaluates whether a Quant candidate trade meets the ML confidence threshold.
        Returns: (is_permitted, confidence_score, explanation_str)
        """
        th = threshold if threshold is not None else self.default_threshold

        if not self.is_loaded or self.model is None:
            return True, 1.0, "PASSTHROUGH (No model loaded)"

        features = self.extract_features(indicators, close, volume, side, regime_code=regime_code)
        if features is None:
            return True, 0.5, "PASSTHROUGH (Incomplete indicator features)"

        try:
            confidence = float(self._predict_proba_matrix(features)[0])
            if confidence >= th:
                return True, confidence, f"APPROVED (ML={confidence*100:.1f}% >= {th*100:.1f}%)"
            return False, confidence, f"REJECTED (ML={confidence*100:.1f}% < {th*100:.1f}%)"
        except Exception as e:
            log.error(f"ML inference error: {e}")
            return True, 0.5, f"ERROR_FALLBACK ({e})"

    def evaluate_batch(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        """Vectorized batch probability prediction for fast backtest simulation."""
        if not self.is_loaded or self.model is None:
            return np.ones(len(X), dtype=np.float64)
        return self._predict_proba_matrix(X)
