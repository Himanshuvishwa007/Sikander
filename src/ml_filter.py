import os
import logging
from typing import Dict, Any, Optional, Tuple, List
import numpy as np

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

class MLMetaFilter:
    """
    Quantitative Machine Learning Meta-Filter.
    Evaluates candidate trade signals from the rules-based engine and estimates
    the probability of achieving Take Profit before Stop Loss under current market conditions.
    """
    def __init__(self, model_path: str = "models/meta_model.joblib", default_threshold: float = 0.60):
        self.model_path = model_path
        self.default_threshold = default_threshold
        self.model = None
        self.is_loaded = False
        self._load_model()

    def _load_model(self) -> None:
        """Attempts to load serialized LightGBM model from disk."""
        if not os.path.exists(self.model_path):
            # Check relative to repo root
            repo_root = os.path.dirname(os.path.dirname(__file__))
            alt_path = os.path.join(repo_root, self.model_path)
            if os.path.exists(alt_path):
                self.model_path = alt_path

        if os.path.exists(self.model_path):
            try:
                import joblib
                self.model = joblib.load(self.model_path)
                self.is_loaded = True
                log.info(f"Loaded ML Meta-Model from: {self.model_path}")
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
        side: str
    ) -> Optional[np.ndarray]:
        """Converts indicator values into the exact ordered feature vector expected by the model."""
        if not hasattr(indicators, "to_feature_dict"):
            return None

        feat_dict = indicators.to_feature_dict(close, volume)
        if not feat_dict:
            return None

        feat_dict["side_code"] = 1.0 if side.upper() == "BUY" else 0.0

        try:
            vec = [float(feat_dict[col]) for col in FEATURE_COLUMNS]
            return np.array(vec, dtype=np.float32).reshape(1, -1)
        except KeyError as ke:
            log.error(f"Missing required ML feature: {ke}")
            return None

    def evaluate_trade(
        self,
        indicators: Any,
        close: float,
        volume: float,
        side: str,
        threshold: Optional[float] = None
    ) -> Tuple[bool, float, str]:
        """
        Evaluates whether candidate trade meets the ML confidence threshold.
        Returns: (is_permitted, confidence_score, explanation_str)
        """
        th = threshold if threshold is not None else self.default_threshold

        if not self.is_loaded or self.model is None:
            return True, 1.0, "PASSTHROUGH (No model loaded)"

        features = self.extract_features(indicators, close, volume, side)
        if features is None:
            return True, 0.5, "PASSTHROUGH (Incomplete indicator features)"

        try:
            # Predict class 1 probability (probability of hitting Take Profit)
            probs = self.model.predict_proba(features)[0]
            confidence = float(probs[1])

            if confidence >= th:
                return True, confidence, f"APPROVED (Confidence: {confidence*100:.1f}% >= {th*100:.1f}%)"
            else:
                return False, confidence, f"REJECTED (Confidence: {confidence*100:.1f}% < {th*100:.1f}%)"
        except Exception as e:
            log.error(f"ML inference error: {e}")
            return True, 0.5, f"ERROR_FALLBACK ({e})"
