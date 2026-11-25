"""
ML-Native Direct Directional Alpha Signal Engine (Sikander 2.0).
Evaluates every eligible market state directly using an ensemble of regularized
Histogram Gradient Boosting + L2 Logistic Regression models trained on
28 multi-timeframe microstructure, volatility, and momentum features.
"""

import os
import logging
from dataclasses import dataclass
from typing import Dict, Any, Optional, List
import numpy as np

from src.indicators import ALPHA_FEATURE_COLUMNS

log = logging.getLogger("Sikander.MLSignal")


@dataclass
class MLPrediction:
    """Output of the ML-Native Directional Alpha Engine."""
    signal: Optional[str]    # "BUY", "SELL", or None
    p_long: float
    p_short: float
    confidence: float
    reason: str


class MLDirectionalModel:
    """
    Direct ML Signal Engine replacing legacy rule-based entry triggers.
    Maintains asymmetric Long & Short ensemble estimators (65% HistGB + 35% L2 LogReg)
    and outputs BUY/SELL/HOLD directly from current market geometry.
    """
    def __init__(
        self,
        model_path: str = "models/ml_alpha_model.joblib",
        default_threshold: float = 0.56,
        edge_margin: float = 0.03,
        min_atr_pct: float = 0.0008
    ):
        self.model_path = model_path
        self.default_threshold = default_threshold
        self.edge_margin = edge_margin
        self.min_atr_pct = min_atr_pct

        self.feature_columns: List[str] = list(ALPHA_FEATURE_COLUMNS)
        self.gb_long: Any = None
        self.lr_long: Any = None
        self.gb_short: Any = None
        self.lr_short: Any = None
        self.gb_weight: float = 0.65
        self.lr_weight: float = 0.35
        self.is_loaded: bool = False
        self._load_model()

    def _load_model(self) -> None:
        """Loads the serialized ML Alpha ensemble bundle from disk."""
        resolved_path = self.model_path
        if not os.path.exists(resolved_path):
            repo_root = os.path.dirname(os.path.dirname(__file__))
            alt_path = os.path.join(repo_root, self.model_path)
            if os.path.exists(alt_path):
                resolved_path = alt_path

        if os.path.exists(resolved_path):
            try:
                import joblib
                bundle = joblib.load(resolved_path)
                if isinstance(bundle, dict) and "gb_long" in bundle and "gb_short" in bundle:
                    self.gb_long = bundle["gb_long"]
                    self.lr_long = bundle.get("lr_long")
                    self.gb_short = bundle["gb_short"]
                    self.lr_short = bundle.get("lr_short")
                    self.gb_weight = float(bundle.get("gb_weight", 0.65))
                    self.lr_weight = float(bundle.get("lr_weight", 0.35))
                    self.feature_columns = list(bundle.get("feature_columns", ALPHA_FEATURE_COLUMNS))
                    self.model_path = resolved_path
                    self.is_loaded = True
                    log.info(f"Loaded ML-Native Alpha Ensemble from: {self.model_path}")
                else:
                    log.warning(f"Unrecognized model bundle format at {resolved_path}")
                    self.is_loaded = False
            except Exception as e:
                log.warning(f"Failed to load ML Alpha model from {resolved_path}: {e}")
                self.is_loaded = False
        else:
            log.warning(f"ML Alpha model not found at: {resolved_path} (Engine will output HOLD until trained)")
            self.is_loaded = False

    def extract_feature_vector(self, indicators: Any) -> Optional[np.ndarray]:
        """Extracts ordered 28-feature numpy array for inference."""
        if not hasattr(indicators, "to_alpha_feature_dict"):
            return None

        feat_dict = indicators.to_alpha_feature_dict()
        if not feat_dict:
            return None

        try:
            vec = [float(feat_dict[col]) for col in self.feature_columns]
            arr = np.array(vec, dtype=np.float64).reshape(1, -1)
            if not np.all(np.isfinite(arr)):
                return None
            return arr
        except KeyError as ke:
            log.error(f"Missing required ML Alpha feature: {ke}")
            return None

    def predict_probabilities(self, indicators: Any) -> Optional[tuple]:
        """Returns (p_long, p_short) ensemble probabilities or None if unavailable."""
        if not self.is_loaded or self.gb_long is None or self.gb_short is None:
            return None

        vec = self.extract_feature_vector(indicators)
        if vec is None:
            return None

        gb_l_prob = float(self.gb_long.predict_proba(vec)[0][1])
        gb_s_prob = float(self.gb_short.predict_proba(vec)[0][1])

        if self.lr_long is not None and self.lr_short is not None:
            lr_l_prob = float(self.lr_long.predict_proba(vec)[0][1])
            lr_s_prob = float(self.lr_short.predict_proba(vec)[0][1])
            p_long = self.gb_weight * gb_l_prob + self.lr_weight * lr_l_prob
            p_short = self.gb_weight * gb_s_prob + self.lr_weight * lr_s_prob
        else:
            p_long = gb_l_prob
            p_short = gb_s_prob

        return float(np.clip(p_long, 0.0, 1.0)), float(np.clip(p_short, 0.0, 1.0))

    def predict_batch(self, X: np.ndarray) -> tuple:
        """Vectorized batch prediction for fast historical backtesting (returns p_long_arr, p_short_arr)."""
        if not self.is_loaded or self.gb_long is None or self.gb_short is None:
            n = len(X)
            return np.full(n, 0.5), np.full(n, 0.5)

        gb_l = self.gb_long.predict_proba(X)[:, 1]
        gb_s = self.gb_short.predict_proba(X)[:, 1]

        if self.lr_long is not None and self.lr_short is not None:
            lr_l = self.lr_long.predict_proba(X)[:, 1]
            lr_s = self.lr_short.predict_proba(X)[:, 1]
            pl = self.gb_weight * gb_l + self.lr_weight * lr_l
            ps = self.gb_weight * gb_s + self.lr_weight * lr_s
        else:
            pl, ps = gb_l, gb_s

        return np.clip(pl, 0.0, 1.0), np.clip(ps, 0.0, 1.0)

    def decide_from_probs(
        self,
        p_long: float,
        p_short: float,
        atr_pct: float,
        threshold: Optional[float] = None,
        edge_margin: Optional[float] = None
    ) -> MLPrediction:
        """Shared directional decision rule used by both single-bar live inference and batch backtesting."""
        th = threshold if threshold is not None else self.default_threshold
        margin = edge_margin if edge_margin is not None else self.edge_margin

        if atr_pct < self.min_atr_pct:
            return MLPrediction(None, p_long, p_short, 0.0, f"DEAD_VOLATILITY (ATR%={atr_pct*100:.3f}% < {self.min_atr_pct*100:.3f}%)")

        if p_long >= th and (p_long - p_short) >= margin:
            return MLPrediction(
                signal="BUY",
                p_long=p_long,
                p_short=p_short,
                confidence=p_long,
                reason=f"ML_BUY (P_L={p_long*100:.1f}% >= {th*100:.1f}%, P_S={p_short*100:.1f}%)"
            )
        elif p_short >= th and (p_short - p_long) >= margin:
            return MLPrediction(
                signal="SELL",
                p_long=p_long,
                p_short=p_short,
                confidence=p_short,
                reason=f"ML_SELL (P_S={p_short*100:.1f}% >= {th*100:.1f}%, P_L={p_long*100:.1f}%)"
            )

        best_p = max(p_long, p_short)
        return MLPrediction(
            signal=None,
            p_long=p_long,
            p_short=p_short,
            confidence=best_p,
            reason=f"HOLD (P_L={p_long*100:.1f}%, P_S={p_short*100:.1f}%, th={th*100:.1f}%)"
        )

    def predict_action(
        self,
        indicators: Any,
        threshold: Optional[float] = None,
        edge_margin: Optional[float] = None
    ) -> MLPrediction:
        """
        Directly decides BUY, SELL, or HOLD from ML probability surfaces.
        Evaluates all market states (including explosive volatile moves) without rigid rule gates.
        """
        if not self.is_loaded:
            return MLPrediction(None, 0.5, 0.5, 0.0, "MODEL_NOT_LOADED")

        feat_dict = indicators.to_alpha_feature_dict() if hasattr(indicators, "to_alpha_feature_dict") else {}
        if not feat_dict:
            return MLPrediction(None, 0.5, 0.5, 0.0, "WARMING_UP")

        atr_pct = feat_dict.get("atr_pct", 0.0)
        if atr_pct < self.min_atr_pct:
            return MLPrediction(None, 0.5, 0.5, 0.0, f"DEAD_VOLATILITY (ATR%={atr_pct*100:.3f}% < {self.min_atr_pct*100:.3f}%)")

        probs = self.predict_probabilities(indicators)
        if probs is None:
            return MLPrediction(None, 0.5, 0.5, 0.0, "INCOMPLETE_FEATURES")

        p_long, p_short = probs
        return self.decide_from_probs(
            p_long=p_long,
            p_short=p_short,
            atr_pct=atr_pct,
            threshold=threshold,
            edge_margin=edge_margin
        )
