import os
from dataclasses import dataclass
from config.base_config import BaseConfig, load_dotenv_file

@dataclass
class ProdConfig(BaseConfig):
    """Production environment configuration (Live Binance Futures execution, strict guards)."""
    app_env: str = "prod"
    trading_mode: str = "live"
    base_url: str = "https://fapi.binance.com"
    ws_base_url: str = "wss://fstream.binance.com/ws"
    ml_confidence_threshold: float = 0.57  # Slightly stricter threshold for live capital

    @classmethod
    def from_env(cls) -> "ProdConfig":
        env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "environments", ".env.prod")
        load_dotenv_file(env_path)

        cfg = cls()
        cfg.symbols = [os.getenv("SYMBOL", "ETHUSDT").upper()]
        cfg.interval = os.getenv("INTERVAL", "5m")
        cfg.strategy_mode = os.getenv("STRATEGY_MODE", "ml_alpha").lower()
        cfg.trading_mode = os.getenv("TRADING_MODE", "live").lower()
        cfg.leverage = int(os.getenv("LEVERAGE", "3"))

        cfg.tp_pct_min = float(os.getenv("TP_PCT", "0.015"))
        cfg.sl_pct = float(os.getenv("SL_PCT", "0.010"))
        cfg.breakeven_trigger_pct = float(os.getenv("BREAKEVEN_TRIGGER_PCT", "0.006"))
        cfg.breakeven_buffer_pct = float(os.getenv("BREAKEVEN_BUFFER_PCT", "0.0008"))
        cfg.profit_lock_trigger_pct = float(os.getenv("PROFIT_LOCK_TRIGGER_PCT", "0.010"))
        cfg.profit_lock_target_pct = float(os.getenv("PROFIT_LOCK_TARGET_PCT", "0.004"))

        cfg.use_ml_filter = os.getenv("USE_ML_FILTER", "true").lower() in ("true", "1", "yes")
        cfg.ml_model_path = os.getenv("ML_MODEL_PATH", "models/ml_alpha_model.joblib")
        cfg.ml_confidence_threshold = float(os.getenv("ML_CONFIDENCE_THRESHOLD", "0.57"))
        cfg.ml_edge_margin = float(os.getenv("ML_EDGE_MARGIN", "0.03"))
        cfg.min_atr_pct = float(os.getenv("MIN_ATR_PCT", "0.0008"))

        cfg.base_url = os.getenv("BASE_URL", "https://fapi.binance.com")
        cfg.ws_base_url = os.getenv("WS_BASE_URL", "wss://fstream.binance.com/ws")
        cfg.data_feed = os.getenv("FEED_MODE", os.getenv("DATA_FEED", "auto")).lower()
        cfg.api_key = os.getenv("BINANCE_LIVE_API_KEY", os.getenv("BINANCE_API_KEY", ""))
        cfg.api_secret = os.getenv("BINANCE_LIVE_API_SECRET", os.getenv("BINANCE_API_SECRET", ""))
        return cfg
