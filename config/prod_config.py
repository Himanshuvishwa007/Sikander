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
    ml_confidence_threshold: float = 0.48

    @classmethod
    def from_env(cls) -> "ProdConfig":
        env_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "environments")
        load_dotenv_file(os.path.join(env_dir, ".env.prod"))
        load_dotenv_file(os.path.join(env_dir, ".env.prod.local"), override=True)

        cfg = cls()
        cfg.symbols = [os.getenv("SYMBOL", "ETHUSDT").upper()]
        cfg.interval = os.getenv("INTERVAL", "5m")
        cfg.strategy_mode = os.getenv("STRATEGY_MODE", "quant_ml").lower()
        cfg.trading_mode = os.getenv("TRADING_MODE", "live").lower()
        cfg.leverage = int(os.getenv("LEVERAGE", "3"))

        cfg.tp_pct_min = float(os.getenv("TP_PCT", "0.014"))
        cfg.sl_pct = float(os.getenv("SL_PCT", "0.009"))
        cfg.cooldown_candles = int(os.getenv("COOLDOWN_CANDLES", "1"))
        cfg.loss_cooldown_candles = int(os.getenv("LOSS_COOLDOWN_CANDLES", "12"))
        cfg.enable_trailing_stop = os.getenv("ENABLE_TRAILING_STOP", "false").lower() in ("true", "1", "yes")
        cfg.breakeven_trigger_pct = float(os.getenv("BREAKEVEN_TRIGGER_PCT", "0.011"))
        cfg.breakeven_buffer_pct = float(os.getenv("BREAKEVEN_BUFFER_PCT", "0.0012"))
        cfg.profit_lock_trigger_pct = float(os.getenv("PROFIT_LOCK_TRIGGER_PCT", "0.0125"))
        cfg.profit_lock_target_pct = float(os.getenv("PROFIT_LOCK_TARGET_PCT", "0.006"))
        cfg.max_allowed_leverage = int(os.getenv("MAX_ALLOWED_LEVERAGE", "10"))
        cfg.max_daily_loss_pct = float(os.getenv("MAX_DAILY_LOSS_PCT", "0.12"))
        cfg.max_drawdown_pct = float(os.getenv("MAX_DRAWDOWN_PCT", "0.15"))
        cfg.max_position_notional_usdt = float(os.getenv("MAX_POSITION_NOTIONAL_USDT", "50000.0"))
        cfg.wallet_risk_fraction = float(os.getenv("WALLET_RISK_FRACTION", "1.0"))

        cfg.use_ml_filter = os.getenv("USE_ML_FILTER", "false").lower() in ("true", "1", "yes")
        cfg.ml_model_path = os.getenv("ML_MODEL_PATH", "models/meta_model.joblib")
        cfg.ml_confidence_threshold = float(os.getenv("ML_CONFIDENCE_THRESHOLD", "0.48"))
        cfg.ml_edge_margin = float(os.getenv("ML_EDGE_MARGIN", "0.03"))
        cfg.min_atr_pct = float(os.getenv("MIN_ATR_PCT", "0.0008"))

        cfg.db_path = os.getenv("DB_PATH", "data/sikander_prod.db")
        cfg.base_url = os.getenv("BASE_URL", "https://fapi.binance.com")
        cfg.ws_base_url = os.getenv("WS_BASE_URL", "wss://fstream.binance.com/ws")
        cfg.data_feed = os.getenv("FEED_MODE", os.getenv("DATA_FEED", "rest")).lower()
        cfg.proxy = os.getenv("PROXY", "")
        cfg.position_poll_interval = float(os.getenv("POSITION_POLL_INTERVAL", "3.0"))
        cfg.api_key = os.getenv("BINANCE_LIVE_API_KEY", os.getenv("BINANCE_API_KEY", ""))
        cfg.api_secret = os.getenv("BINANCE_LIVE_API_SECRET", os.getenv("BINANCE_API_SECRET", ""))
        return cfg
