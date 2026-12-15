import os
from dataclasses import dataclass
from config.base_config import BaseConfig, load_env_mapping

@dataclass
class ProdConfig(BaseConfig):
    """Production environment configuration (Live Binance Futures execution, strict guards)."""
    app_env: str = "prod"
    trading_mode: str = "live"
    base_url: str = "https://fapi.binance.com"
    ws_base_url: str = "wss://fstream.binance.com"
    ml_confidence_threshold: float = 0.54

    @classmethod
    def from_env(cls) -> "ProdConfig":
        env_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "environments")
        env = load_env_mapping(
            os.path.join(env_dir, ".env.prod"),
            os.path.join(env_dir, ".env.prod.local"),
        )

        cfg = cls()
        cfg.symbols = [env.get("SYMBOL", "ETHUSDT").upper()]
        cfg.interval = env.get("CONTEXT_BASE_INTERVAL", "1m")
        cfg.strategy_mode = "microstructure_lgbm"
        cfg.trading_mode = env.get("TRADING_MODE", "live").lower()
        cfg.leverage = int(env.get("LEVERAGE", "3"))

        cfg.tp_bps = float(env.get("TP_BPS", str(cfg.tp_bps)))
        cfg.sl_bps = float(env.get("SL_BPS", str(cfg.sl_bps)))
        cfg.tp_pct_min = cfg.tp_bps / 10000.0
        cfg.sl_pct = cfg.sl_bps / 10000.0
        cfg.max_hold_sec = float(env.get("MAX_HOLD_SEC", str(cfg.max_hold_sec)))
        cfg.min_hold_sec = float(env.get("MIN_HOLD_SEC", str(cfg.min_hold_sec)))
        cfg.cooldown_sec = float(env.get("COOLDOWN_SEC", str(cfg.cooldown_sec)))
        cfg.loss_cooldown_sec = float(env.get("LOSS_COOLDOWN_SEC", str(cfg.loss_cooldown_sec)))
        cfg.execution_mode = env.get("EXECUTION_MODE", cfg.execution_mode).lower()
        cfg.max_spread_bps = float(env.get("MAX_SPREAD_BPS", str(cfg.max_spread_bps)))
        cfg.min_book_depth_usdt = float(env.get("MIN_BOOK_DEPTH_USDT", str(cfg.min_book_depth_usdt)))
        cfg.min_net_edge_bps = float(env.get("MIN_NET_EDGE_BPS", str(cfg.min_net_edge_bps)))
        cfg.max_allowed_leverage = int(env.get("MAX_ALLOWED_LEVERAGE", "10"))
        cfg.max_daily_loss_pct = float(env.get("MAX_DAILY_LOSS_PCT", "0.12"))
        cfg.max_daily_loss_usdt = float(env.get("MAX_DAILY_LOSS_USDT", str(cfg.max_daily_loss_usdt)))
        cfg.max_consec_losses = int(env.get("MAX_CONSEC_LOSSES", str(cfg.max_consec_losses)))
        cfg.max_drawdown_pct = float(env.get("MAX_DRAWDOWN_PCT", "0.15"))
        cfg.max_position_notional_usdt = float(env.get("MAX_POSITION_NOTIONAL_USDT", "50000.0"))
        cfg.wallet_risk_fraction = float(env.get("WALLET_RISK_FRACTION", "1.0"))

        cfg.use_ml_filter = env.get("USE_ML_FILTER", "true").lower() in ("true", "1", "yes")
        cfg.ml_model_path = env.get("LGBM_MODEL_PATH", cfg.ml_model_path)
        cfg.ml_confidence_threshold = float(env.get("LGBM_CONFIDENCE_THRESHOLD", str(cfg.ml_confidence_threshold)))
        cfg.ml_edge_margin = float(env.get("ML_EDGE_MARGIN", "0.03"))
        cfg.min_atr_pct = float(env.get("MIN_ATR_PCT", "0.0008"))

        cfg.db_path = env.get("DB_PATH", "data/sikander_prod.db")
        cfg.record_ticks = env.get("RECORD_TICKS", "true").lower() in ("true", "1", "yes")
        cfg.book_persist_interval_ms = int(env.get("BOOK_PERSIST_INTERVAL_MS", str(cfg.book_persist_interval_ms)))
        cfg.db_retention_hours = float(env.get("DB_RETENTION_HOURS", str(cfg.db_retention_hours)))
        cfg.base_url = env.get("BASE_URL", "https://fapi.binance.com")
        cfg.ws_base_url = env.get("WS_BASE_URL", "wss://fstream.binance.com")
        cfg.data_feed = env.get("FEED_MODE", env.get("DATA_FEED", "ws")).lower()
        cfg.proxy = env.get("PROXY", "")
        cfg.position_poll_interval = float(env.get("POSITION_POLL_INTERVAL", "3.0"))
        cfg.api_key = env.get("BINANCE_LIVE_API_KEY", env.get("BINANCE_API_KEY", ""))
        cfg.api_secret = env.get("BINANCE_LIVE_API_SECRET", env.get("BINANCE_API_SECRET", ""))
        return cfg
