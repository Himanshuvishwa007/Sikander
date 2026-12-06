import os
from dataclasses import dataclass
from config.base_config import BaseConfig, load_dotenv_file

@dataclass
class TestConfig(BaseConfig):
    """Test environment configuration (Binance Testnet or deterministic CI backtesting)."""
    app_env: str = "test"
    trading_mode: str = "testnet"
    base_url: str = "https://testnet.binancefuture.com"
    ws_base_url: str = "wss://fstream.binancefuture.com"

    @classmethod
    def from_env(cls) -> "TestConfig":
        env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "environments", ".env.test")
        load_dotenv_file(env_path)

        cfg = cls()
        cfg.symbols = [os.getenv("SYMBOL", "ETHUSDT").upper()]
        cfg.interval = os.getenv("CONTEXT_BASE_INTERVAL", "1m")
        cfg.strategy_mode = "microstructure_lgbm"
        cfg.trading_mode = os.getenv("TRADING_MODE", "testnet").lower()
        cfg.leverage = int(os.getenv("LEVERAGE", "3"))

        cfg.tp_bps = float(os.getenv("TP_BPS", str(cfg.tp_bps)))
        cfg.sl_bps = float(os.getenv("SL_BPS", str(cfg.sl_bps)))
        cfg.tp_pct_min = cfg.tp_bps / 10000.0
        cfg.sl_pct = cfg.sl_bps / 10000.0
        cfg.max_hold_sec = float(os.getenv("MAX_HOLD_SEC", str(cfg.max_hold_sec)))
        cfg.cooldown_sec = float(os.getenv("COOLDOWN_SEC", str(cfg.cooldown_sec)))
        cfg.loss_cooldown_sec = float(os.getenv("LOSS_COOLDOWN_SEC", str(cfg.loss_cooldown_sec)))
        cfg.execution_mode = os.getenv("EXECUTION_MODE", cfg.execution_mode).lower()
        cfg.max_spread_bps = float(os.getenv("MAX_SPREAD_BPS", str(cfg.max_spread_bps)))
        cfg.min_book_depth_usdt = float(os.getenv("MIN_BOOK_DEPTH_USDT", str(cfg.min_book_depth_usdt)))
        cfg.min_net_edge_bps = float(os.getenv("MIN_NET_EDGE_BPS", str(cfg.min_net_edge_bps)))
        cfg.max_allowed_leverage = int(os.getenv("MAX_ALLOWED_LEVERAGE", "10"))
        cfg.max_daily_loss_pct = float(os.getenv("MAX_DAILY_LOSS_PCT", "0.12"))
        cfg.max_drawdown_pct = float(os.getenv("MAX_DRAWDOWN_PCT", "0.15"))

        cfg.use_ml_filter = os.getenv("USE_ML_FILTER", "true").lower() in ("true", "1", "yes")
        cfg.ml_model_path = os.getenv("LGBM_MODEL_PATH", cfg.ml_model_path)
        cfg.ml_confidence_threshold = float(os.getenv("LGBM_CONFIDENCE_THRESHOLD", str(cfg.ml_confidence_threshold)))
        cfg.ml_edge_margin = float(os.getenv("ML_EDGE_MARGIN", "0.03"))
        cfg.min_atr_pct = float(os.getenv("MIN_ATR_PCT", "0.0008"))

        cfg.wallet_risk_fraction = float(os.getenv("WALLET_RISK_FRACTION", "1.0"))
        cfg.db_path = os.getenv("DB_PATH", "data/sikander_test.db")
        cfg.base_url = os.getenv("BASE_URL", "https://testnet.binancefuture.com")
        cfg.ws_base_url = os.getenv("WS_BASE_URL", "wss://fstream.binancefuture.com/ws")
        cfg.data_feed = os.getenv("FEED_MODE", os.getenv("DATA_FEED", "auto")).lower()
        cfg.api_key = os.getenv("BINANCE_TEST_API_KEY", os.getenv("BINANCE_API_KEY", ""))
        cfg.api_secret = os.getenv("BINANCE_TEST_API_SECRET", os.getenv("BINANCE_API_SECRET", ""))
        return cfg
