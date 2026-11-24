import os
from dataclasses import dataclass
from config.base_config import BaseConfig, load_dotenv_file

@dataclass
class TestConfig(BaseConfig):
    """Test environment configuration (Binance Testnet or deterministic CI backtesting)."""
    app_env: str = "test"
    trading_mode: str = "testnet"
    base_url: str = "https://testnet.binancefuture.com"
    ws_base_url: str = "wss://fstream.binancefuture.com/ws"

    @classmethod
    def from_env(cls) -> "TestConfig":
        env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "environments", ".env.test")
        load_dotenv_file(env_path)
        
        cfg = cls()
        cfg.symbols = [os.getenv("SYMBOL", "ETHUSDT")]
        cfg.trading_mode = os.getenv("TRADING_MODE", "testnet")
        cfg.leverage = int(os.getenv("LEVERAGE", "3"))
        cfg.tp_pct_min = float(os.getenv("TP_PCT", "0.014"))
        cfg.sl_pct = float(os.getenv("SL_PCT", "0.009"))
        cfg.use_ml_filter = os.getenv("USE_ML_FILTER", "true").lower() in ("true", "1", "yes")
        cfg.ml_model_path = os.getenv("ML_MODEL_PATH", "models/meta_model.joblib")
        cfg.ml_confidence_threshold = float(os.getenv("ML_CONFIDENCE_THRESHOLD", "0.60"))
        cfg.base_url = os.getenv("BASE_URL", "https://testnet.binancefuture.com")
        cfg.ws_base_url = os.getenv("WS_BASE_URL", "wss://fstream.binancefuture.com/ws")
        cfg.api_key = os.getenv("BINANCE_TEST_API_KEY", "")
        cfg.api_secret = os.getenv("BINANCE_TEST_API_SECRET", "")
        return cfg
