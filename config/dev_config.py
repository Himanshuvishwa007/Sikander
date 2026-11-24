import os
from dataclasses import dataclass
from config.base_config import BaseConfig, load_dotenv_file

@dataclass
class DevConfig(BaseConfig):
    """Development environment configuration (Paper trading, debug logging)."""
    app_env: str = "dev"
    trading_mode: str = "paper"
    sim_wallet_balance: float = 100.0

    @classmethod
    def from_env(cls) -> "DevConfig":
        env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), "environments", ".env.dev")
        load_dotenv_file(env_path)
        
        cfg = cls()
        cfg.symbols = [os.getenv("SYMBOL", "ETHUSDT")]
        cfg.trading_mode = os.getenv("TRADING_MODE", "paper")
        cfg.leverage = int(os.getenv("LEVERAGE", "3"))
        cfg.tp_pct_min = float(os.getenv("TP_PCT", "0.014"))
        cfg.sl_pct = float(os.getenv("SL_PCT", "0.009"))
        cfg.use_ml_filter = os.getenv("USE_ML_FILTER", "true").lower() in ("true", "1", "yes")
        cfg.ml_model_path = os.getenv("ML_MODEL_PATH", "models/meta_model.joblib")
        cfg.ml_confidence_threshold = float(os.getenv("ML_CONFIDENCE_THRESHOLD", "0.60"))
        cfg.sim_wallet_balance = float(os.getenv("SIM_WALLET_BALANCE", "100.0"))
        cfg.api_key = os.getenv("BINANCE_API_KEY", "")
        cfg.api_secret = os.getenv("BINANCE_API_SECRET", "")
        return cfg
