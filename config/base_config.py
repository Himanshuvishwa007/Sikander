import os
from dataclasses import dataclass, field
from typing import List, Optional

def load_dotenv_file(filepath: str, override: bool = True):
    """Parses a .env file and populates os.environ without requiring external packages."""
    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith("#") and "=" in line:
                        k, v = line.split("=", 1)
                        clean_k = k.strip()
                        clean_v = v.strip().strip("'\"")
                        if override:
                            os.environ[clean_k] = clean_v
                        else:
                            os.environ.setdefault(clean_k, clean_v)
        except Exception:
            pass

@dataclass
class BaseConfig:
    """Core quantitative trading configuration registry."""
    app_env: str = "dev"
    symbols: List[str] = field(default_factory=lambda: ["ETHUSDT"])
    interval: str = "5m"
    leverage: int = 3
    strategy_mode: str = "adaptive"

    # Statistical VWAP & Bands
    vwap_period: int = 288
    vwap_band_mult: float = 1.5

    # Momentum (RSI)
    rsi_period: int = 14
    rsi_min: float = 50.0
    rsi_max_long: float = 68.0
    rsi_max: float = 50.0
    rsi_min_short: float = 32.0

    # Market Regime (ADX)
    adx_period: int = 14
    adx_range_threshold: float = 20.0
    adx_trend_threshold: float = 30.0

    # Trend Filtering EMAs
    ema_fast_period: int = 20
    ema_slow_period: int = 200
    ema_macro_period: int = 288
    ema_slope_lookback: int = 12

    # Risk Management & Multi-Stage Trailing Stops
    sl_pct: float = 0.009
    tp_pct_min: float = 0.014
    cooldown_candles: int = 1
    breakeven_trigger_pct: float = 0.006
    breakeven_buffer_pct: float = 0.0005
    profit_lock_trigger_pct: float = 0.009
    profit_lock_target_pct: float = 0.004

    # Machine Learning Meta-Model Filter
    use_ml_filter: bool = True
    ml_model_path: str = "models/meta_model.joblib"
    ml_confidence_threshold: float = 0.60

    # Capital Allocation
    min_wallet_balance: float = 5.0
    wallet_risk_fraction: float = 1.0

    # Connectivity
    trading_mode: str = "paper"
    data_feed: str = "auto"
    api_key: str = ""
    api_secret: str = ""
    base_url: str = "https://fapi.binance.com"
    ws_base_url: str = "wss://fstream.binance.com/ws"
    position_poll_interval: float = 3.0
    watchdog_timeout_sec: int = 90
