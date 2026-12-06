import os
from dataclasses import dataclass, field
from typing import List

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
    """Core quantitative + ML trading configuration registry (Sikander Institutional Quant+ML)."""
    app_env: str = "dev"
    symbols: List[str] = field(default_factory=lambda: ["ETHUSDT"])
    interval: str = "5m"
    leverage: int = 3
    strategy_mode: str = "quant_ml"

    # Statistical VWAP & Bands (Features + Quant Signals)
    vwap_period: int = 288
    vwap_band_mult: float = 1.5

    # Momentum & Volatility (Features + Quant Signals)
    rsi_period: int = 14
    rsi_min: float = 50.0
    rsi_max_long: float = 68.0
    rsi_max: float = 50.0
    rsi_min_short: float = 32.0

    adx_period: int = 14
    adx_range_threshold: float = 20.0
    adx_trend_threshold: float = 30.0

    # Trend Filtering EMAs (Features + Quant Signals)
    ema_fast_period: int = 20
    ema_slow_period: int = 200
    ema_macro_period: int = 288
    ema_slope_lookback: int = 12

    # Independent Risk Management & Multi-Stage Trailing Stops (TP 1.4% / SL 0.9%)
    sl_pct: float = 0.009
    tp_pct_min: float = 0.014
    cooldown_candles: int = 1
    loss_cooldown_candles: int = 1
    max_hold_candles: int = 48
    enable_trailing_stop: bool = False
    breakeven_trigger_pct: float = 0.011
    breakeven_buffer_pct: float = 0.0012
    profit_lock_trigger_pct: float = 0.0125
    profit_lock_target_pct: float = 0.006
    max_allowed_leverage: int = 10
    max_daily_loss_pct: float = 0.12
    max_drawdown_pct: float = 0.15
    max_position_notional_usdt: float = 50000.0

    # Quant + Optional ML Meta-Labeling Parameters
    use_ml_filter: bool = False
    ml_model_path: str = "models/meta_model.joblib"
    ml_confidence_threshold: float = 0.48
    ml_edge_margin: float = 0.03
    min_atr_pct: float = 0.0008

    # Capital Allocation (PMS)
    min_wallet_balance: float = 5.0
    wallet_risk_fraction: float = 1.0
    sim_wallet_balance: float = 100.0

    # Data Storage (Portable SQLite)
    db_path: str = "data/sikander.db"

    # Connectivity (Market Data & EMS)
    trading_mode: str = "paper"
    data_feed: str = "auto"
    proxy: str = ""
    api_key: str = ""
    api_secret: str = ""
    base_url: str = "https://fapi.binance.com"
    ws_base_url: str = "wss://fstream.binance.com/ws"
    position_poll_interval: float = 3.0
    watchdog_timeout_sec: int = 90
