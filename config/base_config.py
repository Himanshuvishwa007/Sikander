import os
from dataclasses import dataclass, field
from typing import Dict, List, Tuple


def load_env_mapping(*filepaths: str) -> Dict[str, str]:
    """Reads .env files into a localized dict over os.environ without mutating global os.environ."""
    env: Dict[str, str] = dict(os.environ)
    for filepath in filepaths:
        if os.path.exists(filepath):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            env[k.strip()] = v.strip().strip("'\"")
            except Exception:
                pass
    return env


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
    """Core configuration for Sikander Event-Driven Order-Book & Microstructure Architecture."""
    app_env: str = "dev"
    symbols: List[str] = field(default_factory=lambda: ["ETHUSDT"])
    interval: str = "1m"
    leverage: int = 3
    strategy_mode: str = "microstructure_lgbm"

    # Event-Driven Market Data & Resolutions
    depth_levels: int = 10
    depth_snapshot_limit: int = 1000
    depth_stream_speed: str = "100ms"
    feature_windows_ms: Tuple[int, int, int] = (100, 500, 1000)
    context_intervals: Tuple[str, str, str] = ("1m", "5m", "15m")
    record_ticks: bool = True
    book_persist_interval_ms: int = 1000
    db_retention_hours: float = 12.0

    # Seconds-Long Position Targets & Hybrid Edge-Gated Execution
    tp_bps: float = 18.0
    sl_bps: float = 12.0
    tp_pct_min: float = 0.0018
    sl_pct: float = 0.0012
    max_hold_sec: float = 30.0
    min_hold_sec: float = 2.0
    cooldown_sec: float = 1.0
    loss_cooldown_sec: float = 3.0
    execution_mode: str = "hybrid"       # "hybrid", "maker_gtx", "taker_market"
    gtx_timeout_ms: int = 1500
    maker_fee_bps: float = 7.0           # 2bps entry + 5bps market exit
    taker_fee_bps: float = 10.0          # 0.05% * 2 round-trip

    # Arbitration & Pre-Trade Risk Limits
    max_spread_bps: float = 3.5
    min_book_depth_usdt: float = 500.0
    min_depth_coverage_mult: float = 1.5
    min_net_edge_bps: float = 1.5
    conflict_edge_margin_bps: float = 2.0
    max_allowed_leverage: int = 10
    max_daily_loss_pct: float = 0.12
    max_daily_loss_usdt: float = 0.5
    max_consec_losses: int = 6
    max_drawdown_pct: float = 0.15
    max_position_notional_usdt: float = 50000.0

    # ML Engine (LightGBM + Calibration)
    use_ml_filter: bool = True
    ml_model_path: str = "models/lgbm_meta_model.joblib"
    ml_confidence_threshold: float = 0.54
    ml_edge_margin: float = 0.02

    # Portfolio Management (PMS)
    min_wallet_balance: float = 5.0
    wallet_risk_fraction: float = 1.0
    sim_wallet_balance: float = 5.0

    # Legacy compatibility attributes retained cleanly for optional checks
    vwap_period: int = 288
    vwap_band_mult: float = 1.5
    rsi_period: int = 14
    adx_period: int = 14
    ema_fast_period: int = 20
    ema_slow_period: int = 200
    ema_macro_period: int = 288
    ema_slope_lookback: int = 12
    cooldown_candles: int = 1
    loss_cooldown_candles: int = 1
    enable_trailing_stop: bool = False
    breakeven_trigger_pct: float = 0.0012
    breakeven_buffer_pct: float = 0.0002
    profit_lock_trigger_pct: float = 0.0015
    profit_lock_target_pct: float = 0.0008

    # Data Storage (Research & Monitoring SQLite / CSV Logs)
    db_path: str = "data/sikander.db"
    execution_log_path: str = "data/execution_log.csv"
    trade_features_path: str = "data/trade_features.csv"

    # Exchange Connectivity
    trading_mode: str = "paper"
    data_feed: str = "ws"
    proxy: str = ""
    api_key: str = ""
    api_secret: str = ""
    base_url: str = "https://fapi.binance.com"
    ws_base_url: str = "wss://fstream.binance.com"
    position_poll_interval: float = 1.0
    watchdog_timeout_sec: int = 30
