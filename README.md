# SIKANDER — Institutional Hybrid Quantitative Trading System

An institutional-grade algorithmic futures trading system for **Binance USDT-M Perpetual Futures** combining an **Adaptive Multi-Regime Quantitative Engine** with a **Machine Learning Meta-Model Filter** (Marcos López de Prado's Meta-Labeling framework).

---

## 1. Professional Multi-Environment Architecture

Sikander separates configurations, execution modes, and security controls across three dedicated environments:

```
Sikander/
├── config/                     # Modular Environment Configurations
│   ├── base_config.py          # Shared quantitative parameters (VWAP, ADX, EMAs, TP/SL)
│   ├── dev_config.py           # DEV: Paper trading, simulated balance, debug logging
│   ├── test_config.py          # TEST: Binance Testnet & deterministic CI backtesting
│   └── prod_config.py          # PROD: Live Binance Futures execution, strict fee buffers
├── environments/               # Environment variable files
│   ├── .env.dev                # Development credentials & simulation flags
│   ├── .env.test               # Testnet API keys & endpoints
│   └── .env.prod               # Live API keys & strict risk limits
├── src/                        # Core Quantitative Trading Engine
│   ├── indicators.py           # Stateful incremental indicators (VWAP, Bands, RSI, ADX, EMAs)
│   ├── strategy.py             # Adaptive Multi-Regime Engine (TouchEMA, Macro Direction Gate)
│   ├── ml_filter.py            # LightGBM Meta-Model Inference Pipeline (Sub-millisecond latency)
│   ├── exchange.py             # Binance REST / WebSocket client & Signed Algo Orders
│   ├── engine.py               # Autonomous execution manager & real-time position monitor
│   └── recorder.py             # Journal recorder & metrics auditor
├── notebooks/                  # Interactive Research Notebooks
│   └── 01_meta_labeling_model_training.ipynb # End-to-end ML training & SHAP feature analysis
├── scripts/                    # Automation & Headless Pipelines
│   ├── train_meta_model.py     # Headless model training pipeline
│   └── export_notebook.py      # Notebook generator
├── models/                     # Serialized Model Artifacts
│   ├── meta_model.joblib       # Trained LightGBM binary classifier
│   └── model_metadata.json     # Feature importances & cross-validation metrics
├── data/                       # Historical Binance 5m Candle Archives (8,482 candles)
│   ├── ethusdt_5m_nov08_nov22.json
│   └── ethusdt_5m_oct27_nov10.json
├── tests/                      # Automated Verification Suites
│   ├── test_unit_indicators.py # Unit tests for indicator math & feature schemas
│   ├── test_unit_strategy.py   # Unit tests for regimes, gates, and trailing stops
│   ├── test_unit_ml_filter.py  # Unit tests for ML feature extraction & probability bounds
│   ├── test_integration_engine.py # Integration test across dev/test/prod environments
│   └── test_backtest_audit.py  # Backtest execution & metrics test
├── bot.py                      # Primary CLI execution entrypoint
├── backtest.py                 # Comparative backtester (Rules-Only vs Hybrid)
└── requirements.txt
```

---

## 2. The Hybrid Quantitative Paradigm (Rules + ML Meta-Model)

Instead of a fragile "black box" deep learning model trying to predict next-candle prices, Sikander implements the **Hybrid Meta-Labeling Framework**:

```
                             ┌─────────────────────────────────┐
                             │    Every Candle: Ingestion      │
                             │   ADX, ATR, VWAP Bands, EMAs    │
                             └────────────────┬────────────────┘
                                              │
                                              ▼
                             ┌─────────────────────────────────┐
                             │   Rules-Based Adaptive Engine   │
                             │ (Regime: Ranging/Breakout/Trend)│
                             └────────────────┬────────────────┘
                                              │
                               Candidate Setup Generated
                               (e.g., BUY @ 1710.00)
                                              │
                                              ▼
                             ┌─────────────────────────────────┐
                             │     ML Meta-Model (LightGBM)    │
                             │  "Given current volatility,     │
                             │   bandwidth, and EMA slopes,    │
                             │   will this hit +1.4% TP before │
                             │   -0.9% SL?"                    │
                             └────────────────┬────────────────┘
                                              │
                      ┌───────────────────────┴───────────────────────┐
                      ▼                                               ▼
             Confidence >= 0.60                              Confidence < 0.60
             [EXECUTE POSITION]                              [REJECT / PRESERVE CAPITAL]
```

### Key Advantages:
1. **Zero Black-Box Rogue Trades**: The ML model can *never* initiate a trade on its own; it only acts as an intelligent gatekeeper filtering low-probability setups.
2. **Deterministic Risk Protection**: Hardcoded Stop Loss (-0.9%) and **2-Tier Trailing Profit Locks** (+0.6% -> Break-even, +0.9% -> Profit Lock) remain active at all times.
3. **Macro Trend Gate**: Filters counter-trend relief bounces during bear cascades using 24h baseline (EMA288) and 1h slope tracking.

---

## 3. Jupyter Notebook Review (`notebooks/`)

You can inspect the entire data science workflow directly in the interactive Jupyter Notebook:
`notebooks/01_meta_labeling_model_training.ipynb`

### Sections Covered in the Notebook:
1. **Theory & Setup**: Mathematical formulation of the Triple-Barrier Method.
2. **Candle Ingestion**: 8,482 historical 5m candles loaded from Binance Futures.
3. **Candidate Setup Extraction**: Rules engine run across all candles.
4. **Triple-Barrier Labeling**: Forward simulation calculating ground-truth trade outcomes.
5. **Feature Engineering**: Ratio-based normalized features (`vwap_delta_atr`, `band_width_pct`, `ema_slope_norm`, etc.).
6. **Purged Walk-Forward Cross Validation**: Time-series evaluation without data leakage.
7. **Model Training & Feature Importances**: LightGBM training with SHAP analysis.
8. **Production Serialization**: Exporting to `models/meta_model.joblib`.

---

## 4. Quickstart: Running Across Environments

### 1. Development (Paper Trading Simulation)
```bash
python bot.py --env dev
```
Runs paper trading with simulated balance. Logs candidate trades and ML confidence scores in real time.

### 2. Testing (Binance Futures Testnet)
```bash
python bot.py --env test
```
Connects to Binance Futures Testnet (`https://testnet.binancefuture.com`) using testnet keys in `environments/.env.test`.

### 3. Production (Live Real Capital)
```bash
python bot.py --env prod
```
Connects to Binance Live Futures (`https://fapi.binance.com`) using production keys in `environments/.env.prod`. Enforces higher ML confidence threshold (0.65).

---

## 5. Comparative Backtesting CLI (`backtest.py`)

Run an instant comparative audit comparing **Rules-Only Baseline** vs. **Hybrid (Rules + ML)** on historical candles:

```bash
# Run on recent cascade dataset (Nov 08 - Nov 22)
python backtest.py --dataset data/ethusdt_5m_nov08_nov22.json --threshold 0.60

# Run on benchmark dataset (Oct 27 - Nov 10)
python backtest.py --dataset data/ethusdt_5m_oct27_nov10.json --threshold 0.60
```

---

## 6. Automated Test Suite (TDD)

Execute all unit, integration, and backtest audit tests:

```bash
python -m unittest discover tests
```
- `test_unit_indicators`: Tests stateful indicator math and feature schemas.
- `test_unit_strategy`: Tests regime classification, macro gate, and trailing stop tiers.
- `test_unit_ml_filter`: Tests ML feature alignment, probability bounds, and fallbacks.
- `test_integration_engine`: Tests engine lifecycle across `dev`, `test`, and `prod` configurations.
- `test_backtest_audit`: Tests simulation execution and metric calculations.
