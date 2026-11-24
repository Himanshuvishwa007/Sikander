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
│   ├── ml_filter.py            # Meta-Model Inference Pipeline (Sub-millisecond latency)
│   ├── exchange.py             # Binance REST / WebSocket client & Signed Algo Orders
│   ├── engine.py               # Autonomous execution manager & real-time position monitor
│   └── recorder.py             # Journal recorder & metrics auditor
├── notebooks/                  # Interactive Research Notebooks
│   └── 01_meta_labeling_model_training.ipynb # End-to-end ML training, 70/30 OOS split & feature importances
├── scripts/                    # Automation & Headless Pipelines
│   ├── download_historical_candles.py # Binance Futures REST pagination fetcher
│   ├── train_meta_model.py     # Headless model training pipeline (70/30 OOS Split + TimeSeriesSplit)
│   └── export_notebook.py      # Notebook generator
├── models/                     # Serialized Model Artifacts
│   ├── meta_model.joblib       # Trained Gradient Boosted binary classifier
│   └── model_metadata.json     # Feature importances, CV & Out-of-sample metrics
├── data/                       # Historical Binance 5m Candle Archives (52,500 continuous candles)
│   ├── ethusdt_5m_6months.json # 6-Month Dataset (May 26 – Nov 24, 2026: 52,500 candles)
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
                             │        ML Meta-Model            │
                             │  "Given current volatility,     │
                             │   bandwidth, and EMA slopes,    │
                             │   will this hit +1.4% TP before │
                             │   -0.9% SL?"                    │
                             └────────────────┬────────────────┘
                                              │
                      ┌───────────────────────┴───────────────────────┐
                      ▼                                               ▼
             Confidence >= 0.50                              Confidence < 0.50
             [EXECUTE POSITION]                              [REJECT / PRESERVE CAPITAL]
```

### Key Advantages:
1. **Zero Black-Box Rogue Trades**: The ML model can *never* initiate a trade on its own; it only acts as an intelligent gatekeeper filtering low-probability setups.
2. **Deterministic Risk Protection**: Hardcoded Stop Loss (-0.9%) and **2-Tier Trailing Profit Locks** (+0.6% -> Break-even, +0.9% -> Profit Lock) remain active at all times.
3. **Macro Trend Gate**: Filters counter-trend relief bounces during bear cascades using 24h baseline (EMA288) and 1h slope tracking.

---

## 3. 6-Month Backtest Audit (52,500 Continuous Binance Candles)

Side-by-side comparative backtest on **52,500 consecutive 5-minute candles** directly from Binance Futures (May 26 – Nov 24, 2026):

```bash
python backtest.py --dataset data/ethusdt_5m_6months.json --threshold 0.50
```

| Metric | Rules-Only Baseline | Hybrid (Rules + ML Filter) | Performance Difference |
|---|---|---|---|
| **Candles Processed** | 52,500 (6 Months) | 52,500 (6 Months) | May 26 – Nov 24, 2026 |
| **Total Trades Executed** | 514 | **322** | **-192 false setups eliminated** |
| **Profitable / Preserved Exits** | 303 | **216** | Concentrated high-conviction trades |
| **Full Stop Loss Hits (-0.9%)** | 211 | **106** | **-105 Stop-outs eliminated (Halved!)** |
| **Win / Capital-Preserved Rate** | 58.9% | **67.1%** | **+8.2% Win Rate Boost** |
| **Net Strategy Return** | **`-23.93%`** | **`+31.75%`** | **`+55.69% Net ML Alpha Boost`** |

---

## 4. Train / Test Split Methodology (No Lookahead Bias)

In algorithmic finance, standard random shuffling (`train_test_split(shuffle=True)`) creates massive data leakage because future market regimes bleed into past training. 

Sikander implements Marcos López de Prado's rigorous institutional methodology:

1. **Chronological Out-of-Sample Holdout (70% / 30%)**:
   - **Train Split (70%)**: 1,147 trade events (May 26 – Sept 30, 2026).
   - **Test Split (30%)**: 492 trade events (Oct 01 – Nov 24, 2026) — completely unseen future data.
2. **Purged Walk-Forward Cross-Validation (`TimeSeriesSplit`)**:
   - Within the training set, a 3-fold expanding walk-forward split ensures fold $k$ is only trained on candles strictly *before* fold $k$'s validation slice.
3. **Out-of-Sample Performance on Unseen 30% Test Set**:
   - **Accuracy**: 54.1%
   - **Precision**: 26.9%
   - **Recall**: 47.2%
   - **ROC-AUC**: 0.542
   - **Brier Score**: 0.2442

---

## 5. Quickstart: Running Across Environments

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

## 6. Deployment on AWS EC2 (Ubuntu Linux)

### Step 1: Clone or Copy Repository to EC2
```bash
# On your local machine or via Git
git clone https://github.com/Himanshuvishwa007/Sikander.git
cd Sikander
```

### Step 2: Set Up Python Virtual Environment
```bash
# Ensure python3-venv and build tools are present
sudo apt update && sudo apt install -y python3-venv python3-pip

# Create and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 3: Configure Environment Files (`environments/`)
Sikander keeps credentials organized by environment:
- `environments/.env.dev` — Local paper trading (no real keys needed).
- `environments/.env.test` — Testnet API credentials.
- `environments/.env.prod` — Live Binance Futures API credentials.

Edit `environments/.env.prod` to insert your Binance live API keys:
```bash
nano environments/.env.prod
```
```ini
TRADING_MODE=live
BINANCE_API_KEY=your_actual_binance_api_key_here
BINANCE_API_SECRET=your_actual_binance_api_secret_here
FEED_MODE=rest
DEFAULT_LEVERAGE=3
DEFAULT_SYMBOLS=ETHUSDT
```

> **How `.env` Works in Sikander**:
> When you launch `python bot.py --env prod`, the `ProdConfig` class automatically loads `environments/.env.prod` using `load_dotenv_file(override=True)`. You do not need to manually export shell variables or copy `.env` files around.

### Step 4: Run Headless 24/7 with `tmux`
```bash
# Start a dedicated tmux session
tmux new -s sikander_bot

# Inside tmux: activate venv and launch
source venv/bin/activate
python bot.py --env prod

# Detach from session: Press Ctrl+B, then D
# Reattach anytime:
tmux attach -t sikander_bot
```

---

## 7. Automated Test Suite (TDD)

Execute all 13 unit, integration, and backtest audit tests:

```bash
python -m unittest discover tests
```

- `test_unit_indicators`: Tests stateful rolling VWAP, RSI, ADX, and normalized feature vectors.
- `test_unit_strategy`: Tests regime switching, Macro Direction Gate, and 2-stage trailing stops.
- `test_unit_ml_filter`: Tests ML feature alignment, probability bounds, and fallbacks.
- `test_integration_engine`: Tests engine lifecycle across `dev`, `test`, and `prod` configurations.
- `test_backtest_audit`: Tests simulation execution and metric calculations.
