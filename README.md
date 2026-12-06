# SIKANDER — Institutional Quant + ML Algorithmic Trading System

An institutional-grade algorithmic futures trading system for **Binance USDT-M Perpetual Futures**, built on a **Multi-Dimensional Quant Alpha Architecture** with **Independent Risk Management (`TP = +1.4%`, `SL = -0.9%`, 1.56:1 R:R)** and optional ML Meta-Labeling.

---

## 1. Institutional Architecture Mapping

| Institutional System | Responsibility | Sikander Module |
| :--- | :--- | :--- |
| **Market Data Platform** | Real-time & historical market data, causal O(1) features | [feed.py](file:///g:/Sikander/src/market_data/feed.py) + [indicators.py](file:///g:/Sikander/src/indicators.py) |
| **Quant Research Platform** | Strategy development, statistical diagnostics, walk-forward evaluation | [quant_research.py](file:///g:/Sikander/src/research/quant_research.py) + [backtest.py](file:///g:/Sikander/backtest.py) |
| **Alpha Engine** | Multi-dimensional Quant setups + optional ML Meta-Filter (`Scikit-learn` + `XGBoost`) | [alpha_engine.py](file:///g:/Sikander/src/alpha/alpha_engine.py) + [strategy.py](file:///g:/Sikander/src/strategy.py) + [ml_filter.py](file:///g:/Sikander/src/ml_filter.py) |
| **Portfolio Management System (PMS)** | Equity tracking, drawdown scaling, position sizing | [portfolio.py](file:///g:/Sikander/src/pms/portfolio.py) |
| **Risk Management System** | Independent pre-trade veto, circuit breakers, `TP +1.4% / SL -0.9%` brackets | [risk_engine.py](file:///g:/Sikander/src/risk/risk_engine.py) |
| **Order Management System (OMS)** | Deterministic `clientOrderId`, order state machine, bracket linking | [order_manager.py](file:///g:/Sikander/src/oms/order_manager.py) |
| **Execution Management System (EMS)** | Binance Futures market & conditional algo order routing | [execution_engine.py](file:///g:/Sikander/src/ems/execution_engine.py) + [exchange.py](file:///g:/Sikander/src/exchange.py) |
| **Post-Trade System** | Reconciliation, P&L & fee attribution, CSV/JSON/DB reporting | [post_trade.py](file:///g:/Sikander/src/post_trade/post_trade.py) + [recorder.py](file:///g:/Sikander/src/recorder.py) |
| **Data Storage** | Portable single-file SQLite store (`candles`, `signals`, `orders`, `trades`, `risk_events`, `equity_snapshots`, `reconciliations`) | [database.py](file:///g:/Sikander/src/storage/database.py) |

*(Enterprise observability / CloudWatch monitoring is intentionally deferred for now.)*

---

## 2. Project Structure

```text
Sikander/
├── config/                         # Multi-Environment Configurations (Dev / Test / Prod)
│   ├── __init__.py                 # Config factory (get_config)
│   ├── base_config.py              # Shared Quant, Risk & Connectivity parameters
│   ├── dev_config.py               # DEV: Paper simulation
│   ├── test_config.py              # TEST: Binance Futures Testnet
│   └── prod_config.py              # PROD: Live Binance Futures execution
├── environments/                   # Local .env files (gitignored; create on EC2)
│   ├── .env.dev
│   ├── .env.test
│   └── .env.prod
├── src/
│   ├── market_data/
│   │   └── feed.py                 # MarketDataPlatform (REST/WS kline ingestion & preload)
│   ├── research/
│   │   └── quant_research.py       # QuantResearchReport & statistical attribution
│   ├── alpha/
│   │   └── alpha_engine.py         # AlphaEngine (Multi-Dim Quant + optional ML + Regime Exit)
│   ├── pms/
│   │   └── portfolio.py            # PortfolioManager (equity sync, UTC daily reset, sizing)
│   ├── risk/
│   │   └── risk_engine.py          # IndependentRiskEngine (vetoes, TP 1.4% / SL 0.9%, halts)
│   ├── oms/
│   │   └── order_manager.py        # OrderManager (clientOrderId, state machine, brackets)
│   ├── ems/
│   │   └── execution_engine.py     # BinanceExecutionEngine (MARKET & conditional algo routing)
│   ├── post_trade/
│   │   └── post_trade.py           # PostTradeSystem (reconciliation, PnL & fee attribution)
│   ├── storage/
│   │   └── database.py             # TradingDatabase (portable single-file SQLite)
│   ├── monitoring/
│   │   └── logger.py               # Optional structured logging helper (deferred)
│   ├── indicators.py               # O(1) causal indicator engine (VWAP, 20-bar BB, RSI, ADX, EMA20/50/200)
│   ├── strategy.py                 # Adaptive Multi-Engine Quant Strategy (Bollinger + RSI + EMA) & Regime Exit
│   ├── ml_filter.py                # Optional Scikit-learn + XGBoost ML Meta-Filter
│   ├── ml_signal.py                # Legacy directional ML signal module
│   ├── exchange.py                 # Binance USDT-M Futures REST & AlgoOrder client
│   ├── engine.py                   # SikanderEngine orchestrating all institutional subsystems
│   └── recorder.py                 # CSV/JSON post-trade analytics recorder
├── models/
│   ├── meta_model.joblib           # Production Scikit-learn + XGBoost Meta-Model
│   ├── meta_model_oos_eval.joblib  # Leak-free 70%-train-only OOS evaluation model
│   └── model_metadata.json         # Walk-forward CV & OOS metrics
├── scripts/
│   ├── download_historical_candles.py
│   ├── train_meta_model.py         # Compact 8-feature Meta-Labeling training pipeline
│   ├── sweep_thresholds.py
│   └── export_notebook.py
├── tests/                          # Unit, Integration, Institutional & OOS Backtest Suites
│   ├── test_unit_indicators.py
│   ├── test_unit_strategy.py
│   ├── test_unit_ml_filter.py
│   ├── test_unit_ml_signal.py
│   ├── test_integration_engine.py
│   ├── test_institutional_architecture.py
│   └── test_backtest_audit.py
├── data/                           # Historical candle datasets & local SQLite DBs (*.db gitignored)
├── bot.py                          # Production CLI entrypoint
├── backtest.py                     # Fee-aware live-parity backtest auditor
└── requirements.txt
```

---

## 3. Adaptive Multi-Engine Quant Alpha, Regime-Shift Exit & Risk Parameters

- **Adaptive Multi-Engine Quant Selector (`AdaptiveMultiRegimeStrategy`, zero 2h/8h lag)**:
  - **Engine 1 — High-Volatility Bollinger Engine (`BollingerVolEngine` / `BB_VOL_ENGINE`)**: Activates in expanding volatility (`atr_ratio >= 1.15` or `bb_width_rank >= 0.65`), trading `20-bar` Bollinger extensions (`|bb_zscore| > 1.8`, `volume_ratio > 1.20`, `rsi < 38 / > 62`) with `ret_288_atr` and macro EMA slope crash-protection.
  - **Engine 2 — Fast `5m` RSI Exhaustion Engine (`RSIExhaustionEngine` / `RSI_EXHAUST_ENGINE`)**: Captures consecutive `5m` exhaustion candles (`rsi < 34 / > 66`, `consec_bars <= -3 / >= 3`, wick rejection `> 0.18`) guarded by macro EMA slope (`ema_slow_slope_atr > -0.15 / < 0.15`).
  - **Engine 3 — Fast EMA Adaptive Engine (`EMAAdaptiveEngine`)**:
    - **`EMA_STRETCH_ENGINE`**: Fades fast `EMA(20)` vs `EMA(50)` overextensions (`|ema20_50_atr| > 1.5`, `|ema_fast_dist_atr| > 1.0`, reversal candle body, RSI).
    - **`EMA_TREND_ENGINE` (Causally Shadow-Gated)**: Pullback continuation inside strong directional trends (`adx >= 30`, `|ret_48_atr| > 1.5`, `EMA20/50` alignment), enabled automatically only when its rolling 12-trade causal shadow tracker shows positive expectancy (`>= +0.15%`).
  - **Behavior-Change Exit (`evaluate_regime_exit`)**: Automatically closes underwater directional trend trades after `16+` bars if macro slope and directional index reverse against the trade (`REGIME_SHIFT_EXIT`).
- **ML Meta-Filter (`MLMetaFilter`, Optional)**:
  - Toggleable via `USE_ML_FILTER=true|false` (`false` by default; retrained on Adaptive Multi-Engine setups so both Quant-Only and Quant+ML work cleanly).
- **Independent Risk Management (`IndependentRiskEngine`)**:
  - Hard Take Profit: **`+1.4%`** | Hard Stop Loss: **`-0.9%`** (`1.56:1 R:R`)
  - Trailing Stop: Disabled by default (`ENABLE_TRAILING_STOP=false`) so `+1.4%` TP winners are not choked prematurely (optional 2-stage break-even/profit-lock available via config).
  - Post-Loss Cooldown: **`4` candles (20m)** after a losing trade, `1` candle (`5m`) after wins.
  - Hard Pre-Trade Vetoes: Max Drawdown Halt (`15%`, sticky), Daily Loss Halt (`12%`, auto-resets at UTC midnight), Leverage Cap (`10x`), Min/Max Notional checks.

---

## 4. Commands

### Train Quant + ML Meta-Model (Scikit-learn + XGBoost)
```bash
python scripts/train_meta_model.py
```

### Run Unseen 30% Out-of-Sample Backtest Audit (with 0.08% Binance Fees)
```bash
python backtest.py --oos --fee 0.0008
```

### Run Automated Test Suite
```bash
python -m unittest discover tests -v
```

### Start Autonomous Trading Engine (Paper / Dev)
```bash
python bot.py --env dev
```

### Start Live Trading Engine (EC2 `tmux`)
```bash
tmux new -s sikander
cd ~/Sikander && source venv/bin/activate
python bot.py --env prod 2>&1 | tee -a bot.log
```
