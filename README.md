# SIKANDER — Institutional Quant + ML Algorithmic Trading System

An institutional-grade algorithmic futures trading system for **Binance USDT-M Perpetual Futures**, built on a **Quant + ML Meta-Labeling Architecture** with **Independent Risk Management (`TP = +1.4%`, `SL = -0.9%`, 1.56:1 R:R)**.

---

## 1. Institutional Architecture Mapping

| Institutional System | Responsibility | Sikander Module |
| :--- | :--- | :--- |
| **Market Data Platform** | Real-time & historical market data, causal O(1) features | [feed.py](file:///g:/Sikander/src/market_data/feed.py) + [indicators.py](file:///g:/Sikander/src/indicators.py) |
| **Quant Research Platform** | Strategy development, statistical diagnostics, walk-forward evaluation | [quant_research.py](file:///g:/Sikander/src/research/quant_research.py) + [backtest.py](file:///g:/Sikander/backtest.py) |
| **Alpha Engine** | Quant multi-regime setups + ML Meta-Filter (`Scikit-learn` + `XGBoost`) | [alpha_engine.py](file:///g:/Sikander/src/alpha/alpha_engine.py) + [strategy.py](file:///g:/Sikander/src/strategy.py) + [ml_filter.py](file:///g:/Sikander/src/ml_filter.py) |
| **Portfolio Management System (PMS)** | Equity tracking, drawdown scaling, position sizing | [portfolio.py](file:///g:/Sikander/src/pms/portfolio.py) |
| **Risk Management System** | Independent pre-trade veto, circuit breakers, `TP +1.4% / SL -0.9%` brackets, trailing stops | [risk_engine.py](file:///g:/Sikander/src/risk/risk_engine.py) |
| **Order Management System (OMS)** | Deterministic `clientOrderId`, order state machine, bracket linking | [order_manager.py](file:///g:/Sikander/src/oms/order_manager.py) |
| **Execution Management System (EMS)** | Binance Futures market & conditional algo order routing | [execution_engine.py](file:///g:/Sikander/src/ems/execution_engine.py) + [exchange.py](file:///g:/Sikander/src/exchange.py) |
| **Post-Trade System** | Reconciliation, P&L & fee attribution, CSV/JSON/DB reporting | [post_trade.py](file:///g:/Sikander/src/post_trade/post_trade.py) + [recorder.py](file:///g:/Sikander/src/recorder.py) |
| **Data Storage** | Portable single-file SQLite store (`candles`, `signals`, `orders`, `trades`, `risk_events`, `equity_snapshots`, `reconciliations`) | [database.py](file:///g:/Sikander/src/storage/database.py) |

*(Enterprise observability / CloudWatch monitoring is intentionally deferred for now.)*

---

## 2. Quant + ML Meta-Labeling & Risk Parameters

- **Quantitative Setups (`AdaptiveMultiRegimeStrategy`)**:
  - `RANGING (ADX < 20)` -> `MeanReversionStrategy`
  - `BREAKOUT (20 <= ADX < 30)` -> `VwapBreakoutStrategy`
  - `TRENDING (ADX >= 30)` -> `TrendPullbackStrategy`
- **ML Meta-Filter (`MLMetaFilter`)**:
  - Ensemble of **Scikit-learn `HistGradientBoostingClassifier`** + **XGBoost `XGBClassifier`** trained via Marcos López de Prado Meta-Labeling on 30 stationary multi-timeframe & regime features.
  - Evaluates `P(TP +1.4% hit before SL -0.9% net of 0.08% Binance fees)` on each Quant setup.
- **Independent Risk Management (`IndependentRiskEngine`)**:
  - Hard Take Profit: **`+1.4%`** | Hard Stop Loss: **`-0.9%`** (`1.56:1 R:R`)
  - 2-Stage Trailing Protection: Break-Even @ **`+1.1%`** (`+0.12%` fee lock) -> Profit Lock @ **`+1.25%`** (`+0.60%` lock)
  - Hard Pre-Trade Vetoes: Max Drawdown Halt (`15%`), Daily Loss Halt (`5%`), Leverage Cap (`10x`), Min/Max Notional & Cooldown checks.

---

## 3. Commands

### Train Quant + ML Meta-Model (Scikit-learn + XGBoost)
```bash
python scripts/train_meta_model.py
```

### Run Unseen 30% Out-of-Sample Backtest Audit (with 0.08% Binance Fees)
```bash
python backtest.py --oos --threshold 0.52 --fee 0.0008
```

### Run Automated Test Suite
```bash
python -m unittest discover tests -v
```

### Start Autonomous Trading Engine
```bash
python bot.py --env dev
```
### Start live Trading Engine
```bash
tmux new -s sikander
cd ~/Sikander && source venv/bin/activate
python bot.py --env prod 2>&1 | tee -a bot.log
```

