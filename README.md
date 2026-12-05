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

## 2. Multi-Dimensional Quant Alpha, Regime-Shift Exit & Risk Parameters

- **Multi-Dimensional Market-Behavior Setups (`AdaptiveMultiRegimeStrategy`)**:
  - **Dimension 1 — Macro Trend Rally/Dip (`TrendRallyPullbackStrategy`)**: Shorts `2h` rallies (`TREND_BEAR_RALLY`) during sustained downtrends (`ret_96_atr < -1.5`, `ema_slow_slope < -0.3`) and buys `2h` dips (`TREND_BULL_DIP`) during sustained uptrends.
  - **Dimension 2 — Volume Exhaustion Capitulation (`VolumeExhaustionStrategy`)**: Fades overextended liquidity spikes (`volume_ratio > 1.5`, `range_atr > 1.15`, `pos_8h < 0.14 / > 0.86`, `rsi < 38 / > 62`).
  - **Behavior-Change Exit (`evaluate_regime_exit`)**: Automatically closes underwater trend trades after `16+` bars if macro slope and directional index reverse against the trade (`REGIME_SHIFT_EXIT`).
- **ML Meta-Filter (`MLMetaFilter`, Optional)**:
  - Toggleable via `USE_ML_FILTER=true|false` (`false` by default because multi-dimensional Quant-Only outperformed Quant+ML on unseen 30% OOS backtests).
- **Independent Risk Management (`IndependentRiskEngine`)**:
  - Hard Take Profit: **`+1.4%`** | Hard Stop Loss: **`-0.9%`** (`1.56:1 R:R`)
  - Trailing Stop: Disabled by default (`ENABLE_TRAILING_STOP=false`) so `+1.4%` TP winners are not choked prematurely (optional 2-stage break-even/profit-lock available via config).
  - Post-Loss Cooldown: **`12` candles (1h)** after a losing trade, `1` candle after wins.
  - Hard Pre-Trade Vetoes: Max Drawdown Halt (`15%`, sticky), Daily Loss Halt (`12%`, auto-resets at UTC midnight), Leverage Cap (`10x`), Min/Max Notional checks.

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

