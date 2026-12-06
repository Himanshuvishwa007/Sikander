# SIKANDER — Event-Driven Order-Book & Microstructure Trading Engine

An institutional, event-driven algorithmic futures trading system for **Binance USDT-M Perpetual Futures**, engineered for seconds-long positions using sequence-validated L2 order books, `100ms / 500ms / 1s` microstructure features, `1m / 5m / 15m` context, **Calibrated LightGBM Meta-Labeling**, **Signal Arbitration**, and **Hybrid Edge-Gated (`GTX` Maker / `MARKET` Taker) Execution**.

---

## 1. 10-Layer Institutional Architecture

| Institutional Layer | Responsibility | Sikander Module |
| :--- | :--- | :--- |
| **1. Exchange Connectivity** | Multiplex WebSocket (`@depth@100ms`, `@aggTrade`, `1m/5m/15m`), REST snapshot & reconciliation | [ws_client.py](file:///g:/Sikander/src/connectivity/ws_client.py) + [exchange.py](file:///g:/Sikander/src/exchange.py) |
| **2. Market Data Engine** | Event normalization, `U`/`u`/`pu` sequence validation, REST resync, local L2 book | [orderbook.py](file:///g:/Sikander/src/market_data/orderbook.py) + [feed.py](file:///g:/Sikander/src/market_data/feed.py) |
| **3. Microstructure** | `100ms`, `500ms`, `1s` windows: OBI, OFI, Microprice, Spread, Depth Imbalance, Book Slope, Trade Flow | [features.py](file:///g:/Sikander/src/microstructure/features.py) |
| **4. Context Engine** | `1m` Momentum, `5m` Regime, `15m` Broader Bias, Realized Volatility, VWAP | [context_engine.py](file:///g:/Sikander/src/context/context_engine.py) + [indicators.py](file:///g:/Sikander/src/indicators.py) |
| **5. Alpha Engine** | Momentum Flow, Mean Reversion, Statistical Z-Score signals & seconds-long flow-flip exits | [alpha_engine.py](file:///g:/Sikander/src/alpha/alpha_engine.py) |
| **6. ML Engine** | LightGBM (with `HistGradientBoosting` fallback) + Isotonic/Sigmoid Probability Calibration | [lgbm_engine.py](file:///g:/Sikander/src/ml/lgbm_engine.py) |
| **7. Signal Arbitration** | Net-of-fee Expected Edge, Confidence gating, BUY/SELL Conflict veto, Maker vs Taker selection | [arbitrator.py](file:///g:/Sikander/src/arbitration/arbitrator.py) |
| **8. Pre-Trade Risk Engine** | Position/Loss limits, UTC daily reset, `MAX_SPREAD_BPS`, `MIN_BOOK_DEPTH_USDT`, net-edge checks | [risk_engine.py](file:///g:/Sikander/src/risk/risk_engine.py) |
| **9. Execution & Position** | OMS order state machine, Hybrid `GTX` Post-Only / `MARKET` EMS, SL/TP brackets, PMS & Post-Trade | [order_manager.py](file:///g:/Sikander/src/oms/order_manager.py) + [execution_engine.py](file:///g:/Sikander/src/ems/execution_engine.py) + [portfolio.py](file:///g:/Sikander/src/pms/portfolio.py) + [post_trade.py](file:///g:/Sikander/src/post_trade/post_trade.py) |
| **10. Monitoring & Research DB** | SQLite L2/tick/decision/model store + live throughput/latency telemetry | [database.py](file:///g:/Sikander/src/storage/database.py) + [metrics.py](file:///g:/Sikander/src/monitoring/metrics.py) |

---

## 2. Project Structure

```text
Sikander/
├── config/                         # Multi-Environment Configurations (Dev / Test / Prod)
│   ├── __init__.py                 # Config factory (get_config)
│   ├── base_config.py              # Microstructure, Execution, Risk & ML parameters
│   ├── dev_config.py               # DEV: Paper simulation
│   ├── test_config.py              # TEST: Binance Futures Testnet
│   └── prod_config.py              # PROD: Live Binance Futures execution
├── environments/                   # Local .env files (gitignored; create on EC2)
├── src/
│   ├── connectivity/
│   │   └── ws_client.py            # Multiplex @depth@100ms + @aggTrade + kline WebSocket client
│   ├── market_data/
│   │   ├── orderbook.py            # Event normalization, U/u/pu sequence validation & LocalOrderBook
│   │   └── feed.py                 # MarketDataEngine (REST depth snapshot resync & context preload)
│   ├── microstructure/
│   │   └── features.py             # 100ms / 500ms / 1s OBI, OFI, Microprice, Spread, Depth, Slope, Trade Flow
│   ├── context/
│   │   └── context_engine.py       # 1m Momentum, 5m Regime, 15m Context, Volatility & VWAP
│   ├── alpha/
│   │   └── alpha_engine.py         # Momentum, Mean-Reversion, Statistical signals & seconds exit rules
│   ├── ml/
│   │   └── lgbm_engine.py          # Calibrated LightGBM (+ HistGB fallback) Meta-Labeling & Brier/AUC tracking
│   ├── arbitration/
│   │   └── arbitrator.py           # SignalArbitrator (Expected Edge, Conflict resolution, Maker GTX vs Taker)
│   ├── pms/
│   │   └── portfolio.py            # PortfolioManager (equity sync, UTC daily reset, sizing)
│   ├── risk/
│   │   └── risk_engine.py          # Pre-Trade Risk Engine (Position, Drawdown, Daily Loss & Liquidity vetoes)
│   ├── oms/
│   │   └── order_manager.py        # OrderManager (state machine incl. PARTIALLY_FILLED / EXPIRED / GTX)
│   ├── ems/
│   │   └── execution_engine.py     # Hybrid GTX Post-Only / Market Taker EMS & reduce-only exits
│   ├── post_trade/
│   │   └── post_trade.py           # Reconciliation, PnL & fee attribution
│   ├── monitoring/
│   │   ├── metrics.py              # Live throughput, spread, fill ratio & latency MetricsMonitor
│   │   └── logger.py
│   ├── storage/
│   │   └── database.py             # SQLite store (orderbook_snapshots, agg_trades, arbitration, orders, trades, model_metrics)
│   ├── exchange.py                 # Binance USDT-M REST (depth snapshot, GTX LIMIT, MARKET, AlgoOrder)
│   ├── engine.py                   # SikanderEngine wiring all 10 event-driven subsystems
│   ├── indicators.py               # Causal O(1) multi-resolution indicator engine
│   └── recorder.py                 # CSV/JSON trade analytics recorder
├── models/
│   └── lgbm_meta_model.joblib      # Trained Calibrated LightGBM bundle
├── scripts/
│   ├── record_market_data.py       # Live Binance @depth@100ms + @aggTrade SQLite tick recorder
│   └── train_lgbm_model.py         # LightGBM + CalibratedClassifierCV training pipeline
├── tests/
│   ├── test_unit_orderbook_microstructure.py
│   ├── test_unit_alpha_lgbm_arbitration.py
│   ├── test_unit_strategy.py
│   ├── test_unit_indicators.py
│   ├── test_unit_ml_filter.py
│   ├── test_unit_ml_signal.py
│   ├── test_integration_engine.py
│   ├── test_institutional_architecture.py
│   └── test_backtest_audit.py
├── data/                           # SQLite DBs & recorded tick archives
├── bot.py                          # Production CLI entrypoint
├── backtest.py                     # Event-driven L2 & Trade replay auditor
└── requirements.txt
```

---

## 3. Data Resolutions & Order-Book Features

| Data / Horizon | Purpose | Key Features |
| :--- | :--- | :--- |
| **Order Book (`@depth@100ms`)** | Immediate liquidity & imbalance | `obi_l1`, `obi_l5`, `depth_imbalance`, `bid_slope`, `ask_slope`, `book_slope_imbalance`, `microprice`, `microprice_tilt_bps`, `spread_bps` |
| **Trades (`@aggTrade`)** | Aggressive buying/selling pressure | `trade_imbalance_*`, `aggressive_flow_*_usdt`, `trade_intensity_1s` |
| **`100ms` / `500ms` / `1s`** | Sub-second impulse & stabilization | `ofi_100ms`, `ofi_500ms`, `ofi_1s`, `ofi_zscore_1s`, `obi_zscore_1s`, `ret_*_bps`, `micro_vol_1s_bps` |
| **`1m` / `5m` / `15m` Context** | Momentum, regime & broader bias | `momentum_1m_bps`, `rsi_1m`, `adx_5m`, `atr_5m_bps`, `regime_5m`, `trend_15m_bias`, `vwap_zscore_15m` |

---

## 4. Commands

### Record Live L2 Order Book & Trade Ticks into SQLite
```bash
python scripts/record_market_data.py --symbol ETHUSDT --db data/sikander_ticks.db
```

### Train Calibrated LightGBM Meta-Model
```bash
python scripts/train_lgbm_model.py --db data/sikander_ticks.db
```

### Run Event-Driven Microstructure Replay Backtest
```bash
python backtest.py --db data/sikander_ticks.db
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
