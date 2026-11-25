# SIKANDER 2.0 — ML-Native Direct Alpha Trading System

An institutional-grade algorithmic futures trading system for **Binance USDT-M Perpetual Futures** powered by an **ML-Native Direct Directional Alpha Ensemble** (Regularized Histogram Gradient Boosting + L2 Logistic Regression) over **28 O(1) Multi-Timeframe Microstructure, Volatility & Momentum Features**.

---

## 1. Architectural Paradigm Shift (Sikander 1.0 -> Sikander 2.0)

In Sikander 1.0, legacy hardcoded rules (`MeanReversion`, `VwapBreakout`, `TrendPullback` with `TouchEMA`, narrow `RSI`, and `ADX` regime gates) acted as a double bottleneck before ML could even score a candle — missing fast breakouts and high-volatility opportunities.

**Sikander 2.0 (`MLAlphaStrategy`)** completely replaces that legacy structure:
- **Zero Legacy Rule Bottlenecks**: Every active candle (above a minimal `0.08%` ATR fee-coverage floor) is scored directly by dual asymmetric ML ensembles (`P(LONG)` and `P(SHORT)`).
- **28 Multi-Timeframe Features**: Combines volatility expansion (`atr_ratio`, `atr_rank_24h`), volume surges (`volume_ratio`), candle microstructure (`body_ratio`, `upper_wick`, `lower_wick`), directional pressure (`di_diff`), multi-horizon returns (`ret_1_atr` .. `ret_288_atr`), and 2h/8h/24h Donchian channel positions.
- **2-Stage Trailing Profit Protection**: Hard Stop Loss (`-1.0%`), Take Profit (`+1.5%`, 1.5:1 R:R), Stage 1 Break-Even (`+0.6% -> +0.08%` fee buffer), and Stage 2 Profit Lock (`+1.0% -> +0.4%`).

```
                      ┌───────────────────────────────────────────┐
                      │     Every Candle Close (5m Binance)       │
                      │  28 O(1) Microstructure & MTF Features    │
                      └─────────────────────┬─────────────────────┘
                                            │
                                            ▼
                      ┌───────────────────────────────────────────┐
                      │   Direct ML Alpha Ensemble (HistGB + LR)  │
                      │   Outputs P(LONG) and P(SHORT) Directly   │
                      └─────────────────────┬─────────────────────┘
                                            │
              ┌─────────────────────────────┼─────────────────────────────┐
              ▼                             ▼                             ▼
   P(LONG) >= 0.56 &             P(SHORT) >= 0.56 &                   Otherwise
   P(LONG) - P(SHORT) >= 0.03    P(SHORT) - P(LONG) >= 0.03               │
              │                             │                             ▼
        [EXECUTE BUY]                 [EXECUTE SELL]                   [HOLD]
```

---

## 2. Project Structure

```
Sikander/
├── config/                     # Multi-Environment Configurations (Dev / Test / Prod)
│   ├── base_config.py          # Shared quantitative & ML Alpha parameters
│   ├── dev_config.py           # DEV: Paper simulation
│   ├── test_config.py          # TEST: Binance Futures Testnet
│   └── prod_config.py          # PROD: Live Binance Futures execution
├── environments/               # Stage-specific .env files
│   ├── .env.dev
│   ├── .env.test
│   └── .env.prod
├── src/
│   ├── indicators.py           # O(1) 28-feature Multi-Timeframe Microstructure Engine
│   ├── ml_signal.py            # MLDirectionalModel (65% HistGB + 35% L2 LogReg Ensemble)
│   ├── strategy.py             # MLAlphaStrategy + TradeTargets + Trailing Protection
│   ├── exchange.py             # Binance REST / Signed Conditional Algo Orders
│   ├── engine.py               # Autonomous execution engine & position monitor
│   └── recorder.py             # Trade journal & analytics
├── scripts/
│   ├── download_historical_candles.py
│   ├── train_ml_alpha.py       # 70/30 Chronological + Walk-Forward Training Pipeline
│   └── export_notebook.py      # Research notebook generator
├── models/
│   ├── ml_alpha_model.joblib   # Production ML Alpha Ensemble
│   ├── ml_alpha_oos_eval.joblib# Leak-free 70%-train-only model for OOS auditing
│   └── ml_alpha_metadata.json  # Walk-forward CV & OOS metrics
├── tests/                      # Unit, Integration & Backtest Audit Suites
├── bot.py                      # Production CLI entrypoint
└── backtest.py                 # Fee-aware Comparative Backtester
```

---

## 3. Quickstart & Automated Tests

### Run Automated Verification (Unit, Integration, Backtest)
```bash
python -m unittest discover tests
```

### Audit Unseen 30% Out-of-Sample Performance (With 0.08% Binance Fees)
```bash
python backtest.py --dataset data/ethusdt_5m_6months.json --oos --threshold 0.56 --fee 0.0008
```

### Run Live Production on EC2 (`tmux`)
```bash
git pull
source venv/bin/activate
python bot.py --env prod
```
