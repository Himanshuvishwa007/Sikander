"""
LightGBM + Probability Calibration Training Pipeline for Event-Driven Microstructure Alpha.
1. Reads recorded L2 order book snapshots & aggTrade ticks from SQLite (`--db`).
   (Optional `--synthetic-bootstrap` generates a realistic multi-regime microstructure
    dataset strictly for validating/testing the training pipeline before live ticks arrive.)
2. Replays events causally through LocalOrderBook + MicrostructureEngine + ContextEngine + AlphaEngine.
3. Labels each CandidateSignal using exact forward tick exit paths (`tp_bps`, `sl_bps`, `max_hold_sec`).
4. Fits LightGBM (or HistGradientBoosting fallback) wrapped in TimeSeriesSplit CalibratedClassifierCV.
5. Audits OOS ROC-AUC and Brier calibration score and saves `models/lgbm_meta_model.joblib`.
"""

import os
import sys
import json
import math
import time
import argparse
import logging
from typing import List, Dict, Any, Tuple
import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss, accuracy_score

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

from config.base_config import BaseConfig
from src.market_data.orderbook import BookSnapshotEvent, TradeEvent
from src.market_data.orderbook import LocalOrderBook
from src.microstructure.features import MicrostructureEngine
from src.context.context_engine import ContextEngine
from src.alpha.alpha_engine import AlphaEngine
from src.ml.lgbm_engine import LightGBMMetaEngine, MICROSTRUCTURE_ML_COLUMNS
from src.storage.database import TradingDatabase

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("TrainLGBM")


def generate_synthetic_tick_stream(symbol: str = "ETHUSDT", n_steps: int = 3500, seed: int = 42) -> List[Tuple[str, Any]]:
    """
    Deterministic multi-regime L2 + Trade generator (trending impulses, mean-reversion oscillations,
    and wide-spread bursts) for offline pipeline & replay verification.
    """
    rng = np.random.default_rng(seed)
    events: List[Tuple[str, Any]] = []
    mid = 2000.0
    ts = 1_700_000_000_000
    uid = 100

    for step in range(n_steps):
        ts += 200  # 200ms cadence
        uid += 1
        phase = (step // 350) % 3
        drift = 0.04 if phase == 0 else (-0.04 if phase == 1 else 0.0)
        wave = 0.25 * math.sin(step / 25.0)
        shock = float(rng.normal(0.0, 0.35))
        mid = max(100.0, mid + drift + wave + shock)

        spread = 0.12 if (step % 47 != 0) else 0.90  # Occasional spread spike to exercise liquidity filter
        half_sp = spread * 0.5
        best_bid = round(mid - half_sp, 2)
        best_ask = round(mid + half_sp, 2)

        bias = float(np.tanh((drift + wave + shock) * 1.8))
        bid_l1 = max(1.0, float(rng.uniform(4.0, 14.0) * (1.0 + 0.65 * bias)))
        ask_l1 = max(1.0, float(rng.uniform(4.0, 14.0) * (1.0 - 0.65 * bias)))

        bids = [(round(best_bid - i * 0.15, 2), round(bid_l1 * (1.0 + 0.3 * i), 3)) for i in range(10)]
        asks = [(round(best_ask + i * 0.15, 2), round(ask_l1 * (1.0 + 0.3 * i), 3)) for i in range(10)]
        events.append(("book", BookSnapshotEvent(symbol=symbol, timestamp_ms=ts, last_update_id=uid, bids=bids, asks=asks)))

        # Emit 1-3 trade ticks per 200ms step aligned with microstructure bias
        n_tr = int(rng.integers(1, 4))
        for t_i in range(n_tr):
            t_ts = ts + 20 * (t_i + 1)
            is_buy = float(rng.random()) < (0.5 + 0.35 * bias)
            t_price = best_ask if is_buy else best_bid
            t_qty = float(round(rng.uniform(0.4, 3.2), 3))
            events.append((
                "trade",
                TradeEvent(
                    symbol=symbol,
                    timestamp_ms=t_ts,
                    trade_id=uid * 10 + t_i,
                    price=t_price,
                    qty=t_qty,
                    is_buyer_maker=not is_buy,
                ),
            ))
    return events


def load_sqlite_event_stream(db_path: str, symbol: str, max_snapshots: int = 120000) -> List[Tuple[str, Any]]:
    db = TradingDatabase(db_path=db_path)
    try:
        books, trades = db.load_aligned_tick_window(symbol, max_snapshots=max_snapshots, max_trades=max_snapshots * 4)
    finally:
        db.close()

    events: List[Tuple[str, Any]] = []
    for r in books:
        bids = [(float(p), float(q)) for p, q in json.loads(r["bids_json"])]
        asks = [(float(p), float(q)) for p, q in json.loads(r["asks_json"])]
        events.append((
            "book",
            BookSnapshotEvent(
                symbol=symbol,
                timestamp_ms=int(r["timestamp_ms"]),
                last_update_id=int(r["last_update_id"]),
                bids=bids,
                asks=asks,
            ),
        ))
    for t in trades:
        events.append((
            "trade",
            TradeEvent(
                symbol=symbol,
                timestamp_ms=int(t["timestamp_ms"]),
                trade_id=int(t["trade_id"]),
                price=float(t["price"]),
                qty=float(t["qty"]),
                is_buyer_maker=bool(t["is_buyer_maker"]),
            ),
        ))
    events.sort(key=lambda x: x[1].timestamp_ms)
    return events


def extract_labeled_samples(
    events: List[Tuple[str, Any]],
    symbol: str,
    config: BaseConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    book = LocalOrderBook(symbol=symbol, max_levels=30)
    micro_eng = MicrostructureEngine(depth_levels=config.depth_levels)
    ctx_eng = ContextEngine()
    alpha = AlphaEngine(symbol=symbol, config=config)

    timeline: List[Tuple[int, float, Any]] = []  # (ts_ms, mid, payload)
    raw_samples: List[Tuple[int, np.ndarray, str, float]] = []  # (timeline_idx, X_row, side, entry_mid)

    for kind, evt in events:
        if kind == "book":
            book.apply_snapshot(evt)
            micro = micro_eng.on_book_update(book, now_ms=evt.timestamp_ms)
        else:
            ctx_eng.on_trade(evt)
            micro = micro_eng.on_trade(evt, book if book.synced else None)

        if micro is None or not book.synced:
            continue

        tl_idx = len(timeline)
        timeline.append((micro.timestamp_ms, micro.mid_price, micro))

        if tl_idx < 30:
            continue

        ctx = ctx_eng.latest_context
        cands = alpha.generate_candidates(micro=micro, ctx=ctx)
        if not cands:
            continue

        m_dict = micro.to_feature_dict()
        c_dict = ctx.to_feature_dict()
        for c in cands:
            vec = LightGBMMetaEngine.build_feature_vector(
                micro_feats=m_dict,
                context_feats=c_dict,
                side=c.side,
                source=c.source,
                raw_score=c.raw_score,
                raw_expected_edge_bps=c.expected_edge_bps,
                columns=MICROSTRUCTURE_ML_COLUMNS,
            )
            if vec is not None:
                raw_samples.append((tl_idx, vec[0], c.side, micro.mid_price))

    tp_frac = config.tp_bps / 10000.0
    sl_frac = config.sl_bps / 10000.0
    max_hold_ms = int(config.max_hold_sec * 1000)
    fee_frac = config.maker_fee_bps / 10000.0

    X_rows: List[np.ndarray] = []
    y_rows: List[int] = []

    n_tl = len(timeline)
    for tl_idx, vec, side, entry in raw_samples:
        entry_ts = timeline[tl_idx][0]
        tp_p = entry * (1.0 + tp_frac) if side == "BUY" else entry * (1.0 - tp_frac)
        sl_p = entry * (1.0 - sl_frac) if side == "BUY" else entry * (1.0 + sl_frac)
        exit_p = entry
        for j in range(tl_idx + 1, n_tl):
            ts_j, mid_j, _ = timeline[j]
            if side == "BUY":
                if mid_j <= sl_p:
                    exit_p = sl_p
                    break
                if mid_j >= tp_p:
                    exit_p = tp_p
                    break
            else:
                if mid_j >= sl_p:
                    exit_p = sl_p
                    break
                if mid_j <= tp_p:
                    exit_p = tp_p
                    break
            exit_p = mid_j
            if ts_j - entry_ts >= max_hold_ms:
                break

        gross = (exit_p - entry) / entry if side == "BUY" else (entry - exit_p) / entry
        net = gross - fee_frac
        X_rows.append(vec)
        y_rows.append(1 if net > 0.0 else 0)

    if not X_rows:
        return np.empty((0, len(MICROSTRUCTURE_ML_COLUMNS)), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.vstack(X_rows).astype(np.float32), np.array(y_rows, dtype=np.int64)


def main():
    parser = argparse.ArgumentParser(description="Train Calibrated LightGBM Microstructure Meta-Model")
    parser.add_argument("--db", type=str, default="data/sikander_ticks.db")
    parser.add_argument("--symbol", type=str, default="ETHUSDT")
    parser.add_argument("--out", type=str, default="models/lgbm_meta_model.joblib")
    parser.add_argument("--calibration", type=str, default="sigmoid", choices=["sigmoid", "isotonic"])
    parser.add_argument("--max-snapshots", type=int, default=120000,
                        help="Latest L2 snapshots window to load for training (bounds RAM on EC2)")
    parser.add_argument("--prune-hours", type=float, default=0.0,
                        help="Optional: after training, prune tick rows older than N hours and VACUUM DB")
    parser.add_argument("--synthetic-bootstrap", action="store_true",
                        help="Generate synthetic L2/trade replay if recorded DB is empty/missing")
    args = parser.parse_args()

    cfg = BaseConfig()
    events: List[Tuple[str, Any]] = []
    source_tag = "recorded_sqlite"
    if os.path.exists(args.db):
        events = load_sqlite_event_stream(args.db, args.symbol.upper(), max_snapshots=args.max_snapshots)

    if len(events) < 200:
        if not args.synthetic_bootstrap:
            log.error(
                f"Found only {len(events)} tick events in {args.db}. "
                f"Run `python scripts/record_market_data.py --db {args.db}` first or pass `--synthetic-bootstrap`."
            )
            sys.exit(1)
        log.warning(f"Insufficient live ticks in {args.db}; bootstrapping on synthetic L2/trade replay...")
        events = generate_synthetic_tick_stream(symbol=args.symbol.upper(), n_steps=4000)
        source_tag = "synthetic_bootstrap"

    X, y = extract_labeled_samples(events, args.symbol.upper(), cfg)
    log.info(f"Extracted {len(X)} labeled candidate signals (WinRate={y.mean()*100:.1f}%) from {source_tag}")
    if len(X) < 50:
        log.error("Insufficient candidate signals to fit calibrated LightGBM model.")
        sys.exit(1)

    split = int(len(X) * 0.70)
    X_tr, y_tr = X[:split], y[:split]
    X_te, y_te = X[split:], y[split:]

    model_oos, backend = LightGBMMetaEngine.fit_calibrated_classifier(X_tr, y_tr, calibration_method=args.calibration)
    probs_oos = model_oos.predict_proba(X_te)[:, 1]
    acc = accuracy_score(y_te, (probs_oos >= 0.50).astype(int))
    brier = brier_score_loss(y_te, probs_oos)
    auc = roc_auc_score(y_te, probs_oos) if len(np.unique(y_te)) > 1 else 0.5
    log.info(f"OOS Calibration Audit ({backend}, {args.calibration}) | Acc={acc*100:.1f}% | Brier={brier:.4f} | ROC-AUC={auc:.3f}")

    prod_model, prod_backend = LightGBMMetaEngine.fit_calibrated_classifier(X, y, calibration_method=args.calibration)
    metrics = {
        "source": source_tag,
        "samples_total": int(len(X)),
        "oos_samples": int(len(X_te)),
        "oos_accuracy": round(float(acc), 4),
        "oos_brier_score": round(float(brier), 4),
        "oos_roc_auc": round(float(auc), 4),
        "backend": prod_backend,
        "calibration_method": args.calibration,
    }
    LightGBMMetaEngine.save_bundle(
        output_path=args.out,
        model=prod_model,
        backend=prod_backend,
        calibration_method=args.calibration,
        feature_columns=MICROSTRUCTURE_ML_COLUMNS,
        metrics=metrics,
    )
    meta_path = os.path.join(os.path.dirname(os.path.abspath(args.out)), "lgbm_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    log.info(f"Saved calibrated model -> {args.out} and metadata -> {meta_path}")

    if args.prune_hours > 0 and os.path.exists(args.db):
        db = TradingDatabase(db_path=args.db)
        try:
            removed = db.prune_old_ticks(max_age_hours=args.prune_hours, vacuum=True)
            log.info(f"Pruned ticks older than {args.prune_hours}h & vacuumed {args.db}: {removed}")
        finally:
            db.close()


if __name__ == "__main__":
    main()
