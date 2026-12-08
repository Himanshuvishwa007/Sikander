"""
SQLite Monitoring & Research Database (Portable Single-File Relational Store).
Stores event-driven L2 order book snapshots, individual aggTrade ticks, computed
microstructure features, signals, arbitration decisions, OMS orders, executed trades,
risk events, equity snapshots, reconciliations, and calibrated ML model metrics.
"""

import os
import sqlite3
import threading
import json
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List, Tuple


class TradingDatabase:
    """Thread-safe persistent relational store for Sikander institutional components."""

    def __init__(self, db_path: str = "data/sikander.db"):
        self.db_path = db_path
        if db_path != ":memory:":
            parent = os.path.dirname(os.path.abspath(db_path))
            os.makedirs(parent, exist_ok=True)
        self._lock = threading.RLock()
        self._pending_trade_commits: int = 0
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA busy_timeout=5000;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS candles (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp INTEGER NOT NULL,
                    symbol TEXT NOT NULL,
                    interval TEXT DEFAULT '5m',
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_candles_sym_ts ON candles(symbol, timestamp);

                CREATE TABLE IF NOT EXISTS orderbook_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_ms INTEGER NOT NULL,
                    symbol TEXT NOT NULL,
                    last_update_id INTEGER NOT NULL,
                    best_bid REAL NOT NULL,
                    best_bid_qty REAL NOT NULL,
                    best_ask REAL NOT NULL,
                    best_ask_qty REAL NOT NULL,
                    spread_bps REAL NOT NULL,
                    bids_json TEXT NOT NULL,
                    asks_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_ob_sym_ts ON orderbook_snapshots(symbol, timestamp_ms);

                CREATE TABLE IF NOT EXISTS agg_trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_ms INTEGER NOT NULL,
                    symbol TEXT NOT NULL,
                    trade_id INTEGER NOT NULL,
                    price REAL NOT NULL,
                    qty REAL NOT NULL,
                    is_buyer_maker INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_trades_sym_ts ON agg_trades(symbol, timestamp_ms);

                CREATE TABLE IF NOT EXISTS microstructure_features (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp_ms INTEGER NOT NULL,
                    symbol TEXT NOT NULL,
                    features_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS signals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    quant_setup TEXT NOT NULL,
                    quant_side TEXT NOT NULL,
                    ml_probability REAL NOT NULL,
                    approved INTEGER NOT NULL,
                    reason TEXT NOT NULL,
                    close_price REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS arbitration_decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    approved INTEGER NOT NULL,
                    side TEXT,
                    source TEXT NOT NULL,
                    execution_mode TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    net_edge_bps REAL NOT NULL,
                    conflict_detected INTEGER NOT NULL,
                    reason TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS orders (
                    client_order_id TEXT PRIMARY KEY,
                    exchange_order_id TEXT,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    order_type TEXT NOT NULL,
                    quantity REAL NOT NULL,
                    price REAL,
                    trigger_price REAL,
                    status TEXT NOT NULL,
                    parent_order_id TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    side TEXT NOT NULL,
                    entry_price REAL NOT NULL,
                    exit_price REAL NOT NULL,
                    quantity REAL NOT NULL,
                    gross_pnl REAL NOT NULL,
                    fee REAL NOT NULL,
                    net_pnl REAL NOT NULL,
                    pnl_pct REAL NOT NULL,
                    exit_reason TEXT NOT NULL,
                    entry_time TEXT NOT NULL,
                    exit_time TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS risk_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    details TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS equity_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    balance REAL NOT NULL,
                    equity REAL NOT NULL,
                    peak_equity REAL NOT NULL,
                    drawdown_pct REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS reconciliations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    status TEXT NOT NULL,
                    local_qty REAL NOT NULL,
                    exchange_qty REAL NOT NULL,
                    details TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS model_metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    symbol TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    samples INTEGER NOT NULL,
                    brier_score REAL,
                    roc_auc REAL,
                    calibration_method TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def record_candle(
        self, timestamp: int, symbol: str, o: float, h: float, l: float, c: float, v: float, interval: str = "1m"
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO candles (timestamp, symbol, interval, open, high, low, close, volume, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (timestamp, symbol, interval, o, h, l, c, v, self._now_iso()),
            )
            self._conn.commit()

    def record_orderbook_snapshot(
        self,
        timestamp_ms: int,
        symbol: str,
        last_update_id: int,
        best_bid: float,
        best_bid_qty: float,
        best_ask: float,
        best_ask_qty: float,
        bids: List[Tuple[float, float]],
        asks: List[Tuple[float, float]],
    ) -> None:
        mid = 0.5 * (best_bid + best_ask)
        sp_bps = ((best_ask - best_bid) / mid) * 10000.0 if mid > 0 else 0.0
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO orderbook_snapshots (
                    timestamp_ms, symbol, last_update_id, best_bid, best_bid_qty,
                    best_ask, best_ask_qty, spread_bps, bids_json, asks_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(timestamp_ms), symbol, int(last_update_id),
                    float(best_bid), float(best_bid_qty), float(best_ask), float(best_ask_qty),
                    float(sp_bps), json.dumps(bids), json.dumps(asks),
                ),
            )
            self._conn.commit()

    def record_agg_trade(
        self, timestamp_ms: int, symbol: str, trade_id: int, price: float, qty: float, is_buyer_maker: bool
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO agg_trades (timestamp_ms, symbol, trade_id, price, qty, is_buyer_maker) VALUES (?, ?, ?, ?, ?, ?)",
                (int(timestamp_ms), symbol, int(trade_id), float(price), float(qty), 1 if is_buyer_maker else 0),
            )
            self._pending_trade_commits += 1
            if self._pending_trade_commits >= 50:
                self._conn.commit()
                self._pending_trade_commits = 0

    def record_microstructure_features(self, timestamp_ms: int, symbol: str, features: Dict[str, float]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO microstructure_features (timestamp_ms, symbol, features_json) VALUES (?, ?, ?)",
                (int(timestamp_ms), symbol, json.dumps(features)),
            )
            self._conn.commit()

    def record_signal(
        self, symbol: str, quant_setup: str, quant_side: str,
        ml_probability: float, approved: bool, reason: str, close_price: float
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO signals (timestamp, symbol, quant_setup, quant_side, ml_probability, approved, reason, close_price) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (self._now_iso(), symbol, quant_setup, quant_side, float(ml_probability), 1 if approved else 0, reason, float(close_price)),
            )
            self._conn.commit()

    def record_arbitration(
        self,
        symbol: str,
        approved: bool,
        side: Optional[str],
        source: str,
        execution_mode: str,
        confidence: float,
        net_edge_bps: float,
        conflict_detected: bool,
        reason: str,
    ) -> None:
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO arbitration_decisions (
                    timestamp, symbol, approved, side, source, execution_mode,
                    confidence, net_edge_bps, conflict_detected, reason
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    self._now_iso(), symbol, 1 if approved else 0, side, source,
                    execution_mode, float(confidence), float(net_edge_bps),
                    1 if conflict_detected else 0, reason,
                ),
            )
            self._conn.commit()

    def upsert_order(
        self,
        client_order_id: str,
        exchange_order_id: Optional[str],
        symbol: str,
        side: str,
        order_type: str,
        quantity: float,
        price: Optional[float],
        trigger_price: Optional[float],
        status: str,
        parent_order_id: Optional[str] = None
    ) -> None:
        now = self._now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO orders (
                    client_order_id, exchange_order_id, symbol, side, order_type,
                    quantity, price, trigger_price, status, parent_order_id, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(client_order_id) DO UPDATE SET
                    exchange_order_id = COALESCE(excluded.exchange_order_id, orders.exchange_order_id),
                    price = COALESCE(excluded.price, orders.price),
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (client_order_id, exchange_order_id, symbol, side, order_type, quantity, price, trigger_price, status, parent_order_id, now, now),
            )
            self._conn.commit()

    def record_trade(
        self, symbol: str, side: str, entry_price: float, exit_price: float,
        quantity: float, gross_pnl: float, fee: float, net_pnl: float,
        pnl_pct: float, exit_reason: str, entry_time: Optional[str] = None
    ) -> None:
        now = self._now_iso()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO trades (
                    symbol, side, entry_price, exit_price, quantity, gross_pnl, fee, net_pnl, pnl_pct, exit_reason, entry_time, exit_time
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (symbol, side, entry_price, exit_price, quantity, gross_pnl, fee, net_pnl, pnl_pct, exit_reason, entry_time or now, now),
            )
            self._conn.commit()

    def record_risk_event(self, symbol: str, event_type: str, severity: str, details: Dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO risk_events (timestamp, symbol, event_type, severity, details) VALUES (?, ?, ?, ?, ?)",
                (self._now_iso(), symbol, event_type, severity, json.dumps(details)),
            )
            self._conn.commit()

    def record_equity_snapshot(self, balance: float, equity: float, peak_equity: float, drawdown_pct: float) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO equity_snapshots (timestamp, balance, equity, peak_equity, drawdown_pct) VALUES (?, ?, ?, ?, ?)",
                (self._now_iso(), balance, equity, peak_equity, drawdown_pct),
            )
            self._conn.commit()

    def record_reconciliation(
        self, symbol: str, status: str, local_qty: float, exchange_qty: float, details: Dict[str, Any]
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO reconciliations (timestamp, symbol, status, local_qty, exchange_qty, details) VALUES (?, ?, ?, ?, ?, ?)",
                (self._now_iso(), symbol, status, float(local_qty), float(exchange_qty), json.dumps(details)),
            )
            self._conn.commit()

    def record_model_metrics(
        self, symbol: str, backend: str, samples: int, brier_score: Optional[float], roc_auc: Optional[float], calibration_method: str
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO model_metrics (timestamp, symbol, backend, samples, brier_score, roc_auc, calibration_method) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (self._now_iso(), symbol, backend, int(samples), brier_score, roc_auc, calibration_method),
            )
            self._conn.commit()

    def load_orderbook_snapshots(self, symbol: str, limit: int = 50000) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM orderbook_snapshots WHERE symbol=? ORDER BY timestamp_ms ASC LIMIT ?",
                (symbol.upper(), limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def load_agg_trades(self, symbol: str, limit: int = 200000) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM agg_trades WHERE symbol=? ORDER BY timestamp_ms ASC LIMIT ?",
                (symbol.upper(), limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def load_aligned_tick_window(
        self, symbol: str, max_snapshots: int = 120000, max_trades: int = 400000
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Loads the latest `max_snapshots` order-book snapshots and all agg_trades inside that exact
        [min_ts, max_ts] window so huge DBs train on aligned data without exhausting small-RAM hosts.
        """
        sym = symbol.upper()
        with self._lock:
            snaps = self._conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM orderbook_snapshots WHERE symbol=? ORDER BY timestamp_ms DESC LIMIT ?
                ) ORDER BY timestamp_ms ASC
                """,
                (sym, int(max_snapshots)),
            ).fetchall()
            if not snaps:
                trades = self.load_agg_trades(sym, limit=max_trades)
                return [], trades
            start_ms = int(snaps[0]["timestamp_ms"])
            end_ms = int(snaps[-1]["timestamp_ms"])
            trades = self._conn.execute(
                """
                SELECT * FROM agg_trades
                WHERE symbol=? AND timestamp_ms >= ? AND timestamp_ms <= ?
                ORDER BY timestamp_ms ASC LIMIT ?
                """,
                (sym, start_ms, end_ms, int(max_trades)),
            ).fetchall()
            return [dict(r) for r in snaps], [dict(r) for r in trades]

    def prune_old_ticks(self, max_age_hours: float = 24.0, vacuum: bool = False) -> Dict[str, int]:
        """Deletes high-volume tick rows older than `max_age_hours` to cap SQLite disk growth."""
        if max_age_hours <= 0:
            return {"orderbook_snapshots": 0, "agg_trades": 0, "microstructure_features": 0}
        cutoff_ms = int((datetime.now(timezone.utc).timestamp() - max_age_hours * 3600.0) * 1000)
        deleted: Dict[str, int] = {}
        with self._lock:
            for tbl in ("orderbook_snapshots", "agg_trades", "microstructure_features"):
                cur = self._conn.execute(f"DELETE FROM {tbl} WHERE timestamp_ms < ?", (cutoff_ms,))
                deleted[tbl] = int(cur.rowcount if cur.rowcount is not None else 0)
            self._conn.commit()
            if self.db_path != ":memory:":
                try:
                    self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                except Exception:
                    pass
                if vacuum:
                    self._conn.execute("VACUUM;")
        return deleted

    def get_counts(self) -> Dict[str, int]:
        tables = [
            "candles", "orderbook_snapshots", "agg_trades", "microstructure_features",
            "signals", "arbitration_decisions", "orders", "trades",
            "risk_events", "equity_snapshots", "reconciliations", "model_metrics",
        ]
        with self._lock:
            out = {}
            for tbl in tables:
                row = self._conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()
                out[tbl] = int(row[0]) if row else 0
            return out

    def get_recent_orders(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM orders ORDER BY updated_at DESC LIMIT ?", (limit,)).fetchall()
            return [dict(r) for r in rows]

    def backup_to(self, dest_path: str) -> None:
        parent = os.path.dirname(os.path.abspath(dest_path))
        os.makedirs(parent, exist_ok=True)
        with self._lock:
            self._conn.commit()
            self._pending_trade_commits = 0
            dest_conn = sqlite3.connect(dest_path)
            try:
                self._conn.backup(dest_conn)
            finally:
                dest_conn.close()

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.commit()
            except Exception:
                pass
            self._conn.close()
