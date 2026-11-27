"""
SQLite Data Storage Layer (Portable Single-File Relational Database).
Persists candles, Quant+ML signals, OMS orders, executed trades, risk events,
equity snapshots, and post-trade reconciliations into a single self-contained .db file
for easy EC2-to-local export and inspection.
"""

import os
import sqlite3
import threading
import json
from datetime import datetime, timezone
from typing import Optional, Dict, Any, List


class TradingDatabase:
    """Thread-safe persistent relational store for Sikander institutional components."""

    def __init__(self, db_path: str = "data/sikander.db"):
        self.db_path = db_path
        if db_path != ":memory:":
            parent = os.path.dirname(os.path.abspath(db_path))
            os.makedirs(parent, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        if db_path != ":memory:":
            # Keep single-file rollback journal so copying the .db file from EC2 captures all data
            self._conn.execute("PRAGMA journal_mode=DELETE;")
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
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_candles_sym_ts ON candles(symbol, timestamp);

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
                """
            )
            self._conn.commit()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    def record_candle(self, timestamp: int, symbol: str, o: float, h: float, l: float, c: float, v: float) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO candles (timestamp, symbol, open, high, low, close, volume, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (timestamp, symbol, o, h, l, c, v, self._now_iso())
            )
            self._conn.commit()

    def record_signal(
        self, symbol: str, quant_setup: str, quant_side: str,
        ml_probability: float, approved: bool, reason: str, close_price: float
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO signals (timestamp, symbol, quant_setup, quant_side, ml_probability, approved, reason, close_price) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (self._now_iso(), symbol, quant_setup, quant_side, float(ml_probability), 1 if approved else 0, reason, float(close_price))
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
                    status = excluded.status,
                    updated_at = excluded.updated_at
                """,
                (client_order_id, exchange_order_id, symbol, side, order_type, quantity, price, trigger_price, status, parent_order_id, now, now)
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
                (symbol, side, entry_price, exit_price, quantity, gross_pnl, fee, net_pnl, pnl_pct, exit_reason, entry_time or now, now)
            )
            self._conn.commit()

    def record_risk_event(self, symbol: str, event_type: str, severity: str, details: Dict[str, Any]) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO risk_events (timestamp, symbol, event_type, severity, details) VALUES (?, ?, ?, ?, ?)",
                (self._now_iso(), symbol, event_type, severity, json.dumps(details))
            )
            self._conn.commit()

    def record_equity_snapshot(self, balance: float, equity: float, peak_equity: float, drawdown_pct: float) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO equity_snapshots (timestamp, balance, equity, peak_equity, drawdown_pct) VALUES (?, ?, ?, ?, ?)",
                (self._now_iso(), balance, equity, peak_equity, drawdown_pct)
            )
            self._conn.commit()

    def record_reconciliation(
        self, symbol: str, status: str, local_qty: float, exchange_qty: float, details: Dict[str, Any]
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO reconciliations (timestamp, symbol, status, local_qty, exchange_qty, details) VALUES (?, ?, ?, ?, ?, ?)",
                (self._now_iso(), symbol, status, float(local_qty), float(exchange_qty), json.dumps(details))
            )
            self._conn.commit()

    def get_counts(self) -> Dict[str, int]:
        tables = ["candles", "signals", "orders", "trades", "risk_events", "equity_snapshots", "reconciliations"]
        with self._lock:
            out = {}
            for tbl in tables:
                row = self._conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()
                out[tbl] = int(row[0]) if row else 0
            return out

    def get_recent_orders(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM orders ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    def backup_to(self, dest_path: str) -> None:
        """Creates a consistent hot backup copy of the SQLite database file."""
        parent = os.path.dirname(os.path.abspath(dest_path))
        os.makedirs(parent, exist_ok=True)
        with self._lock:
            dest_conn = sqlite3.connect(dest_path)
            try:
                self._conn.backup(dest_conn)
            finally:
                dest_conn.close()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
