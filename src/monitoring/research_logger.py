"""
Research CSV Logger — appends execution telemetry (data/execution_log.csv)
and closed-trade microstructure/context feature vectors (data/trade_features.csv).
"""

import csv
import os
import threading
from typing import Any, Dict, List, Optional

from src.microstructure.features import MICROSTRUCTURE_FEATURE_COLUMNS

CONTEXT_FEATURE_COLUMNS: List[str] = [
    "momentum_1m_bps",
    "rsi_1m",
    "ema_bias_1m_bps",
    "adx_5m",
    "atr_5m_bps",
    "realized_vol_5m_bps",
    "trend_15m_bias",
    "vwap_15m",
    "vwap_zscore_15m",
    "regime_5m_code",
]

EXECUTION_LOG_COLUMNS: List[str] = [
    "trade_id",
    "client_order_id",
    "exchange_order_id",
    "symbol",
    "order_role",
    "status",
    "signal_time_ms",
    "send_time_ms",
    "ack_time_ms",
    "fill_time_ms",
    "side",
    "maker_taker",
    "requested_price",
    "fill_price",
    "slippage_bps",
    "filled_qty",
]

TRADE_FEATURES_COLUMNS: List[str] = (
    [
        "trade_id",
        "symbol",
        "entry_order_id",
        "entry_time_ms",
        "exit_time_ms",
        "side",
        "setup_source",
        "decision_reason",
        "exit_reason",
        "held_sec",
        "gross_bps",
        "fee_bps",
        "net_bps",
    ]
    + list(MICROSTRUCTURE_FEATURE_COLUMNS)
    + list(CONTEXT_FEATURE_COLUMNS)
)


class ResearchCsvLogger:
    """Thread-safe append-only CSV logger for execution quality and trade feature datasets."""

    def __init__(
        self,
        execution_log_path: str = "data/execution_log.csv",
        trade_features_path: str = "data/trade_features.csv",
    ):
        self.execution_log_path = execution_log_path
        self.trade_features_path = trade_features_path
        self._lock = threading.Lock()

    def _append_row(self, filepath: str, fieldnames: List[str], row: Dict[str, Any]) -> None:
        if not filepath:
            return
        parent = os.path.dirname(filepath)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with self._lock:
            file_exists = os.path.exists(filepath) and os.path.getsize(filepath) > 0
            with open(filepath, "a", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
                if not file_exists:
                    writer.writeheader()
                writer.writerow(row)

    @staticmethod
    def compute_slippage_bps(side: str, signal_mid: float, fill_price: float, filled_qty: float) -> float:
        if filled_qty <= 0.0 or signal_mid <= 0.0 or fill_price <= 0.0:
            return 0.0
        if str(side).upper() == "BUY":
            return ((fill_price - signal_mid) / signal_mid) * 10000.0
        return ((signal_mid - fill_price) / signal_mid) * 10000.0

    def log_execution(
        self,
        trade_id: str,
        client_order_id: str,
        exchange_order_id: str,
        symbol: str,
        order_role: str,
        status: str,
        signal_time_ms: int,
        send_time_ms: int,
        ack_time_ms: int,
        fill_time_ms: Optional[int],
        side: str,
        maker_taker: str,
        requested_price: float,
        fill_price: float,
        signal_mid: float,
        filled_qty: float,
    ) -> None:
        slip = self.compute_slippage_bps(side, signal_mid, fill_price, filled_qty)
        row = {
            "trade_id": trade_id,
            "client_order_id": client_order_id,
            "exchange_order_id": exchange_order_id,
            "symbol": symbol,
            "order_role": order_role,
            "status": status,
            "signal_time_ms": int(signal_time_ms),
            "send_time_ms": int(send_time_ms),
            "ack_time_ms": int(ack_time_ms),
            "fill_time_ms": int(fill_time_ms) if fill_time_ms else "",
            "side": side,
            "maker_taker": maker_taker,
            "requested_price": round(float(requested_price), 6),
            "fill_price": round(float(fill_price), 6) if fill_price else 0.0,
            "slippage_bps": round(slip, 4),
            "filled_qty": float(filled_qty),
        }
        self._append_row(self.execution_log_path, EXECUTION_LOG_COLUMNS, row)

    def log_closed_trade(
        self,
        trade_id: str,
        symbol: str,
        entry_order_id: str,
        entry_time_ms: int,
        exit_time_ms: int,
        side: str,
        setup_source: str,
        decision_reason: str,
        exit_reason: str,
        held_sec: float,
        gross_bps: float,
        fee_bps: float,
        net_bps: float,
        entry_features: Optional[Dict[str, float]] = None,
    ) -> None:
        row: Dict[str, Any] = {
            "trade_id": trade_id,
            "symbol": symbol,
            "entry_order_id": entry_order_id,
            "entry_time_ms": int(entry_time_ms),
            "exit_time_ms": int(exit_time_ms),
            "side": side,
            "setup_source": setup_source,
            "decision_reason": decision_reason,
            "exit_reason": exit_reason,
            "held_sec": round(float(held_sec), 3),
            "gross_bps": round(float(gross_bps), 4),
            "fee_bps": round(float(fee_bps), 4),
            "net_bps": round(float(net_bps), 4),
        }
        feats = entry_features or {}
        for col in MICROSTRUCTURE_FEATURE_COLUMNS + CONTEXT_FEATURE_COLUMNS:
            row[col] = feats.get(col, "")
        self._append_row(self.trade_features_path, TRADE_FEATURES_COLUMNS, row)
