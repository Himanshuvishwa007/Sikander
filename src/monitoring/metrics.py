"""
Monitoring & Live Telemetry Collector.
Tracks real-time event throughput, sequence gaps, spreads, signal arbitration outcomes,
risk vetoes, maker vs taker execution ratios, and ML calibration performance.
"""

import time
import threading
from dataclasses import dataclass, asdict
from typing import Dict, Any


@dataclass
class MetricsMonitor:
    symbol: str
    started_ts: float = 0.0
    book_updates: int = 0
    trade_events: int = 0
    candle_events: int = 0
    sequence_gaps: int = 0
    resync_count: int = 0
    candidates_generated: int = 0
    arb_approved: int = 0
    arb_conflicts: int = 0
    risk_vetoes: int = 0
    maker_fills: int = 0
    taker_fills: int = 0
    trades_closed: int = 0
    realized_net_pnl_usdt: float = 0.0
    last_spread_bps: float = 0.0
    last_eval_latency_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.started_ts <= 0:
            self.started_ts = time.time()
        self._lock = threading.Lock()

    def inc(self, field_name: str, delta: float = 1.0) -> None:
        with self._lock:
            setattr(self, field_name, getattr(self, field_name) + delta)

    def set_gauge(self, field_name: str, value: float) -> None:
        with self._lock:
            setattr(self, field_name, float(value))

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            d = asdict(self)
        d["uptime_sec"] = round(max(0.0, time.time() - self.started_ts), 1)
        return d
