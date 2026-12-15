"""
Offline Live Research Report Generator.
Reads ONLY data/trade_features.csv and data/execution_log.csv (no network or API keys).
Prints count, win rate, avg gross/fee/net bps, avg hold, and avg entry slippage,
grouped by exit_reason, side, and setup_source.
"""

import argparse
import csv
import os
import sys
from collections import defaultdict
from typing import Dict, List, Any, Optional


def _to_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def load_entry_slippage_map(exec_csv_path: str) -> Dict[str, float]:
    """Maps trade_id (and client_order_id fallback) -> entry slippage_bps from execution_log.csv."""
    slip_by_key: Dict[str, float] = {}
    if not os.path.exists(exec_csv_path):
        return slip_by_key

    with open(exec_csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            role = str(row.get("order_role", "")).upper()
            if role and role != "ENTRY":
                continue
            slip = _to_float(row.get("slippage_bps"))
            if slip is None:
                continue
            tid = str(row.get("trade_id", "")).strip()
            cid = str(row.get("client_order_id", "")).strip()
            if tid and tid not in slip_by_key:
                slip_by_key[tid] = slip
            if cid and cid not in slip_by_key:
                slip_by_key[cid] = slip
    return slip_by_key


def load_closed_trades(trade_csv_path: str, exec_csv_path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(trade_csv_path):
        return []
    slip_map = load_entry_slippage_map(exec_csv_path)
    rows: List[Dict[str, Any]] = []
    with open(trade_csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tid = str(row.get("trade_id", "")).strip()
            entry_oid = str(row.get("entry_order_id", "")).strip()
            slip = slip_map.get(tid)
            if slip is None and entry_oid:
                slip = slip_map.get(entry_oid)
            rows.append({
                "exit_reason": str(row.get("exit_reason") or "UNKNOWN"),
                "side": str(row.get("side") or "UNKNOWN"),
                "setup_source": str(row.get("setup_source") or "UNKNOWN"),
                "held_sec": _to_float(row.get("held_sec")) or 0.0,
                "gross_bps": _to_float(row.get("gross_bps")) or 0.0,
                "fee_bps": _to_float(row.get("fee_bps")) or 0.0,
                "net_bps": _to_float(row.get("net_bps")) or 0.0,
                "entry_slippage_bps": slip,
            })
    return rows


def summarize_group(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(items)
    if n == 0:
        return {
            "n": 0, "win_rate": 0.0, "avg_gross_bps": 0.0, "avg_fee_bps": 0.0,
            "avg_net_bps": 0.0, "avg_hold_sec": 0.0, "avg_entry_slippage_bps": 0.0,
        }
    wins = sum(1 for r in items if r["net_bps"] > 0.0)
    slips = [r["entry_slippage_bps"] for r in items if r["entry_slippage_bps"] is not None]
    return {
        "n": n,
        "win_rate": (wins / n) * 100.0,
        "avg_gross_bps": sum(r["gross_bps"] for r in items) / n,
        "avg_fee_bps": sum(r["fee_bps"] for r in items) / n,
        "avg_net_bps": sum(r["net_bps"] for r in items) / n,
        "avg_hold_sec": sum(r["held_sec"] for r in items) / n,
        "avg_entry_slippage_bps": (sum(slips) / len(slips)) if slips else 0.0,
    }


def format_report(trades_path: str, exec_path: str) -> str:
    rows = load_closed_trades(trades_path, exec_path)
    if not rows:
        return f"No closed trades found in {trades_path}."

    lines: List[str] = []
    overall = summarize_group(rows)
    lines.append("=" * 98)
    lines.append(
        f" OVERALL (n={overall['n']}) | WR={overall['win_rate']:.1f}% | "
        f"Gross={overall['avg_gross_bps']:+.2f}bps | Fee={overall['avg_fee_bps']:.2f}bps | "
        f"Net={overall['avg_net_bps']:+.2f}bps | Hold={overall['avg_hold_sec']:.2f}s | "
        f"EntrySlip={overall['avg_entry_slippage_bps']:+.2f}bps"
    )
    lines.append("=" * 98)

    for field_name, title in (
        ("exit_reason", "BY EXIT REASON"),
        ("side", "BY SIDE"),
        ("setup_source", "BY SETUP SOURCE"),
    ):
        grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        for r in rows:
            grouped[r[field_name]].append(r)

        lines.append(f"\n[{title}]")
        lines.append(
            f"{'Group':32s} {'n':>5s} {'WR%':>7s} {'Gross(bps)':>11s} {'Fee(bps)':>9s} {'Net(bps)':>10s} {'Hold(s)':>9s} {'EntrySlip':>10s}"
        )
        lines.append("-" * 98)
        for key in sorted(grouped.keys()):
            st = summarize_group(grouped[key])
            lines.append(
                f"{key[:32]:32s} {st['n']:5d} {st['win_rate']:6.1f}% "
                f"{st['avg_gross_bps']:+11.2f} {st['avg_fee_bps']:9.2f} "
                f"{st['avg_net_bps']:+10.2f} {st['avg_hold_sec']:9.2f} {st['avg_entry_slippage_bps']:+10.2f}"
            )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline research summary from trade_features.csv and execution_log.csv")
    parser.add_argument("--trades", type=str, default="data/trade_features.csv")
    parser.add_argument("--execs", type=str, default="data/execution_log.csv")
    args = parser.parse_args()
    print(format_report(args.trades, args.execs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
