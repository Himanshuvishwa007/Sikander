"""
Live Start Validation Gate for Sikander.
Verifies data/validation_report.json freshness, out-of-sample thresholds,
and current strategy+config SHA-256 hash before allowing live trading.
"""

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import get_config

# ==============================================================================
# LIVE GATE THRESHOLDS
# ==============================================================================
MIN_OOS_DAYS: int = 10
MIN_OOS_TRADES: int = 300
MIN_OOS_CI95_LOW_BPS: float = 0.0
MIN_OOS_POSITIVE_DAY_FRACTION: float = 0.6
MAX_REPORT_AGE_DAYS: float = 14.0
DEFAULT_REPORT_PATH: str = "data/validation_report.json"
HASHED_STRATEGY_FILES: Tuple[str, ...] = (
    "src/alpha/alpha_engine.py",
    "src/arbitration/arbitrator.py",
    "src/risk/risk_engine.py",
)


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def compute_strategy_hash(config: Any, repo_root: Optional[str] = None) -> str:
    """Computes SHA-256 over core strategy/risk source files plus effective execution/risk config."""
    root = repo_root or _repo_root()
    h = hashlib.sha256()

    for rel_path in HASHED_STRATEGY_FILES:
        abs_path = os.path.join(root, rel_path)
        h.update(rel_path.encode("utf-8"))
        h.update(b"\x00")
        with open(abs_path, "rb") as f:
            raw = f.read().replace(b"\r\n", b"\n")
        h.update(raw)
        h.update(b"\x00")

    effective_cfg = {
        "tp_bps": float(getattr(config, "tp_bps", 0.0)),
        "sl_bps": float(getattr(config, "sl_bps", 0.0)),
        "max_hold_sec": float(getattr(config, "max_hold_sec", 0.0)),
        "min_hold_sec": float(getattr(config, "min_hold_sec", 0.0)),
        "execution_mode": str(getattr(config, "execution_mode", "")).lower(),
        "maker_fee_bps": float(getattr(config, "maker_fee_bps", 0.0)),
        "taker_fee_bps": float(getattr(config, "taker_fee_bps", 0.0)),
        "use_ml_filter": bool(getattr(config, "use_ml_filter", True)),
    }
    h.update(json.dumps(effective_cfg, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    return h.hexdigest()


def _parse_iso_utc(raw: str) -> datetime:
    s = str(raw).strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def check_live_gate(
    config: Any,
    report_path: str = DEFAULT_REPORT_PATH,
    now_utc: Optional[datetime] = None,
    repo_root: Optional[str] = None,
) -> Tuple[bool, str]:
    """
    Validates data/validation_report.json against live safety thresholds and strategy hash.
    Returns (passed, message).
    """
    root = repo_root or _repo_root()
    resolved_report = report_path if os.path.isabs(report_path) else os.path.join(root, report_path)
    if not os.path.exists(resolved_report):
        return False, f"Validation report missing at {resolved_report}"

    try:
        with open(resolved_report, "r", encoding="utf-8") as f:
            report = json.load(f)
    except Exception as e:
        return False, f"Failed reading validation report ({resolved_report}): {e}"

    if not isinstance(report, dict):
        return False, "Validation report root must be a JSON object"

    required = (
        "generated_at",
        "strategy_hash",
        "oos_days",
        "oos_trades",
        "oos_mean_net_bps",
        "oos_ci95_low_bps",
        "oos_positive_day_fraction",
    )
    missing = [k for k in required if k not in report]
    if missing:
        return False, f"Validation report missing keys: {', '.join(missing)}"

    failures = []
    now_dt = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    try:
        gen_dt = _parse_iso_utc(report["generated_at"])
        age_days = (now_dt - gen_dt).total_seconds() / 86400.0
        if age_days > MAX_REPORT_AGE_DAYS:
            failures.append(f"report expired ({age_days:.2f}d > {MAX_REPORT_AGE_DAYS:.1f}d)")
        elif age_days < -0.01:
            failures.append(f"report timestamp is in the future ({age_days:.2f}d)")
    except Exception as e:
        failures.append(f"invalid generated_at ({e})")

    try:
        oos_days = int(report["oos_days"])
        oos_trades = int(report["oos_trades"])
        oos_ci95_low = float(report["oos_ci95_low_bps"])
        pos_frac = float(report["oos_positive_day_fraction"])
        oos_mean = float(report["oos_mean_net_bps"])
    except (TypeError, ValueError) as e:
        return False, f"Invalid numeric field in validation report: {e}"

    if oos_days < MIN_OOS_DAYS:
        failures.append(f"oos_days={oos_days} < {MIN_OOS_DAYS}")
    if oos_trades < MIN_OOS_TRADES:
        failures.append(f"oos_trades={oos_trades} < {MIN_OOS_TRADES}")
    if oos_ci95_low <= MIN_OOS_CI95_LOW_BPS:
        failures.append(f"oos_ci95_low_bps={oos_ci95_low:.4f} <= {MIN_OOS_CI95_LOW_BPS}")
    if pos_frac < MIN_OOS_POSITIVE_DAY_FRACTION:
        failures.append(f"oos_positive_day_fraction={pos_frac:.3f} < {MIN_OOS_POSITIVE_DAY_FRACTION}")

    try:
        expected_hash = compute_strategy_hash(config, repo_root=root)
        actual_hash = str(report.get("strategy_hash", "")).strip()
        if actual_hash != expected_hash:
            failures.append(f"strategy_hash mismatch (report={actual_hash[:12]} != current={expected_hash[:12]})")
    except Exception as e:
        failures.append(f"strategy_hash check error: {e}")

    if failures:
        return False, "; ".join(failures)

    return True, (
        f"LIVE GATE PASSED | oos_days={oos_days} | oos_trades={oos_trades} | "
        f"mean={oos_mean:+.2f}bps | ci95_low={oos_ci95_low:+.2f}bps | "
        f"pos_days={pos_frac:.1%} | hash={expected_hash[:12]}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate live start gate against data/validation_report.json")
    parser.add_argument("--env", type=str, default="prod", choices=["dev", "test", "prod"])
    parser.add_argument("--report", type=str, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()

    cfg = get_config(args.env)
    passed, msg = check_live_gate(cfg, report_path=args.report)
    print(msg)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
