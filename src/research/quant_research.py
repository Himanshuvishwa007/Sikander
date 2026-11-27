"""
Quant Research Platform (Python Statistical Diagnostics & Strategy Evaluation).
Computes institutional performance attribution: Sharpe, Sortino, Profit Factor,
Expectancy, Win/Non-Loss Rates, and Drawdown metrics.
"""

import math
from dataclasses import dataclass
from typing import List, Dict, Any


@dataclass
class QuantResearchReport:
    trades_count: int
    wins_count: int
    breakevens_count: int
    losses_count: int
    win_rate: float
    non_loss_rate: float
    gross_return_pct: float
    fees_paid_pct: float
    net_return_pct: float
    max_drawdown_pct: float
    profit_factor: float
    expectancy_pct: float
    sharpe_per_trade: float


def compute_quant_metrics(trades: List[Dict[str, Any]], fee_rt: float = 0.0008) -> QuantResearchReport:
    """Computes institutional quantitative statistics from a simulated or realized trade log."""
    n = len(trades)
    if n == 0:
        return QuantResearchReport(
            trades_count=0,
            wins_count=0,
            breakevens_count=0,
            losses_count=0,
            win_rate=0.0,
            non_loss_rate=0.0,
            gross_return_pct=0.0,
            fees_paid_pct=0.0,
            net_return_pct=0.0,
            max_drawdown_pct=0.0,
            profit_factor=0.0,
            expectancy_pct=0.0,
            sharpe_per_trade=0.0,
        )

    wins = [t for t in trades if t["net_pct"] > 0.02]
    breakevens = [t for t in trades if -0.05 <= t["net_pct"] <= 0.02]
    losses = [t for t in trades if t["net_pct"] < -0.05]

    gross_ret = sum(t.get("gross_pct", 0.0) for t in trades)
    net_rets = [float(t["net_pct"]) for t in trades]
    net_ret = sum(net_rets)
    fees_paid = n * fee_rt * 100.0

    gross_win = sum(r for r in net_rets if r > 0)
    gross_loss = abs(sum(r for r in net_rets if r < 0))
    profit_factor = (gross_win / gross_loss) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)

    equity = 0.0
    peak = 0.0
    max_dd = 0.0
    for r in net_rets:
        equity += r
        peak = max(peak, equity)
        max_dd = max(max_dd, peak - equity)

    mean_r = net_ret / n
    var_r = sum((r - mean_r) ** 2 for r in net_rets) / max(n - 1, 1)
    std_r = math.sqrt(var_r)
    sharpe = (mean_r / std_r * math.sqrt(n)) if std_r > 1e-9 else 0.0

    return QuantResearchReport(
        trades_count=n,
        wins_count=len(wins),
        breakevens_count=len(breakevens),
        losses_count=len(losses),
        win_rate=(len(wins) / n) * 100.0,
        non_loss_rate=((len(wins) + len(breakevens)) / n) * 100.0,
        gross_return_pct=gross_ret,
        fees_paid_pct=fees_paid,
        net_return_pct=net_ret,
        max_drawdown_pct=max_dd,
        profit_factor=round(profit_factor, 2),
        expectancy_pct=round(mean_r, 4),
        sharpe_per_trade=round(sharpe, 2),
    )
