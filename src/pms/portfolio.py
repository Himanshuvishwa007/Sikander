"""
Portfolio Management System (PMS).
Manages wallet equity tracking, peak-to-trough drawdown, PnL attribution,
and ML conviction-weighted position sizing.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, ROUND_DOWN
from typing import Optional, Any


@dataclass
class AllocationDecision:
    margin_allocated: float
    notional_usdt: float
    quantity: float
    effective_risk_fraction: float
    reason: str


class PortfolioManager:
    """
    Python Portfolio Management System (PMS) decoupling capital allocation from signals and risk.
    """

    def __init__(self, config: Any, initial_balance: float = 100.0, db: Optional[Any] = None):
        self.config = config
        self.db = db
        self._has_synced_exchange: bool = float(initial_balance) > 0
        self.initial_balance = float(initial_balance)
        self.current_balance = float(initial_balance)
        self.peak_equity = float(initial_balance)
        self.daily_start_balance = float(initial_balance)
        self.daily_anchor_date = datetime.now(timezone.utc).date()
        self.realized_pnl = 0.0
        self.daily_realized_pnl_usdt: float = 0.0
        self.consecutive_losses: int = 0
        self.total_trades = 0
        self.winning_trades = 0

    def check_daily_reset(self, now_utc: Optional[datetime] = None) -> bool:
        """Resets daily PnL baseline at UTC midnight and returns True if rolled over."""
        current_date = (now_utc or datetime.now(timezone.utc)).date()
        if current_date > self.daily_anchor_date:
            self.daily_anchor_date = current_date
            if self.current_balance > 0:
                self.daily_start_balance = self.current_balance
            self.daily_realized_pnl_usdt = 0.0
            self.consecutive_losses = 0
            return True
        return False

    def sync_balance(self, exchange_balance: float) -> None:
        """Updates portfolio balance from exchange wallet query."""
        if exchange_balance > 0:
            bal = float(exchange_balance)
            if not self._has_synced_exchange:
                # Anchor baseline equity to actual live exchange wallet on first sync
                self.initial_balance = bal
                self.peak_equity = bal
                self.daily_start_balance = bal
                self._has_synced_exchange = True

            self.current_balance = bal
            if self.current_balance > self.peak_equity:
                self.peak_equity = self.current_balance
            if self.daily_start_balance <= 0:
                self.daily_start_balance = self.current_balance
            if self.db is not None:
                self.db.record_equity_snapshot(
                    balance=self.current_balance,
                    equity=self.current_balance,
                    peak_equity=self.peak_equity,
                    drawdown_pct=self.current_drawdown_pct,
                )

    def record_closed_trade(self, net_pnl_usdt: float) -> None:
        pnl = float(net_pnl_usdt)
        self.realized_pnl += pnl
        self.daily_realized_pnl_usdt += pnl
        self.total_trades += 1
        if pnl > 0:
            self.winning_trades += 1
            self.consecutive_losses = 0
        elif pnl < 0:
            self.consecutive_losses += 1
        self.current_balance = max(0.0, self.current_balance + pnl)
        self.peak_equity = max(self.peak_equity, self.current_balance)

    @property
    def current_drawdown_pct(self) -> float:
        if self.peak_equity <= 0:
            return 0.0
        return max(0.0, (self.peak_equity - self.current_balance) / self.peak_equity)

    @property
    def daily_pnl_pct(self) -> float:
        if self.daily_start_balance <= 0:
            return 0.0
        return (self.current_balance - self.daily_start_balance) / self.daily_start_balance

    def compute_target_allocation(
        self,
        balance: float,
        price: float,
        step_size: float,
        ml_confidence: float = 0.55
    ) -> AllocationDecision:
        """
        Computes target position size based on wallet_risk_fraction, leverage,
        and drawdown-aware scaling.
        """
        if balance <= 0 or price <= 0:
            return AllocationDecision(0.0, 0.0, 0.0, 0.0, "ZERO_BALANCE_OR_PRICE")

        base_fraction = float(getattr(self.config, "wallet_risk_fraction", 1.0))
        leverage = int(getattr(self.config, "leverage", 3))

        # Reserve 8% headroom on small wallets (<$25, so $5 @ 5x = $23 > $20 min notional)
        # and 10% headroom on larger wallets so Binance never throws -2019 Margin is insufficient
        dd = self.current_drawdown_pct
        dd_scaler = 0.75 if dd >= 0.05 and (balance * base_fraction * leverage * 0.75) >= 22.0 else 1.0
        max_cap = 0.92 if balance < 25.0 else 0.90
        eff_fraction = min(base_fraction * dd_scaler, max_cap)

        margin = balance * eff_fraction
        notional = margin * leverage
        raw_qty = notional / price
        qty = float(Decimal(str(raw_qty)).quantize(Decimal(str(step_size)), rounding=ROUND_DOWN))

        return AllocationDecision(
            margin_allocated=margin,
            notional_usdt=qty * price,
            quantity=qty,
            effective_risk_fraction=eff_fraction,
            reason=f"OK (Conviction={ml_confidence*100:.1f}%, DD={dd*100:.2f}%)"
        )
