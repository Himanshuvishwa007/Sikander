"""
Post-Trade System: Reconciliation, P&L Attribution, and Reporting.
Reconciles exchange flat/open position status against OMS/PMS state,
computes realized PnL & fees, and persists trade records to Database & CSV/JSON.
"""

import logging
from dataclasses import dataclass
from typing import Optional, Any

log = logging.getLogger("Sikander.PostTrade")


@dataclass
class ClosedTradeSummary:
    symbol: str
    side: str
    entry_price: float
    exit_price: float
    quantity: float
    gross_pnl: float
    fee: float
    net_pnl: float
    pnl_pct: float
    exit_reason: str


class PostTradeSystem:
    """
    Handles post-trade reconciliation, P&L calculation, and reporting.
    """

    def __init__(
        self,
        symbol: str,
        pms: Optional[Any] = None,
        oms: Optional[Any] = None,
        db: Optional[Any] = None,
        recorder: Optional[Any] = None,
        fee_rate_per_side: float = 0.0004,
    ):
        self.symbol = symbol.upper()
        self.pms = pms
        self.oms = oms
        self.db = db
        self.recorder = recorder
        self.fee_rate_per_side = fee_rate_per_side

    def reconcile_closed_position(
        self,
        side: str,
        entry_price: float,
        exit_price: float,
        quantity: float,
        exit_reason: str = "EXCHANGE_CLOSE",
        leverage: int = 3,
        duration_candles: int = 1,
        held_sec: float = 0.0,
    ) -> ClosedTradeSummary:
        """
        Reconciles a closed position, updates PMS equity, closes OMS brackets,
        and logs P&L attribution to database and CSV/JSON recorder.
        """
        if side == "BUY":
            gross = (exit_price - entry_price) * quantity
            move_bps = ((exit_price - entry_price) / entry_price) * 10000.0 if entry_price > 0 else 0.0
        else:
            gross = (entry_price - exit_price) * quantity
            move_bps = ((entry_price - exit_price) / entry_price) * 10000.0 if entry_price > 0 else 0.0

        fee = (entry_price * quantity + exit_price * quantity) * self.fee_rate_per_side
        net = gross - fee
        margin = (entry_price * quantity) / max(leverage, 1)
        pnl_pct = (net / margin * 100.0) if margin > 0 else 0.0

        if self.pms is not None:
            self.pms.record_closed_trade(net)

        if self.oms is not None:
            self.oms.clear_active_brackets()

        if self.db is not None:
            self.db.record_trade(
                symbol=self.symbol,
                side=side,
                entry_price=entry_price,
                exit_price=exit_price,
                quantity=quantity,
                gross_pnl=round(gross, 4),
                fee=round(fee, 4),
                net_pnl=round(net, 4),
                pnl_pct=round(pnl_pct, 2),
                exit_reason=exit_reason,
            )
            if hasattr(self.db, "record_reconciliation"):
                self.db.record_reconciliation(
                    symbol=self.symbol,
                    status="RECONCILED_FLAT",
                    local_qty=0.0,
                    exchange_qty=0.0,
                    details={"exit_reason": exit_reason, "net_pnl": round(net, 4), "held_sec": round(held_sec, 2), "move_bps": round(move_bps, 2)},
                )

        if self.recorder is not None and self.pms is not None:
            self.recorder.record_trade_close(
                symbol=self.symbol,
                exit_price=exit_price,
                exit_reason=exit_reason,
                current_balance=self.pms.current_balance,
                duration_candles=duration_candles,
            )

        log.info(
            f"[{self.symbol}] [PostTrade] Reconciled {side} close @ {exit_price:.2f} | "
            f"Reason={exit_reason} | Held={held_sec:.1f}s | Move={move_bps:+.2f}bps | "
            f"Gross={gross:+.4f} | Fee={fee:.4f} | Net={net:+.4f} USDT ({pnl_pct:+.2f}%)"
        )

        return ClosedTradeSummary(
            symbol=self.symbol,
            side=side,
            entry_price=entry_price,
            exit_price=exit_price,
            quantity=quantity,
            gross_pnl=round(gross, 4),
            fee=round(fee, 4),
            net_pnl=round(net, 4),
            pnl_pct=round(pnl_pct, 2),
            exit_reason=exit_reason,
        )

    def record_startup_sync(self, exchange_qty: float, status: str = "STARTUP_SYNC") -> None:
        if self.db is not None and hasattr(self.db, "record_reconciliation"):
            self.db.record_reconciliation(
                symbol=self.symbol,
                status=status,
                local_qty=exchange_qty,
                exchange_qty=exchange_qty,
                details={"note": "Position synced from exchange"},
            )
