"""
Independent Risk Management Engine.
Operates autonomously from Quant/ML signals with hard pre-trade veto power,
circuit breakers (daily loss & max drawdown), leverage caps, and bracket SL/TP validation.
"""

import logging
from dataclasses import dataclass
from decimal import Decimal, ROUND_UP, ROUND_DOWN
from typing import Optional, Any

log = logging.getLogger("Sikander.Risk")


@dataclass
class RiskCheckResult:
    approved: bool
    reason: str
    code: str


@dataclass
class RiskTargets:
    entry_price: float
    take_profit: float
    stop_loss: float
    risk_reward_ratio: float
    tp_pct: float
    sl_pct: float


class IndependentRiskEngine:
    """
    Institutional Risk Engine enforcing non-negotiable safety limits before EMS execution.
    """

    def __init__(self, config: Any, db: Optional[Any] = None):
        self.config = config
        self.db = db
        self.max_leverage = int(getattr(config, "max_allowed_leverage", 10))
        self.max_daily_loss_pct = float(getattr(config, "max_daily_loss_pct", 0.12))
        self.max_daily_loss_usdt = float(getattr(config, "max_daily_loss_usdt", 0.5))
        self.max_consec_losses = int(getattr(config, "max_consec_losses", 6))
        self.max_drawdown_pct = float(getattr(config, "max_drawdown_pct", 0.15))
        self.max_position_notional_usdt = float(getattr(config, "max_position_notional_usdt", 50000.0))
        self.halted: bool = False
        self.halt_code: str = ""
        self.halt_reason: str = ""

    def reset_daily_halt(self) -> None:
        """Clears daily loss / consecutive-loss halts at UTC midnight while preserving sticky max-drawdown halts."""
        if self.halted and self.halt_code in ("DAILY_LOSS_HALT", "DAILY_LOSS_USDT_HALT", "CONSEC_LOSSES_HALT"):
            log.info(f"[RISK] New UTC day detected — clearing {self.halt_code} circuit breaker")
            self.halted = False
            self.halt_code = ""
            self.halt_reason = ""

    def check_trade_loss_limits(
        self,
        symbol: str,
        consecutive_losses: int = 0,
        daily_realized_pnl_usdt: float = 0.0,
    ) -> Optional[RiskCheckResult]:
        if self.max_consec_losses > 0 and consecutive_losses >= self.max_consec_losses:
            self.halted = True
            self.halt_code = "CONSEC_LOSSES_HALT"
            self.halt_reason = f"Consecutive losses limit reached ({consecutive_losses} >= {self.max_consec_losses})"
            return self._veto(symbol, "CONSEC_LOSSES_HALT", self.halt_reason)
        if self.max_daily_loss_usdt > 0 and (-daily_realized_pnl_usdt) > self.max_daily_loss_usdt:
            self.halted = True
            self.halt_code = "DAILY_LOSS_USDT_HALT"
            self.halt_reason = (
                f"Daily realized loss breached ({daily_realized_pnl_usdt:+.4f} USDT < -{self.max_daily_loss_usdt:.4f} USDT)"
            )
            return self._veto(symbol, "DAILY_LOSS_USDT_HALT", self.halt_reason)
        return None

    def pre_trade_check(
        self,
        symbol: str,
        side: str,
        quantity: float,
        price: float,
        balance: float,
        min_notional: float,
        in_trade: bool,
        cooldown: int,
        exchange_position: float,
        drawdown_pct: float = 0.0,
        daily_pnl_pct: float = 0.0,
        spread_bps: Optional[float] = None,
        book_depth_usdt: Optional[float] = None,
        expected_net_edge_bps: Optional[float] = None,
        cooldown_remaining_sec: float = 0.0,
        consecutive_losses: int = 0,
        daily_realized_pnl_usdt: float = 0.0,
    ) -> RiskCheckResult:
        """Executes hard pre-trade Position, Loss, Cooldown, and L2 Liquidity checks."""
        if self.halted:
            return self._veto(symbol, "CIRCUIT_BREAKER_HALT", f"Trading halted: {self.halt_reason}")

        if drawdown_pct >= self.max_drawdown_pct:
            self.halted = True
            self.halt_code = "MAX_DRAWDOWN_HALT"
            self.halt_reason = f"Max drawdown breached ({drawdown_pct*100:.2f}% >= {self.max_drawdown_pct*100:.2f}%)"
            return self._veto(symbol, "MAX_DRAWDOWN_HALT", self.halt_reason)

        if daily_pnl_pct <= -self.max_daily_loss_pct:
            self.halted = True
            self.halt_code = "DAILY_LOSS_HALT"
            self.halt_reason = f"Max daily loss breached ({daily_pnl_pct*100:.2f}% <= -{self.max_daily_loss_pct*100:.2f}%)"
            return self._veto(symbol, "DAILY_LOSS_HALT", self.halt_reason)

        loss_veto = self.check_trade_loss_limits(
            symbol=symbol,
            consecutive_losses=consecutive_losses,
            daily_realized_pnl_usdt=daily_realized_pnl_usdt,
        )
        if loss_veto is not None:
            return loss_veto

        if in_trade or exchange_position != 0:
            return self._veto(symbol, "ALREADY_IN_POSITION", "Position already open")

        if cooldown > 0 or cooldown_remaining_sec > 0.0:
            return self._veto(
                symbol,
                "COOLDOWN_ACTIVE",
                f"Cooldown active ({cooldown_remaining_sec:.1f}s / {cooldown} units left)",
            )

        leverage = int(getattr(self.config, "leverage", 3))
        if leverage > self.max_leverage:
            return self._veto(symbol, "LEVERAGE_EXCEEDED", f"Leverage {leverage}x exceeds max {self.max_leverage}x")

        notional = quantity * price
        if quantity <= 0 or notional < min_notional:
            return self._veto(
                symbol,
                "MIN_NOTIONAL_NOT_MET",
                f"Order notional ${notional:.2f} < exchange min ${min_notional:.2f} (Balance: {balance:.2f} USDT @ {leverage}x)"
            )

        if notional > self.max_position_notional_usdt:
            return self._veto(
                symbol,
                "MAX_NOTIONAL_EXCEEDED",
                f"Order notional ${notional:.2f} exceeds max cap ${self.max_position_notional_usdt:.2f}"
            )

        # Microstructure Liquidity & Edge Checks
        max_spread = float(getattr(self.config, "max_spread_bps", 3.5))
        if spread_bps is not None and spread_bps > max_spread:
            return self._veto(
                symbol,
                "SPREAD_TOO_WIDE",
                f"Spread {spread_bps:.2f}bps > max {max_spread:.2f}bps",
            )

        min_depth = float(getattr(self.config, "min_book_depth_usdt", 2500.0))
        depth_mult = float(getattr(self.config, "min_depth_coverage_mult", 2.0))
        req_depth = max(min_depth, notional * depth_mult)
        if book_depth_usdt is not None and book_depth_usdt < req_depth:
            return self._veto(
                symbol,
                "LOW_BOOK_LIQUIDITY",
                f"Top-5 book depth ${book_depth_usdt:.2f} < required ${req_depth:.2f}",
            )

        min_net_edge = float(getattr(self.config, "min_net_edge_bps", 1.5))
        if expected_net_edge_bps is not None and expected_net_edge_bps < min_net_edge:
            return self._veto(
                symbol,
                "INSUFFICIENT_NET_EDGE",
                f"Expected net edge {expected_net_edge_bps:.2f}bps < min {min_net_edge:.2f}bps",
            )

        return RiskCheckResult(approved=True, reason="RISK_APPROVED", code="OK")

    def calculate_targets(
        self,
        side: str,
        entry_price: float,
        tick_size: float
    ) -> RiskTargets:
        tick_dec = Decimal(str(tick_size))
        entry_dec = Decimal(str(entry_price))
        sl_pct_val = float(getattr(self.config, "sl_pct", 0.009))
        tp_pct_val = float(getattr(self.config, "tp_pct_min", 0.014))
        sl_dec_pct = Decimal(str(sl_pct_val))
        tp_dec_pct = Decimal(str(tp_pct_val))

        if side == "BUY":
            sl_dec = (entry_dec * (Decimal("1") - sl_dec_pct)).quantize(tick_dec, rounding=ROUND_DOWN)
            tp_dec = (entry_dec * (Decimal("1") + tp_dec_pct)).quantize(tick_dec, rounding=ROUND_UP)
        else:
            sl_dec = (entry_dec * (Decimal("1") + sl_dec_pct)).quantize(tick_dec, rounding=ROUND_UP)
            tp_dec = (entry_dec * (Decimal("1") - tp_dec_pct)).quantize(tick_dec, rounding=ROUND_DOWN)

        tp = float(tp_dec)
        sl = float(sl_dec)
        pot_profit = abs(tp - entry_price)
        pot_loss = abs(entry_price - sl)
        rrr = (pot_profit / pot_loss) if pot_loss > 0 else 0.0

        return RiskTargets(
            entry_price=entry_price,
            take_profit=tp,
            stop_loss=sl,
            risk_reward_ratio=round(rrr, 2),
            tp_pct=(pot_profit / entry_price) if entry_price > 0 else tp_pct_val,
            sl_pct=(pot_loss / entry_price) if entry_price > 0 else sl_pct_val,
        )

    def check_trailing_stop(
        self,
        side: str,
        entry_price: float,
        current_price: float,
        current_sl: float,
        tick_size: float
    ) -> Optional[float]:
        trigger_pct = getattr(self.config, "breakeven_trigger_pct", 0.011)
        buffer_pct = getattr(self.config, "breakeven_buffer_pct", 0.0012)
        profit_lock_trigger = getattr(self.config, "profit_lock_trigger_pct", 0.0125)
        profit_lock_target = getattr(self.config, "profit_lock_target_pct", 0.006)

        tick_dec = Decimal(str(tick_size))
        entry_dec = Decimal(str(entry_price))

        if side == "BUY":
            gain_pct = (current_price - entry_price) / entry_price
            if gain_pct >= profit_lock_trigger:
                target_sl = float((entry_dec * (Decimal("1") + Decimal(str(profit_lock_target)))).quantize(tick_dec, rounding=ROUND_DOWN))
                if target_sl > current_sl:
                    return target_sl
            elif gain_pct >= trigger_pct:
                target_sl = float((entry_dec * (Decimal("1") + Decimal(str(buffer_pct)))).quantize(tick_dec, rounding=ROUND_DOWN))
                if target_sl > current_sl:
                    return target_sl
        else:
            gain_pct = (entry_price - current_price) / entry_price
            if gain_pct >= profit_lock_trigger:
                target_sl = float((entry_dec * (Decimal("1") - Decimal(str(profit_lock_target)))).quantize(tick_dec, rounding=ROUND_UP))
                if target_sl < current_sl:
                    return target_sl
            elif gain_pct >= trigger_pct:
                target_sl = float((entry_dec * (Decimal("1") - Decimal(str(buffer_pct)))).quantize(tick_dec, rounding=ROUND_UP))
                if target_sl < current_sl:
                    return target_sl
        return None

    def _veto(self, symbol: str, code: str, reason: str) -> RiskCheckResult:
        if self.db is not None:
            self.db.record_risk_event(symbol, code, "WARNING", {"reason": reason})
        return RiskCheckResult(approved=False, reason=reason, code=code)
