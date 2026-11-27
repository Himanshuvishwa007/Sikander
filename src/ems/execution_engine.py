"""
Execution Management System (EMS) — Binance USDT-M Futures Execution Adapter.
Decouples order routing, precision rounding, and conditional algo dispatch from the OMS and Strategy.
"""

import logging
from typing import Dict, Any, Optional, List
from src.exchange import BinanceExchange
from src.oms.order_manager import OrderManager, OrderStatus, ManagedOrder

log = logging.getLogger("Sikander.EMS")


class BinanceExecutionEngine:
    """
    Institutional Execution Engine (EMS) handling smart order dispatch to Binance Futures.
    """

    def __init__(self, exchange: BinanceExchange, oms: OrderManager):
        self.exchange = exchange
        self.oms = oms

    def get_filters(self, symbol: str) -> Dict[str, float]:
        return self.exchange.get_symbol_filters(symbol)

    def submit_market_entry(self, symbol: str, side: str, qty: float, ref_price: float) -> ManagedOrder:
        """Creates OMS order, dispatches MARKET order to Binance, and updates state."""
        order = self.oms.create_order(
            symbol=symbol, side=side, order_type="MARKET", quantity=qty, price=ref_price
        )
        self.oms.transition(order.client_order_id, OrderStatus.SUBMITTED)
        try:
            resp = self.exchange.create_market_order(symbol=symbol, side=side, qty=qty)
            ex_id = str(resp.get("orderId", "")) if isinstance(resp, dict) else ""
            self.oms.transition(order.client_order_id, OrderStatus.FILLED, exchange_order_id=ex_id)
            return order
        except Exception as e:
            self.oms.transition(order.client_order_id, OrderStatus.REJECTED)
            log.error(f"[EMS] Market entry rejected for {symbol} ({side} {qty}): {e}")
            raise

    def submit_conditional_bracket(
        self,
        symbol: str,
        side: str,
        order_type: str,
        trigger_price: float,
        qty: float,
        parent_order_id: Optional[str] = None
    ) -> ManagedOrder:
        """Dispatches a conditional STOP_MARKET or TAKE_PROFIT_MARKET algo order."""
        order = self.oms.create_order(
            symbol=symbol,
            side=side,
            order_type=order_type,
            quantity=qty,
            trigger_price=trigger_price,
            parent_order_id=parent_order_id,
        )
        self.oms.transition(order.client_order_id, OrderStatus.SUBMITTED)
        try:
            algo_id = self.exchange.place_algo_order(
                symbol=symbol,
                side=side,
                order_type=order_type,
                trigger_price=trigger_price,
                qty=qty,
            )
            self.oms.transition(order.client_order_id, OrderStatus.OPEN, exchange_order_id=str(algo_id))
            return order
        except Exception as e:
            self.oms.transition(order.client_order_id, OrderStatus.REJECTED)
            log.error(f"[EMS] Algo bracket {order_type} rejected @ {trigger_price}: {e}")
            raise

    def cancel_conditional_order(self, symbol: str, client_order_id: Optional[str], algo_id: Optional[str]) -> None:
        if algo_id:
            self.exchange.cancel_algo_order(symbol, algo_id)
        if client_order_id and client_order_id in self.oms.orders:
            self.oms.transition(client_order_id, OrderStatus.CANCELLED)

    def cancel_all_symbol_orders(self, symbol: str, algo_ids: Optional[List[Optional[str]]] = None) -> None:
        self.exchange.cancel_all_algo_orders(symbol, algo_ids)
        self.oms.clear_active_brackets()
