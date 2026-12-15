"""
Lightweight Order Management System (OMS).
Maintains deterministic order lifecycles, clientOrderId generation, bracket SL/TP linking,
and relational database state persistence.
"""

import uuid
import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, Dict, Any

log = logging.getLogger("Sikander.OMS")


class OrderStatus(Enum):
    CREATED = "CREATED"
    SUBMITTED = "SUBMITTED"
    OPEN = "OPEN"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    EXPIRED = "EXPIRED"
    REJECTED = "REJECTED"
    UNKNOWN = "UNKNOWN"


@dataclass
class ManagedOrder:
    client_order_id: str
    symbol: str
    side: str
    order_type: str
    quantity: float
    price: Optional[float] = None
    trigger_price: Optional[float] = None
    exchange_order_id: Optional[str] = None
    status: OrderStatus = OrderStatus.CREATED
    parent_order_id: Optional[str] = None
    filled_qty: float = 0.0
    avg_fill_price: Optional[float] = None
    time_in_force: str = "GTC"
    send_ts_ms: Optional[int] = None
    ack_ts_ms: Optional[int] = None
    fill_ts_ms: Optional[int] = None


class OrderManager:
    """
    Lightweight OMS tracking entry orders and attached SL/TP conditional bracket orders.
    """

    def __init__(self, db: Optional[Any] = None):
        self.db = db
        self.orders: Dict[str, ManagedOrder] = {}
        self.active_entry_id: Optional[str] = None
        self.active_sl_id: Optional[str] = None
        self.active_tp_id: Optional[str] = None

    def create_order(
        self,
        symbol: str,
        side: str,
        order_type: str,
        quantity: float,
        price: Optional[float] = None,
        trigger_price: Optional[float] = None,
        parent_order_id: Optional[str] = None,
        time_in_force: str = "GTC",
    ) -> ManagedOrder:
        cid = f"sik_{symbol.lower()}_{uuid.uuid4().hex[:12]}"
        order = ManagedOrder(
            client_order_id=cid,
            symbol=symbol.upper(),
            side=side.upper(),
            order_type=order_type.upper(),
            quantity=float(quantity),
            price=price,
            trigger_price=trigger_price,
            status=OrderStatus.CREATED,
            parent_order_id=parent_order_id,
            time_in_force=time_in_force,
        )
        self.orders[cid] = order
        self._persist(order)
        return order

    def transition(
        self,
        client_order_id: str,
        new_status: OrderStatus,
        exchange_order_id: Optional[str] = None,
        fill_price: Optional[float] = None,
        filled_qty: Optional[float] = None,
        fill_ts_ms: Optional[int] = None,
        send_ts_ms: Optional[int] = None,
        ack_ts_ms: Optional[int] = None,
    ) -> ManagedOrder:
        order = self.orders[client_order_id]
        order.status = new_status
        if exchange_order_id is not None:
            order.exchange_order_id = str(exchange_order_id)
        if fill_price is not None:
            order.price = float(fill_price)
            order.avg_fill_price = float(fill_price)
        if filled_qty is not None:
            order.filled_qty = float(filled_qty)
        elif new_status == OrderStatus.FILLED and order.filled_qty <= 0:
            order.filled_qty = order.quantity
        if send_ts_ms is not None and send_ts_ms > 0:
            order.send_ts_ms = int(send_ts_ms)
        if ack_ts_ms is not None and ack_ts_ms > 0:
            order.ack_ts_ms = int(ack_ts_ms)
        if fill_ts_ms is not None and fill_ts_ms > 0:
            order.fill_ts_ms = int(fill_ts_ms)
        self._persist(order)
        return order

    def register_bracket(self, entry_cid: str, sl_cid: Optional[str], tp_cid: Optional[str]) -> None:
        self.active_entry_id = entry_cid
        self.active_sl_id = sl_cid
        self.active_tp_id = tp_cid

    def clear_active_brackets(self) -> None:
        for cid in (self.active_sl_id, self.active_tp_id):
            if cid and cid in self.orders and self.orders[cid].status in (OrderStatus.CREATED, OrderStatus.SUBMITTED, OrderStatus.OPEN):
                self.transition(cid, OrderStatus.CANCELLED)
        self.active_entry_id = None
        self.active_sl_id = None
        self.active_tp_id = None

    def _persist(self, order: ManagedOrder) -> None:
        if self.db is not None:
            self.db.upsert_order(
                client_order_id=order.client_order_id,
                exchange_order_id=order.exchange_order_id,
                symbol=order.symbol,
                side=order.side,
                order_type=order.order_type,
                quantity=order.quantity,
                price=order.price,
                trigger_price=order.trigger_price,
                status=order.status.value,
                parent_order_id=order.parent_order_id,
            )
