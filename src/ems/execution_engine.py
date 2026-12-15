"""
Execution Management System (EMS) — Binance USDT-M Futures Hybrid Adapter.
Supports Hybrid Edge-Gated Execution:
  1. MAKER_GTX: Post-Only LIMIT (timeInForce="GTX") pegged at passive best bid/ask,
     cancelling unfilled remainder after `gtx_timeout_ms`.
  2. TAKER_MARKET: Aggressive MARKET execution when arbitrated net edge clears spread+taker fees.
  3. Reduce-Only exits and conditional SL/TP algo brackets.
"""

import time
import logging
from typing import Dict, Any, Optional, List
from src.exchange import BinanceExchange
from src.oms.order_manager import OrderManager, OrderStatus, ManagedOrder

log = logging.getLogger("Sikander.EMS")


class BinanceExecutionEngine:
    """
    Institutional Execution Engine (EMS) handling Hybrid GTX/Market routing to Binance Futures.
    """

    def __init__(self, exchange: BinanceExchange, oms: OrderManager):
        self.exchange = exchange
        self.oms = oms

    def get_filters(self, symbol: str) -> Dict[str, float]:
        return self.exchange.get_symbol_filters(symbol)

    @staticmethod
    def _extract_fill_ts_ms(payload: Any) -> Optional[int]:
        if not isinstance(payload, dict):
            return None
        for key in ("updateTime", "transactTime"):
            val = payload.get(key)
            if val is not None:
                try:
                    ts = int(val)
                    if ts > 0:
                        return ts
                except (TypeError, ValueError):
                    pass
        return None

    def submit_market_entry(self, symbol: str, side: str, qty: float, ref_price: float) -> ManagedOrder:
        """Creates OMS order, dispatches MARKET order to Binance, and updates state."""
        order = self.oms.create_order(
            symbol=symbol, side=side, order_type="MARKET", quantity=qty, price=ref_price, time_in_force="IOC"
        )
        self.oms.transition(order.client_order_id, OrderStatus.SUBMITTED)
        try:
            order.send_ts_ms = int(time.time() * 1000)
            resp = self.exchange.create_market_order(symbol=symbol, side=side, qty=qty)
            order.ack_ts_ms = int(time.time() * 1000)
            ex_id = str(resp.get("orderId", "")) if isinstance(resp, dict) else ""
            avg_p = float(resp.get("avgPrice", ref_price) or ref_price) if isinstance(resp, dict) else ref_price
            exec_q = float(resp.get("executedQty", 0.0) or 0.0) if isinstance(resp, dict) else 0.0
            fill_ts = self._extract_fill_ts_ms(resp)
            if exec_q <= 0.0 and ex_id:
                try:
                    st = self.exchange.get_order_status(symbol, ex_id)
                    if isinstance(st, dict):
                        exec_q = float(st.get("executedQty", 0.0) or 0.0)
                        avg_p = float(st.get("avgPrice", avg_p) or avg_p)
                        fill_ts = self._extract_fill_ts_ms(st) or fill_ts
                except Exception:
                    pass
            if exec_q <= 0.0:
                self.oms.transition(order.client_order_id, OrderStatus.UNKNOWN, exchange_order_id=ex_id or None)
                log.warning(f"[EMS] Market entry for {symbol} reported executedQty=0 — marked UNKNOWN for position sync")
                return order
            self.oms.transition(
                order.client_order_id,
                OrderStatus.FILLED,
                exchange_order_id=ex_id,
                fill_price=avg_p,
                filled_qty=exec_q,
                fill_ts_ms=fill_ts,
            )
            return order
        except Exception as e:
            self.oms.transition(order.client_order_id, OrderStatus.REJECTED)
            log.error(f"[EMS] Market entry rejected for {symbol} ({side} {qty}): {e}")
            raise

    def submit_hybrid_entry(
        self,
        symbol: str,
        side: str,
        qty: float,
        limit_price: float,
        execution_mode: str = "MAKER_GTX",
        timeout_ms: int = 1500,
    ) -> ManagedOrder:
        """
        Routes either Post-Only GTX limit order (default maker) or MARKET taker order.
        For GTX, polls exchange status briefly up to `timeout_ms` and cancels unfilled remainders.
        """
        if execution_mode == "TAKER_MARKET":
            return self.submit_market_entry(symbol=symbol, side=side, qty=qty, ref_price=limit_price)

        order = self.oms.create_order(
            symbol=symbol,
            side=side,
            order_type="LIMIT_GTX",
            quantity=qty,
            price=limit_price,
            time_in_force="GTX",
        )
        self.oms.transition(order.client_order_id, OrderStatus.SUBMITTED)

        try:
            order.send_ts_ms = int(time.time() * 1000)
            resp = self.exchange.create_limit_order(
                symbol=symbol, side=side, qty=qty, price=limit_price, time_in_force="GTX"
            )
            order.ack_ts_ms = int(time.time() * 1000)
            ex_id = str(resp.get("orderId", "")) if isinstance(resp, dict) else ""
            status_str = str(resp.get("status", "NEW")).upper() if isinstance(resp, dict) else "NEW"
            exec_q = float(resp.get("executedQty", 0.0) or 0.0) if isinstance(resp, dict) else 0.0
            avg_p = float(resp.get("avgPrice", limit_price) or limit_price) if isinstance(resp, dict) else limit_price

            if status_str == "FILLED":
                self.oms.transition(
                    order.client_order_id,
                    OrderStatus.FILLED,
                    exchange_order_id=ex_id,
                    fill_price=avg_p,
                    filled_qty=exec_q or qty,
                    fill_ts_ms=self._extract_fill_ts_ms(resp),
                )
                return order

            if status_str == "EXPIRED":
                # Post-Only GTX crossed book and exchange rejected maker placement
                self.oms.transition(order.client_order_id, OrderStatus.EXPIRED, exchange_order_id=ex_id)
                return order

            self.oms.transition(order.client_order_id, OrderStatus.OPEN, exchange_order_id=ex_id, filled_qty=exec_q)

            # Poll briefly up to timeout_ms for maker fill
            deadline = time.time() + (timeout_ms / 1000.0)
            while ex_id and time.time() < deadline:
                time.sleep(min(0.15, max(0.02, deadline - time.time())))
                try:
                    st = self.exchange.get_order_status(symbol, ex_id)
                    if isinstance(st, dict):
                        cur_s = str(st.get("status", "NEW")).upper()
                        cur_q = float(st.get("executedQty", exec_q) or exec_q)
                        cur_p = float(st.get("avgPrice", avg_p) or avg_p)
                        cur_ts = self._extract_fill_ts_ms(st)
                        if cur_s == "FILLED":
                            self.oms.transition(
                                order.client_order_id,
                                OrderStatus.FILLED,
                                exchange_order_id=ex_id,
                                fill_price=cur_p,
                                filled_qty=cur_q or qty,
                                fill_ts_ms=cur_ts,
                            )
                            return order
                        if cur_s == "PARTIALLY_FILLED":
                            self.oms.transition(
                                order.client_order_id,
                                OrderStatus.PARTIALLY_FILLED,
                                exchange_order_id=ex_id,
                                fill_price=cur_p,
                                filled_qty=cur_q,
                                fill_ts_ms=cur_ts,
                            )
                        if cur_s in ("CANCELED", "CANCELLED", "EXPIRED", "REJECTED"):
                            if cur_q > 0:
                                self.oms.transition(
                                    order.client_order_id,
                                    OrderStatus.PARTIALLY_FILLED,
                                    exchange_order_id=ex_id,
                                    fill_price=cur_p,
                                    filled_qty=cur_q,
                                    fill_ts_ms=cur_ts,
                                )
                            else:
                                self.oms.transition(
                                    order.client_order_id,
                                    OrderStatus.CANCELLED if "CANCEL" in cur_s else OrderStatus.EXPIRED,
                                    exchange_order_id=ex_id,
                                    fill_price=None,
                                    filled_qty=0.0,
                                )
                            return order
                except Exception:
                    break

            # Timeout or polling error: attempt cancel, then ALWAYS re-query authoritative order status
            if ex_id:
                try:
                    self.exchange.cancel_order(symbol, ex_id)
                except Exception:
                    pass
                try:
                    st = self.exchange.get_order_status(symbol, ex_id)
                except Exception as st_err:
                    log.warning(f"[EMS] Post-cancel status read failed for {symbol} ({ex_id}): {st_err}")
                    st = None

                if isinstance(st, dict):
                    cur_s = str(st.get("status", "NEW")).upper()
                    cur_q = float(st.get("executedQty", order.filled_qty) or order.filled_qty)
                    cur_p = float(st.get("avgPrice", order.avg_fill_price or avg_p) or avg_p)
                    cur_ts = self._extract_fill_ts_ms(st)
                    if cur_q > 0.0:
                        final_status = OrderStatus.FILLED if (cur_s == "FILLED" or cur_q >= qty) else OrderStatus.PARTIALLY_FILLED
                        self.oms.transition(
                            order.client_order_id,
                            final_status,
                            exchange_order_id=ex_id,
                            fill_price=cur_p,
                            filled_qty=cur_q,
                            fill_ts_ms=cur_ts,
                        )
                        return order
                    if cur_s in ("CANCELED", "CANCELLED", "EXPIRED", "REJECTED"):
                        self.oms.transition(
                            order.client_order_id,
                            OrderStatus.CANCELLED if "CANCEL" in cur_s else OrderStatus.EXPIRED,
                            exchange_order_id=ex_id,
                        )
                        return order
                    # Authoritative status readable with 0 executedQty after cancel
                    self.oms.transition(order.client_order_id, OrderStatus.CANCELLED, exchange_order_id=ex_id)
                    return order

                # Status could not be read: never assume unfilled unless poll already recorded fill qty
                if order.filled_qty > 0.0:
                    self.oms.transition(order.client_order_id, OrderStatus.PARTIALLY_FILLED, exchange_order_id=ex_id)
                else:
                    self.oms.transition(order.client_order_id, OrderStatus.UNKNOWN, exchange_order_id=ex_id)
                return order

            if order.filled_qty > 0:
                self.oms.transition(order.client_order_id, OrderStatus.PARTIALLY_FILLED)
            else:
                self.oms.transition(order.client_order_id, OrderStatus.CANCELLED)
            return order

        except Exception as e:
            err_msg = str(e)
            if "-5022" in err_msg or "could not be executed as maker" in err_msg.lower():
                self.oms.transition(order.client_order_id, OrderStatus.EXPIRED)
                log.info(f"[EMS] Post-Only GTX (-5022) crossed touch for {symbol} ({side} {qty} @ {limit_price}) — skipped")
                return order
            self.oms.transition(order.client_order_id, OrderStatus.REJECTED)
            log.error(f"[EMS] GTX entry failed for {symbol} ({side} {qty} @ {limit_price}): {e}")
            raise

    def submit_reduce_only_exit(self, symbol: str, side: str, qty: float, ref_price: float) -> ManagedOrder:
        """Closes open position quickly with a reduce-only MARKET exit order."""
        order = self.oms.create_order(
            symbol=symbol, side=side, order_type="MARKET_EXIT", quantity=qty, price=ref_price, time_in_force="IOC"
        )
        self.oms.transition(order.client_order_id, OrderStatus.SUBMITTED)
        try:
            order.send_ts_ms = int(time.time() * 1000)
            resp = self.exchange.create_market_order(symbol=symbol, side=side, qty=qty, reduce_only=True)
            order.ack_ts_ms = int(time.time() * 1000)
            ex_id = str(resp.get("orderId", "")) if isinstance(resp, dict) else ""
            avg_p = float(resp.get("avgPrice", ref_price) or ref_price) if isinstance(resp, dict) else ref_price
            exec_q = float(resp.get("executedQty", qty) or qty) if isinstance(resp, dict) else qty
            fill_ts = self._extract_fill_ts_ms(resp) or order.ack_ts_ms
            self.oms.transition(
                order.client_order_id,
                OrderStatus.FILLED,
                exchange_order_id=ex_id,
                fill_price=avg_p,
                filled_qty=exec_q or qty,
                fill_ts_ms=fill_ts,
            )
            return order
        except Exception as e:
            self.oms.transition(order.client_order_id, OrderStatus.REJECTED)
            log.error(f"[EMS] Reduce-only exit rejected for {symbol}: {e}")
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
