"""
In-memory mock order data. Swap this for a real orders service / DB in
production — the MCP tool surface in server.py stays identical either way,
since agents only ever see the tool interface, not this implementation.
"""
from typing import Optional, TypedDict


class Order(TypedDict):
    order_id: str
    customer: str
    item: str
    status: str
    eta_days: int


_ORDERS: dict[str, Order] = {
    "ORD-1001": {
        "order_id": "ORD-1001",
        "customer": "Aditi Rao",
        "item": "AgentDesk Smart Hub v2",
        "status": "shipped",
        "eta_days": 2,
    },
    "ORD-1002": {
        "order_id": "ORD-1002",
        "customer": "Rahul Verma",
        "item": "AgentDesk Motion Sensor (2-pack)",
        "status": "processing",
        "eta_days": 5,
    },
    "ORD-1003": {
        "order_id": "ORD-1003",
        "customer": "Sara Khan",
        "item": "AgentDesk Smart Plug",
        "status": "delivered",
        "eta_days": 0,
    },
}


def lookup_order(order_id: str) -> Optional[Order]:
    return _ORDERS.get(order_id.strip().upper())
