from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional


@dataclass
class PaperOrder:
    market: str
    side: str
    size: float
    price: float
    timestamp: datetime
    strategy: str = "ml_signal"


class PaperTrader:
    def __init__(self, initial_capital: float = 10000.0, slippage_pct: float = 0.0005):
        self.initial_capital = initial_capital
        self.cash = initial_capital
        self.position = None
        self.slippage_pct = slippage_pct

    def open_position(self, order: PaperOrder) -> dict:
        if self.position is not None:
            raise ValueError("Position already open. Close it first.")

        final_price = order.price * (1 + self.slippage_pct if order.side == "buy" else 1 - self.slippage_pct)
        cost = final_price * order.size

        if cost > self.cash:
            raise ValueError("Not enough cash for this trade.")

        self.cash -= cost
        self.position = {
            "market": order.market,
            "side": order.side,
            "size": order.size,
            "entry_price": final_price,
            "opened_at": order.timestamp,
        }

        return {"status": "opened", "entry_price": final_price, "size": order.size}

    def close_position(self, close_price: float, timestamp: datetime) -> dict:
        if self.position is None:
            raise ValueError("No open position to close.")

        side = self.position["side"]
        realized = close_price * self.position["size"]
        if side == "buy":
            pnl = realized - self.position["entry_price"] * self.position["size"]
        else:
            pnl = self.position["entry_price"] * self.position["size"] - realized

        self.cash += realized
        closed = self.position.copy()
        self.position = None
        return {
            "status": "closed",
            "side": side,
            "pnl": pnl,
            "close_price": close_price,
            "opened_at": closed["opened_at"],
            "closed_at": timestamp,
        }
