from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional


@dataclass
class Position:
    side: str  # buy or sell
    entry_price: float
    size: float
    opened_at: datetime
    stop_loss: float
    take_profit: float
    max_hold_until: datetime


class RiskManager:
    def __init__(
        self,
        max_position_hours: int = 8,
        max_position_pct_of_capital: float = 0.10,
        stop_loss_pct: float = 0.02,
        take_profit_pct: float = 0.05,
        max_daily_loss_pct: float = 0.05,
    ):
        self.max_position_hours = max_position_hours
        self.max_position_pct_of_capital = max_position_pct_of_capital
        self.stop_loss_pct = stop_loss_pct
        self.take_profit_pct = take_profit_pct
        self.max_daily_loss_pct = max_daily_loss_pct

    def position_size(self, capital: float, price: float) -> float:
        max_value = capital * self.max_position_pct_of_capital
        return max_value / price

    def compute_stop_loss(self, entry_price: float, side: str) -> float:
        if side == "buy":
            return entry_price * (1 - self.stop_loss_pct)
        return entry_price * (1 + self.stop_loss_pct)

    def compute_take_profit(self, entry_price: float, side: str) -> float:
        if side == "buy":
            return entry_price * (1 + self.take_profit_pct)
        return entry_price * (1 - self.take_profit_pct)

    def should_close(self, position: Position, current_price: float, now: datetime) -> bool:
        if now >= position.max_hold_until:
            return True

        if position.side == "buy":
            if current_price <= position.stop_loss:
                return True
            if current_price >= position.take_profit:
                return True
        else:
            if current_price >= position.stop_loss:
                return True
            if current_price <= position.take_profit:
                return True

        return False

    def max_hold_deadline(self, opened_at: datetime) -> datetime:
        return opened_at + timedelta(hours=self.max_position_hours)
