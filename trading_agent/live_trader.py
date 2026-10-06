import os
from typing import Optional

import requests


class LiveTrader:
    def __init__(self, base_url: str, api_key: Optional[str] = None, api_secret: Optional[str] = None, test_mode: bool = True):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.getenv("NOBITEX_API_KEY")
        self.api_secret = api_secret or os.getenv("NOBITEX_API_SECRET")
        self.test_mode = test_mode

    def get_market_ticker(self, symbol: str):
        url = f"{self.base_url}/v2/orderbook/{symbol}"
        try:
            resp = requests.get(url, timeout=10)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:  # pragma: no cover
            return {"error": str(exc)}

    def place_order(self, symbol: str, side: str, amount: float, price: Optional[float] = None):
        if self.test_mode:
            return {"status": "test_mode", "side": side, "symbol": symbol, "amount": amount, "price": price}

        if not self.api_key or not self.api_secret:
            raise ValueError("NOBITEX API credentials are missing.")

        payload = {
            "symbol": symbol,
            "side": side,
            "type": "market",
            "amount": amount,
        }

        if price is not None:
            payload["price"] = price

        return {"status": "not_implemented", "payload": payload}
