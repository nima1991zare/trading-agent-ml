import hashlib
import hmac
import json
import time
from typing import Optional, Dict, Any
from datetime import datetime

import requests


class NobitexAPI:
    """Authenticated Nobitex API client for live trading.
    
    Features:
    - Place market and limit orders
    - Create stop-loss and take-profit orders simultaneously
    - Cancel orders
    - Get account balance
    - View open orders and trades
    """

    BASE_URL = "https://api.nobitex.ir"

    def __init__(self, api_key: str, api_secret: str):
        self.api_key = api_key
        self.api_secret = api_secret
        self.session = requests.Session()

    def _get_nonce(self) -> int:
        """Generate nonce for API requests."""
        return int(time.time() * 1000)

    def _sign_request(self, path: str, nonce: int) -> str:
        """Create HMAC signature for API request."""
        message = f"{path}{self.api_key}{nonce}"
        signature = hmac.new(
            self.api_secret.encode(),
            message.encode(),
            hashlib.sha256
        ).hexdigest()
        return signature

    def _make_request(
        self,
        method: str,
        path: str,
        data: Optional[Dict[str, Any]] = None,
        authenticated: bool = True,
    ) -> Dict[str, Any]:
        """Make HTTP request to Nobitex API."""
        url = f"{self.BASE_URL}{path}"
        nonce = self._get_nonce()

        headers = {
            "X-API-KEY": self.api_key,
            "X-NONCE": str(nonce),
        }

        if authenticated:
            headers["X-SIGNATURE"] = self._sign_request(path, nonce)

        try:
            if method == "GET":
                response = self.session.get(url, headers=headers, timeout=30)
            elif method == "POST":
                headers["Content-Type"] = "application/json"
                response = self.session.post(url, headers=headers, json=data, timeout=30)
            else:
                raise ValueError(f"Unsupported method: {method}")

            response.raise_for_status()
            return response.json()
        except requests.RequestException as e:
            return {"error": str(e)}

    def get_account_balance(self) -> Dict[str, Any]:
        """Get account balance and available funds."""
        return self._make_request("GET", "/v2/auth/account/balance")

    def get_open_orders(self, symbol: str) -> Dict[str, Any]:
        """Get all open orders for a symbol."""
        return self._make_request(
            "GET",
            f"/v2/auth/orders/list?symbol={symbol}",
        )

    def place_order(
        self,
        symbol: str,
        side: str,
        order_type: str,
        quantity: float,
        price: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Place a single order.
        
        Args:
            symbol: Trading pair (e.g., "btcusdt")
            side: "buy" or "sell"
            order_type: "market" or "limit"
            quantity: Order quantity
            price: Required for limit orders
        
        Returns:
            Order response with order ID
        """
        data = {
            "symbol": symbol,
            "side": side,
            "type": order_type,
            "quantity": quantity,
        }

        if order_type == "limit" and price:
            data["price"] = price

        return self._make_request("POST", "/v2/auth/orders/add", data=data)

    def place_order_with_stops(
        self,
        symbol: str,
        side: str,
        quantity: float,
        entry_price: float,
        stop_loss_price: float,
        take_profit_price: float,
    ) -> Dict[str, Any]:
        """Place entry order with stop-loss and take-profit orders.
        
        This creates 3 orders:
        1. Entry order at market or limit
        2. Stop-loss order (closes at loss limit)
        3. Take-profit order (closes at profit target)
        
        Args:
            symbol: Trading pair (e.g., "btcusdt")
            side: "buy" or "sell"
            quantity: Position size
            entry_price: Entry price (use current market price for market order)
            stop_loss_price: Stop-loss price level
            take_profit_price: Take-profit price level
        
        Returns:
            Dictionary with entry order ID, SL order ID, TP order ID
        """
        result = {
            "entry": None,
            "stop_loss": None,
            "take_profit": None,
            "errors": [],
        }

        # Place entry order (market order)
        entry = self.place_order(
            symbol=symbol,
            side=side,
            order_type="market",
            quantity=quantity,
            price=entry_price,
        )
        
        if "error" in entry:
            result["errors"].append(f"Entry order failed: {entry['error']}")
            return result

        result["entry"] = entry.get("order")
        print(f"✓ Entry order placed: {entry.get('order')}")

        # Place stop-loss order (limit order at SL level)
        sl_side = "sell" if side == "buy" else "buy"
        sl = self.place_order(
            symbol=symbol,
            side=sl_side,
            order_type="limit",
            quantity=quantity,
            price=stop_loss_price,
        )

        if "error" not in sl:
            result["stop_loss"] = sl.get("order")
            print(f"✓ Stop-loss order placed: {sl.get('order')} at {stop_loss_price}")
        else:
            result["errors"].append(f"Stop-loss failed: {sl['error']}")

        # Place take-profit order (limit order at TP level)
        tp_side = "sell" if side == "buy" else "buy"
        tp = self.place_order(
            symbol=symbol,
            side=tp_side,
            order_type="limit",
            quantity=quantity,
            price=take_profit_price,
        )

        if "error" not in tp:
            result["take_profit"] = tp.get("order")
            print(f"✓ Take-profit order placed: {tp.get('order')} at {take_profit_price}")
        else:
            result["errors"].append(f"Take-profit failed: {tp['error']}")

        return result

    def cancel_order(self, order_id: str) -> Dict[str, Any]:
        """Cancel an open order."""
        data = {"order": order_id}
        return self._make_request("POST", "/v2/auth/orders/cancel", data=data)

    def get_ticker(self, symbol: str) -> Dict[str, Any]:
        """Get current market ticker (public endpoint)."""
        return self.session.get(
            f"{self.BASE_URL}/v2/orderbook/{symbol}",
            timeout=30
        ).json()

    def get_trades_history(self, symbol: str, limit: int = 100) -> Dict[str, Any]:
        """Get account trading history."""
        return self._make_request(
            "GET",
            f"/v2/auth/trades/list?symbol={symbol}&limit={limit}",
        )


if __name__ == "__main__":
    # Example usage (requires API credentials)
    import os
    from dotenv import load_dotenv

    load_dotenv()
    api_key = os.getenv("NOBITEX_API_KEY")
    api_secret = os.getenv("NOBITEX_API_SECRET")

    if not api_key or not api_secret:
        print("Set NOBITEX_API_KEY and NOBITEX_API_SECRET environment variables.")
        exit(1)

    client = NobitexAPI(api_key, api_secret)

    # Get account balance
    print("\n=== Account Balance ===")
    balance = client.get_account_balance()
    print(json.dumps(balance, indent=2))

    # Get ticker
    print("\n=== BTC/USDT Ticker ===")
    ticker = client.get_ticker("btcusdt")
    print(json.dumps(ticker, indent=2))

    # Get open orders
    print("\n=== Open Orders ===")
    orders = client.get_orders("btcusdt")
    print(json.dumps(orders, indent=2))
