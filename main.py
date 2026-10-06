import argparse
import os
import sys
from pathlib import Path

from trading_agent.agent import TradingAgent


def parse_args():
    parser = argparse.ArgumentParser(description="Local trading agent for crypto")
    parser.add_argument("--mode", choices=["paper", "live"], default="paper")
    parser.add_argument("--market", default="BTC/USDT")
    parser.add_argument("--timeframe", default="1h")
    parser.add_argument("--config", default="config/config.yaml")
    return parser.parse_args()


def main():
    args = parse_args()

    project_root = Path(__file__).resolve().parent
    config_path = project_root / args.config

    agent = TradingAgent(
        config_path=str(config_path),
        mode=args.mode,
        market=args.market,
        timeframe=args.timeframe,
    )

    print(f"Trading agent started in {args.mode} mode for {args.market} ({args.timeframe})")
    agent.run_loop()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nTrading loop stopped by user.")
        sys.exit(0)
