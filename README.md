# Trading Agent ML

A local-first crypto trading agent built for Nobitex with:
- ML signal generation
- local reasoning layer
- risk management with 8-hour max hold time
- paper mode and live mode
- trade journal and learning loop

## Quick start

1. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

2. Configure settings
   ```bash
   cp config/config.yaml.example config/config.yaml
   ```
   Or edit `config/config.yaml` directly.

3. Run paper mode
   ```bash
   python main.py --mode paper --market BTC/USDT --timeframe 1h
   ```

4. Run live mode (only when configured)
   ```bash
   python main.py --mode live --market BTC/USDT --timeframe 1h
   ```

## Trading rules included

- max position hold time: 8 hours
- stop-loss and take-profit
- max daily loss cap
- max position size by wallet %
- trade journaling
- model retraining loop

## Project structure

```text
.
├── config/
│   └── config.yaml
├── data/
│   └── .gitkeep
├── trading_agent/
│   ├── __init__.py
│   ├── agent.py
│   ├── config_loader.py
│   ├── data_manager.py
│   ├── feature_engineering.py
│   ├── models.py
│   ├── risk_manager.py
│   ├── paper_trader.py
│   ├── live_trader.py
│   └── trade_journal.py
├── .gitignore
├── main.py
├── README.md
├── requirements.txt
└── sample_market_data.csv
```

## Safety note

This project is a research and automation starter. It is not financial advice and should be tested in paper mode before live trading.

---

### Built by Nima Zare

**Nima Zare** — Full-Stack Developer & Product Builder · Shiraz, Iran · remote worldwide

- Portfolio: [nimabuild.podu.dev](https://nimabuild.podu.dev/)
- GitHub: [@nima1991zare](https://github.com/nima1991zare)
- LinkedIn: [nima-zare-dev](https://www.linkedin.com/in/nima-zare-dev/)
- Email: nima1991zare@gmail.com
