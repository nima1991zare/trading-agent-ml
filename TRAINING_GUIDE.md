# Trading Agent ML - Setup & Training Guide

## Quick Start

### 1. Fetch Training Data

Fetch data from multiple sources (Nobitex, Binance, alternative sources):

```bash
# Fetch from all available sources (recommended)
python fetch_training_data.py --symbol btcusdt --limit 5000 --combine-all --output training_data.csv

# Fetch only from Nobitex
python fetch_training_data.py --symbol btcusdt --limit 5000 --nobitex --output nobitex_data.csv

# Fetch from Binance
python fetch_training_data.py --limit 5000 --binance --output binance_data.csv

# Include your own CSV file
python fetch_training_data.py --csv my_data.csv --symbol btcusdt --output combined_data.csv
```

This will create `training_data.csv` with:
- Deduplicated OHLCV data
- Data from multiple sources combined
- Cleaned and validated
- Ready for model training

### 2. Backtest Your Strategy

```bash
# Run full backtest with default parameters
python backtest.py --data training_data.csv

# Custom risk parameters
python backtest.py --data training_data.csv --stop-loss 0.025 --take-profit 0.06

# Different train/test split
python backtest.py --data training_data.csv --train-ratio 0.85 --test-ratio 0.15
```

Backtest produces:
- Win rate
- Total P&L
- Sharpe ratio
- Max drawdown
- Profit factor
- Per-trade analysis

### 3. Run in Paper Mode

```bash
# Load CSV data and run in paper mode
python main.py --mode paper --market BTC/USDT --use-csv --csv training_data.csv

# Or let it use default data
python main.py --mode paper --market BTC/USDT --timeframe 1h
```

### 4. View Trade Results

```bash
# See all trades with P&L
python view_trades.py

# Or with custom database path
python view_trades.py my_trades.db
```

## Data Sources Supported

### 1. Nobitex (Primary for Iran traders)
- **API**: https://api.nobitex.ir
- **Public endpoint**: No auth needed
- **Symbols**: btcusdt, ethusdt, etc.
- **Timeframes**: 1m, 5m, 15m, 30m, 1h, 4h, 1d
- **Limit**: Up to 1000 candles per request

### 2. Binance (Global reference)
- **API**: https://api.binance.com/api/v3
- **Public endpoint**: No auth needed
- **Symbols**: BTCUSDT, ETHUSDT, etc.
- **Timeframes**: 1m, 5m, 15m, 30m, 1h, 4h, 1d
- **Limit**: Up to 1000 candles per request
- **Note**: Use for BTC/USD pairs

### 3. CoinGecko (Alternative historical)
- **API**: https://api.coingecko.com
- **Public endpoint**: No auth needed
- **Coins**: Bitcoin, Ethereum, etc.
- **Historical**: Limited to ~90 days
- **Frequency**: Daily candles

### 4. CSV Files (Your own data)
- Supports TradingView format
- Supports Binance export format
- Supports generic OHLCV format
- See `csv_loader.py` for format details

## Model Training

### Features Used

The model trains on 40+ technical indicators:

**Momentum**:
- RSI (14-period)
- MACD
- Stochastic oscillator
- Rate of change

**Trend**:
- SMA (10, 20, 50)
- EMA (12, 26)
- Trend alignment
- Price vs SMA position

**Volatility**:
- Bollinger Bands
- ATR
- Volatility ratio
- BB squeeze signal

**Volume**:
- Volume ratio
- Volume spike
- Volume increased signal

**Support/Resistance**:
- Recent highs/lows
- Near resistance/support

**Multi-timeframe**:
- 1h, 3h, 4h, 24h trend
- Trend confluence

### Ensemble Model

Combines 3 algorithms:
1. **XGBoost**: Gradient boosting (non-linear patterns)
2. **Random Forest**: Bagging (robust to outliers)
3. **Logistic Regression**: Linear baseline (interpretability)

Each model votes on direction. Final signal is average probability.

### Training Process

1. Load 20,000+ candles of historical data
2. Engineer 40+ features
3. Create targets: next hour direction (UP/DOWN)
4. Train ensemble on 80% of data
5. Test on remaining 20% (out-of-sample)
6. Evaluate metrics: Sharpe, win rate, drawdown
7. Use trained model for live trading

## Configuration

Edit `config/config.yaml`:

```yaml
trading:
  mode: paper              # paper or live
  max_position_hours: 8    # Max hold time
  stop_loss_pct: 0.02      # -2% stop
  take_profit_pct: 0.05    # +5% target
  max_position_pct_of_capital: 0.10  # Risk 10% per trade

reasoning:
  confidence_threshold: 0.60  # Require 60% confidence

models:
  use_xgboost: true       # Use XGBoost
  retrain_every_trades: 50  # Retrain after 50 trades
```

## Workflow

### Development
```
1. Fetch data: fetch_training_data.py
   ↓
2. Backtest: backtest.py
   ↓
3. Tune params (if needed)
   ↓
4. Paper trade: main.py --mode paper
   ↓
5. Monitor with: view_trades.py
```

### Before Live Trading
```
1. ✓ Backtest shows positive Sharpe (> 0.5)
2. ✓ Win rate > 45%
3. ✓ Max drawdown < 15%
4. ✓ Paper mode shows consistent P&L for 100+ trades
5. ✓ Confidence: Model is stable
```

### Live Trading
```
1. Set environment variables:
   export NOBITEX_API_KEY=your_key
   export NOBITEX_API_SECRET=your_secret

2. Edit config.yaml:
   mode: live
   test_mode: false  # ONLY when ready

3. Start agent:
   python main.py --mode live --market BTC/USDT

4. Monitor:
   - View trades in real-time
   - Check Nobitex orders
   - Set daily loss limit
```

## Common Issues

### "No data from API"
- Check internet connection
- Try different data source
- Use CSV file instead

### "Model not trained"
- Need at least 50 candles
- Check that data loaded successfully
- Run: `python fetch_training_data.py` first

### "Trades too frequent"
- Increase confidence_threshold in config
- Use fewer, higher-conviction signals

### "Win rate too low"
- Backtest on more data
- Tune stop-loss and take-profit %
- Check feature importance
- Consider different market/timeframe

## Next Steps

1. **Get real data**: Run `fetch_training_data.py` with your own CSV
2. **Backtest**: Run `backtest.py` to validate strategy
3. **Paper trade**: Run `main.py --mode paper` for at least 100 trades
4. **Monitor**: Use `view_trades.py` to track performance
5. **Go live**: When confident and backtests are positive

## Resources

- **Nobitex API**: https://apidocs.nobitex.ir/
- **Feature engineering**: See `advanced_features.py`
- **Model code**: See `ensemble_model.py`
- **Trade examples**: Run `backtest.py` to see simulated trades

## Support

For issues:
1. Check backtest results first
2. Run with verbose output
3. Inspect CSV data quality
4. Review model feature importance
5. Check Nobitex API status
