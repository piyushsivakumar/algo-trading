# algo-trading

Algorithmic trading strategy experiments in Python. Each strategy lives in its own folder and is a backtest, optionally with a paper-trading bot. Nothing here is investment advice.

## Strategies

### `oil_trend_rotation/`
Holds energy stocks (XLE) when oil is above its 200-day moving average, and the S&P 500 (SPY) otherwise.
- `oil_trend_rotation.py`: backtest. Oil prices come from FRED, ETF prices from Yahoo Finance. It compares the rule against buy-and-hold SPY and XLE and saves a `results.png` chart. 2026 is held out as an out-of-sample test period.
- `trading_bot.py`: applies the same rule today and places trades on an Alpaca **paper** account, logging each run to `trade_log.csv`.

### `sector_mean_reversion/`
Short-term "buy the dip" on the 11 sector ETFs: buy when an ETF is above its 200-day average but RSI(2) is below 10. Exit when it closes above its 5-day average, after 7 trading days, or on a 3x ATR(14) stop. Up to 3 positions at 33% each, 0.05% cost per side.
- `sector_mean_reversion.py`: backtest from 2005.
- `trades.csv`: trade-by-trade output of that backtest.

## Setup

```bash
python3 -m venv venv && source venv/bin/activate
pip install pandas numpy matplotlib yfinance alpaca-py
```

Run a backtest from inside its folder, for example `python oil_trend_rotation.py`.

## Paper-trading keys

The bot reads Alpaca **paper** keys from environment variables. Copy `.env.example` for the variable names and export your own values in your shell:

```bash
export ALPACA_API_KEY="..."
export ALPACA_SECRET_KEY="..."
```

`.env`, `trade_log.csv` and other credential or account files are git-ignored. Never commit keys.
