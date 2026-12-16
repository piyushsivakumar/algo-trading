"""
Oil Trend Rotation - paper trading bot
======================================

This is the "live" version of oil_trend_rotation.py.
The backtest asks: "would this rule have worked in the past?"
This bot asks:     "what does the rule say TODAY?" and places the trade.

Each time it runs, it:
    1. Checks the market is open
    2. Downloads the latest oil prices and calculates the signal
       (same rule as the backtest: oil above its 200-day average -> XLE, else SPY)
    3. Looks at what the paper account currently holds
    4. Switches holdings if needed (sell the old ETF, buy the new one)
    5. Writes a line to trade_log.csv so you have a record of every run

Setup (one time):
    pip install alpaca-py
    Then set your Alpaca PAPER keys in the terminal before running:
        export ALPACA_API_KEY="your key"
        export ALPACA_SECRET_KEY="your secret"

Run it with:  python trading_bot.py
"""

import os
import time
import csv
from datetime import datetime

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce

# Reuse the exact same data loader and settings as the backtest,
# so the bot trades the same rule we tested.
from oil_trend_rotation import load_oil_prices, MA_DAYS

RISK_ON = "XLE"    # held when oil is in an uptrend
DEFAULT = "SPY"    # held otherwise
CASH_BUFFER = 0.98 # only invest 98% of cash, leaving room for price moves
LOG_FILE = "trade_log.csv"


# ---------------------------------------------------------------------------
# STEP 1: CONNECT TO ALPACA
# ---------------------------------------------------------------------------
def connect():
    """Connect to the Alpaca PAPER account using keys stored in environment variables.

    Keys live in environment variables (not in the code) so you never
    accidentally publish them on GitHub.
    """
    key = os.environ.get("ALPACA_API_KEY")
    secret = os.environ.get("ALPACA_SECRET_KEY")
    if not key or not secret:
        raise SystemExit("Missing ALPACA_API_KEY / ALPACA_SECRET_KEY - see setup notes at the top.")
    # paper=True is the safety switch: orders go to the fake-money account only
    return TradingClient(key, secret, paper=True)


# ---------------------------------------------------------------------------
# STEP 2: WHAT DOES THE RULE SAY TODAY?
# ---------------------------------------------------------------------------
def todays_signal():
    """Return the ETF to hold today, plus the numbers behind the decision."""
    oil = load_oil_prices().dropna()
    oil_ma = oil.rolling(MA_DAYS).mean()

    latest_date = oil.index[-1].date()
    latest_oil = oil.iloc[-1]
    latest_ma = oil_ma.iloc[-1]

    target = RISK_ON if latest_oil > latest_ma else DEFAULT
    return target, latest_date, latest_oil, latest_ma


# ---------------------------------------------------------------------------
# STEP 3 + 4: COMPARE TO CURRENT HOLDINGS AND TRADE
# ---------------------------------------------------------------------------
def current_holdings(client):
    """Return a list of the symbols the paper account currently holds."""
    return [p.symbol for p in client.get_all_positions()]


def sell_everything_except(client, keep):
    """Sell any position that isn't the one we want, and wait until it's gone."""
    to_sell = [s for s in current_holdings(client) if s != keep]
    for symbol in to_sell:
        print(f"Selling all {symbol}")
        client.close_position(symbol)

    # Market orders fill quickly in paper trading, but we wait to be sure
    # the cash is back before buying.
    for _ in range(30):
        if not [s for s in current_holdings(client) if s != keep]:
            return to_sell
        time.sleep(2)
    raise RuntimeError("Sell orders didn't fill within 60 seconds - check the Alpaca dashboard.")


def buy(client, symbol):
    """Spend available cash on the target ETF (fractional shares allowed)."""
    cash = float(client.get_account().cash)
    amount = round(cash * CASH_BUFFER, 2)
    if amount < 1:
        print("No meaningful cash to invest.")
        return None
    print(f"Buying ${amount:,.2f} of {symbol}")
    order = MarketOrderRequest(
        symbol=symbol,
        notional=amount,                 # dollar amount, not number of shares
        side=OrderSide.BUY,
        time_in_force=TimeInForce.DAY,   # required for dollar-amount orders
    )
    client.submit_order(order)
    return amount


# ---------------------------------------------------------------------------
# STEP 5: KEEP A RECORD
# ---------------------------------------------------------------------------
def log_run(row):
    """Append one line per run to trade_log.csv (creates the file the first time)."""
    new_file = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if new_file:
            writer.writeheader()
        writer.writerow(row)


# ---------------------------------------------------------------------------
# RUN
# ---------------------------------------------------------------------------
def main():
    client = connect()

    if not client.get_clock().is_open:
        print("Market is closed - nothing to do. Run this during market hours.")
        return

    target, oil_date, oil_price, oil_ma = todays_signal()
    print(f"Oil on {oil_date}: ${oil_price:.2f} vs {MA_DAYS}-day average ${oil_ma:.2f} -> hold {target}")

    held = current_holdings(client)
    if held == [target]:
        action = f"No change - already holding {target}"
        print(action)
    else:
        sold = sell_everything_except(client, keep=target)
        bought = buy(client, target) if target not in current_holdings(client) else None
        action = f"Sold {sold or 'nothing'}; bought {target if bought else 'nothing'}"

    log_run({
        "run_time": datetime.now().isoformat(timespec="seconds"),
        "oil_date": oil_date,
        "oil_price": round(oil_price, 2),
        "oil_ma": round(oil_ma, 2),
        "target": target,
        "action": action,
        "account_equity": client.get_account().equity,
    })
    print(f"Logged to {LOG_FILE}")


if __name__ == "__main__":
    main()
