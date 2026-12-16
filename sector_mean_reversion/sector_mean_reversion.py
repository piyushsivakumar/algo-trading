"""
Sector Mean Reversion - short-term "buy the dip" on sector ETFs
================================================================

The idea (one sentence):
    When a sector ETF is in a long-term uptrend but has just dropped sharply for
    a couple of days, buy it and hold for a few days while it bounces back.

Why it might work:
    Short, sharp sell-offs are often overreactions (forced selling, scary
    headlines). If the bigger trend is still up, prices tend to "revert" back
    toward their recent average within days. The 200-day filter keeps us from
    catching falling knives in sectors that are in a real downtrend.

The rules:
    Entry (decided at the close, traded at the NEXT day's open):
        - ETF closes above its 200-day moving average  (long-term uptrend)
        - RSI(2) below 10                              (very oversold short-term)
        - we hold fewer than 3 positions and don't already own this ETF
        - if more ETFs qualify than free slots, take the lowest RSI(2) first
    Exit (whichever comes first, traded at the NEXT day's open):
        - close above the 5-day moving average         (the bounce happened)
        - held for 7 trading days                      (time stop)
        - close falls 3 x ATR(14) below our entry price (stop-loss)
    Sizing: up to 3 positions at 33% each, the rest in cash. Costs 0.05% per side.

What this script does (built in small pieces):
    1. Downloads data      - daily Open/High/Low/Close for the sector ETFs + SPY
    2. Builds indicators   - 200-day MA, 5-day MA, RSI(2), ATR(14)
    3. Backtest            - trades day by day, records every trade and the account value
    4. Measure results     - (coming next)

Run it with:  python sector_mean_reversion.py
"""

import warnings

import numpy as np
import pandas as pd
import yfinance as yf

# yfinance uses some pandas features that newer pandas warns about. The warnings
# are harmless and come from inside yfinance, so we hide them to keep output readable.
warnings.filterwarnings("ignore", category=pd.errors.Pandas4Warning)

# ---------------------------------------------------------------------------
# SETTINGS - change these to experiment
# ---------------------------------------------------------------------------
SECTORS = ["XLB", "XLC", "XLE", "XLF", "XLI", "XLK",
           "XLP", "XLRE", "XLU", "XLV", "XLY"]
BENCHMARK = "SPY"

# We download from 2004 so the 200-day average is already "warmed up" when the
# backtest starts in 2005 (it needs ~200 trading days of history first).
DOWNLOAD_START = "2004-01-01"
BACKTEST_START = "2005-01-01"

TREND_MA_DAYS = 200     # long-term trend filter
EXIT_MA_DAYS = 5        # exit when price closes back above this average
RSI_DAYS = 2            # very short RSI = very sensitive to the last 2 days
ATR_DAYS = 14           # average daily range, used for the stop-loss

# Trading rules
RSI_ENTRY = 10          # buy when RSI(2) is below this
MAX_HOLD_DAYS = 7       # time stop: sell after this many trading days
ATR_STOP_MULT = 3       # stop-loss = entry price - 3 x ATR(14)
MAX_POSITIONS = 3       # never hold more than this many ETFs at once
POSITION_SIZE = 0.33    # each position gets 33% of the account value
COST_PER_SIDE = 0.0005  # 0.05% cost on every buy and every sell
STARTING_CAPITAL = 100_000  # dollars (the _ is just to make big numbers readable)


# ---------------------------------------------------------------------------
# STEP 1: GET THE DATA
# ---------------------------------------------------------------------------
def load_prices():
    """Download daily Open/High/Low/Close for every ETF from Yahoo Finance.

    auto_adjust=True adjusts ALL four prices for dividends and splits, so returns
    are total returns and Open/High/Low/Close stay consistent with each other.

    Returns a dict of tables, e.g. prices["Close"] has one column per ticker
    and one row per trading day.
    """
    tickers = SECTORS + [BENCHMARK]
    # threads=False downloads one ticker at a time. Parallel downloads can clash
    # on yfinance's cache file ("database is locked") and silently lose tickers.
    data = yf.download(tickers, start=DOWNLOAD_START, auto_adjust=True,
                       progress=True, threads=False)

    # Drop days where NO ETF has a close (e.g. today, while the market is still
    # open). Otherwise the indicators would copy yesterday's values onto a fake row.
    data = data[data["Close"].notna().any(axis=1)]

    prices = {}
    for field in ["Open", "High", "Low", "Close"]:
        prices[field] = data[field][tickers]   # keep columns in our chosen order

    # Stop loudly if any ticker came back empty - a missing ETF would quietly
    # change the backtest results.
    empty = [t for t in tickers if prices["Close"][t].isna().all()]
    if empty:
        raise RuntimeError(f"Download failed for {empty} - try running again.")
    return prices


def check_data(prices):
    """Print when each ETF's history starts, so we can see the late starters.

    XLRE only exists from 2015 and XLC from 2018. Before that their columns are
    blank (NaN = "Not a Number", pandas' word for missing). That's fine: any
    rule that compares a blank value is simply False, so the strategy can't
    trade an ETF before it existed.
    """
    close = prices["Close"]
    print("\n=== Data check ===")
    print(f"Trading days downloaded: {len(close)}  "
          f"({close.index[0].date()} to {close.index[-1].date()})")
    print("\nFirst day with a price, per ETF:")
    for ticker in close.columns:
        first = close[ticker].first_valid_index()
        print(f"  {ticker:5s} {first.date()}")


# ---------------------------------------------------------------------------
# STEP 2: BUILD THE INDICATORS
# ---------------------------------------------------------------------------
def wilder_average(values, days):
    """Wilder's smoothing - the averaging method RSI and ATR were invented with.

    It's an exponential average where each new day gets weight 1/days. Compared
    with a simple average it reacts smoothly and never "drops off a cliff" when
    an old day leaves the window.
    """
    return values.ewm(alpha=1 / days, adjust=False, min_periods=days).mean()


def rsi(close, days):
    """Relative Strength Index: 0-100 score of recent up-moves vs. down-moves.

    Near 0  = it has mostly fallen recently (oversold)
    Near 100 = it has mostly risen recently (overbought)
    With days=2 it only looks at the last couple of days, so it swings a lot -
    which is exactly what we want for spotting short, sharp dips.
    """
    change = close.diff()                       # today's close minus yesterday's
    gains = change.clip(lower=0)                # keep up-moves, set down-moves to 0
    losses = -change.clip(upper=0)              # keep down-moves (as positive numbers)

    avg_gain = wilder_average(gains, days)
    avg_loss = wilder_average(losses, days)

    rs = avg_gain / avg_loss                    # "relative strength"
    return 100 - 100 / (1 + rs)


def atr(high, low, close, days):
    """Average True Range: how much the price typically moves in a day, in $.

    "True range" is the biggest of:
        - today's high minus today's low
        - gap up:   today's high vs. yesterday's close
        - gap down: today's low  vs. yesterday's close
    Including the gaps means overnight jumps count as movement too.
    """
    prev_close = close.shift(1)
    range_today = high - low
    gap_up = (high - prev_close).abs()
    gap_down = (low - prev_close).abs()

    # np.maximum takes the larger value cell-by-cell across the tables
    true_range = np.maximum(np.maximum(range_today, gap_up), gap_down)
    return wilder_average(true_range, days)


def add_indicators(prices):
    """Calculate every indicator for every ETF at once.

    Each indicator is a table shaped exactly like prices["Close"]:
    rows = dates, columns = tickers. That makes the rules easy to write later,
    e.g.  close > ma200  compares every ETF on every day in one line.
    """
    close, high, low = prices["Close"], prices["High"], prices["Low"]

    indicators = {
        "ma200": close.rolling(TREND_MA_DAYS).mean(),
        "ma5": close.rolling(EXIT_MA_DAYS).mean(),
        "rsi2": rsi(close, RSI_DAYS),
        "atr14": atr(high, low, close, ATR_DAYS),
    }
    return indicators


def check_indicators(prices, indicators, ticker="XLK"):
    """Print a few rows for one ETF so we can eyeball that the numbers make sense."""
    table = pd.DataFrame({
        "close": prices["Close"][ticker],
        "ma200": indicators["ma200"][ticker],
        "ma5": indicators["ma5"][ticker],
        "rsi2": indicators["rsi2"][ticker],
        "atr14": indicators["atr14"][ticker],
    })
    print(f"\n=== Indicator check: last 10 days of {ticker} ===")
    print(table.tail(10).round(2).to_string())

    # Entry "setup" = above 200-day MA AND RSI(2) below 10 (ignoring the
    # 3-position limit for now). This tells us roughly how often the rule fires.
    close = prices["Close"][SECTORS]
    setup = (close > indicators["ma200"][SECTORS]) & (indicators["rsi2"][SECTORS] < 10)
    setup = setup[setup.index >= BACKTEST_START]
    print(f"\n=== How often the entry setup fires (since {BACKTEST_START}) ===")
    print(setup.sum().to_string())
    print(f"Total: {int(setup.sum().sum())} ETF-days, "
          f"on {int(setup.any(axis=1).sum())} of {len(setup)} trading days")


# ---------------------------------------------------------------------------
# STEP 3: BACKTEST - THE TRADING LOOP
# ---------------------------------------------------------------------------
def build_signals(prices, indicators):
    """Turn the indicators into True/False tables for the entry and exit rules.

    Both only use each day's closing data, so they're known at the close.
    """
    close = prices["Close"][SECTORS]
    entry_setup = ((close > indicators["ma200"][SECTORS])
                   & (indicators["rsi2"][SECTORS] < RSI_ENTRY))
    exit_target = close > indicators["ma5"][SECTORS]
    return entry_setup, exit_target


def run_backtest(prices, indicators):
    """Walk through history one day at a time, the way a real trader would.

    Every day has two moments:
        OPEN  - carry out the orders we decided on last night (sells, then buys)
        CLOSE - count the day, check exit rules, look for new entries
    Orders decided at the close are only filled at the NEXT open, so we never
    trade on a price we couldn't have known yet (no lookahead bias).

    Returns:
        trades - one row per closed trade
        daily  - one row per day: account value, cash, number of positions
        positions - trades still open on the last day
    """
    entry_setup, exit_target = build_signals(prices, indicators)
    opens = prices["Open"][SECTORS]
    closes = prices["Close"][SECTORS]
    rsi2 = indicators["rsi2"][SECTORS]
    atr14 = indicators["atr14"][SECTORS]

    cash = STARTING_CAPITAL
    positions = {}          # ticker -> details of the open trade
    exits_tomorrow = {}     # ticker -> exit reason, sold at the next open
    entries_tomorrow = []   # (ticker, ATR on signal day), bought at the next open
    trades = []             # one dict per closed trade
    daily = []              # one dict per day

    dates = closes.index[closes.index >= BACKTEST_START]
    for date in dates:
        today_open = opens.loc[date]
        today_close = closes.loc[date]

        # --- AT THE OPEN ----------------------------------------------------
        # 1. Sell first, so the cash is available for today's buys.
        for ticker, reason in exits_tomorrow.items():
            pos = positions.pop(ticker)                 # remove it from our holdings
            exit_price = today_open[ticker]
            proceeds = pos["shares"] * exit_price * (1 - COST_PER_SIDE)
            cash += proceeds
            trades.append({
                "ticker": ticker,
                "entry_date": pos["entry_date"],
                "exit_date": date,
                "entry_price": pos["entry_price"],
                "exit_price": exit_price,
                "days_held": pos["days_held"],
                "exit_reason": reason,
                "pnl": proceeds - pos["cost_basis"],
                "return": proceeds / pos["cost_basis"] - 1,
            })
        exits_tomorrow = {}

        # 2. Then buy. Each new position gets 33% of the account value right now
        #    (or whatever cash is left, if that's less).
        account_value = cash + sum(p["shares"] * today_open[t] for t, p in positions.items())
        for ticker, signal_atr in entries_tomorrow:
            entry_price = today_open[ticker]
            amount = min(POSITION_SIZE * account_value, cash)
            if np.isnan(entry_price) or amount <= 0:
                continue                                # no price or no cash: skip it
            cash -= amount
            positions[ticker] = {
                "entry_date": date,
                "entry_price": entry_price,
                "shares": amount * (1 - COST_PER_SIDE) / entry_price,   # cost paid up front
                "cost_basis": amount,                   # dollars we spent, incl. cost
                "stop": entry_price - ATR_STOP_MULT * signal_atr,       # fixed at entry
                "days_held": 0,
            }
        entries_tomorrow = []

        # --- AT THE CLOSE ---------------------------------------------------
        # 3. Count the day, then check the exit rules for every position.
        #    If several apply, the reason is recorded in this order.
        for ticker, pos in positions.items():
            pos["days_held"] += 1
            if today_close[ticker] <= pos["stop"]:
                exits_tomorrow[ticker] = "stop-loss"
            elif exit_target.loc[date, ticker]:
                exits_tomorrow[ticker] = "above 5-day MA"
            elif pos["days_held"] >= MAX_HOLD_DAYS:
                exits_tomorrow[ticker] = "time (7 days)"

        # 4. Look for entries. Slots being sold tomorrow morning count as free.
        free_slots = MAX_POSITIONS - len(positions) + len(exits_tomorrow)
        if free_slots > 0:
            today_setup = entry_setup.loc[date]
            candidates = [t for t in today_setup[today_setup].index if t not in positions]
            ranked = rsi2.loc[date, candidates].sort_values()   # lowest RSI(2) first
            for ticker in ranked.index[:free_slots]:
                entries_tomorrow.append((ticker, atr14.loc[date, ticker]))

        # 5. Record the account value at today's close.
        holdings = sum(p["shares"] * today_close[t] for t, p in positions.items())
        daily.append({"date": date, "equity": cash + holdings,
                      "cash": cash, "positions": len(positions)})

    trades = pd.DataFrame(trades)
    daily = pd.DataFrame(daily).set_index("date")
    return trades, daily, positions


def check_backtest(trades, daily, open_positions):
    """Print a quick summary so we can eyeball that the trading logic behaves."""
    print("\n=== Backtest check ===")
    print(f"Period: {daily.index[0].date()} to {daily.index[-1].date()}")
    print(f"Account value: ${STARTING_CAPITAL:,.0f} -> ${daily['equity'].iloc[-1]:,.0f}")
    print(f"Closed trades: {len(trades)}")
    print(f"Average days held: {trades['days_held'].mean():.1f}")
    print(f"Average positions held per day: {daily['positions'].mean():.2f} of {MAX_POSITIONS}")

    print("\nWhy trades exited:")
    print(trades["exit_reason"].value_counts().to_string())

    show = trades.copy()
    show["return"] = (show["return"] * 100).round(2)
    show = show.rename(columns={"return": "return_%"}).round(2)
    print("\nFirst 10 trades:")
    print(show.head(10).to_string(index=False))
    print("\nLast 5 trades:")
    print(show.tail(5).to_string(index=False))

    print(f"\nStill open on the last day: {list(open_positions) or 'none'}")

    trades.to_csv("trades.csv", index=False)
    print("Full trade list saved to trades.csv")


# ---------------------------------------------------------------------------
# RUN EVERYTHING
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    prices = load_prices()
    check_data(prices)

    indicators = add_indicators(prices)
    check_indicators(prices, indicators)

    trades, daily, open_positions = run_backtest(prices, indicators)
    check_backtest(trades, daily, open_positions)
