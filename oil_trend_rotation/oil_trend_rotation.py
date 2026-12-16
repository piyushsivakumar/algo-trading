"""
Oil Trend Rotation - a simple first backtest
=============================================

The idea (one sentence):
    When oil is in an uptrend (above its 200-day average), hold energy stocks (XLE).
    Otherwise, hold the S&P 500 (SPY).

Why it might work:
    Energy companies earn more when oil is high and rising, while the broad market
    often struggles during oil shocks. So we try to "ride" oil uptrends with energy
    stocks and sit in the broad market the rest of the time.

What this script does:
    1. Downloads data   - oil prices (FRED) and ETF prices (Yahoo Finance)
    2. Builds a signal  - is oil above its 200-day moving average?
    3. Backtests        - simulates holding XLE or SPY based on the signal
    4. Measures results - return, risk and drawdown vs. simply holding SPY or XLE
    5. Plots a chart    - saved as results.png

Run it with:  python oil_trend_rotation.py
"""

import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# SETTINGS - change these to experiment
# ---------------------------------------------------------------------------
START_DATE = "2005-01-01"   # when the backtest starts
MA_DAYS = 200               # length of the moving average (in trading days)
COST_PER_SWITCH = 0.002     # 0.2% each time we switch (0.1% to sell + 0.1% to buy)
OUT_OF_SAMPLE_START = "2026-01-01"  # 2026 = the Iran war period, kept separate as a test


# ---------------------------------------------------------------------------
# STEP 1: GET THE DATA
# ---------------------------------------------------------------------------
def load_oil_prices():
    """Download daily WTI crude oil prices from FRED (free, no account needed)."""
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILWTICO"
    # FRED marks missing days (holidays) with "." so we tell pandas to treat that as blank
    oil = pd.read_csv(url, index_col=0, parse_dates=True, na_values=".")
    oil.columns = ["oil"]
    return oil["oil"]


def load_etf_prices(tickers=("SPY", "XLE")):
    """Download daily ETF prices from Yahoo Finance.

    auto_adjust=True means prices include dividends, so returns are total returns.
    """
    data = yf.download(list(tickers), start=START_DATE, auto_adjust=True, progress=False)
    return data["Close"]


def build_dataset():
    """Combine oil and ETF prices into one table, one row per trading day."""
    etfs = load_etf_prices()
    oil = load_oil_prices()

    # Keep only days the stock market was open, and attach the oil price for each day.
    df = etfs.join(oil, how="left")

    # If oil has no price on a stock trading day, use the last known oil price.
    df["oil"] = df["oil"].ffill()

    return df.dropna()


# ---------------------------------------------------------------------------
# STEP 2: BUILD THE SIGNAL
# ---------------------------------------------------------------------------
def add_signal(df):
    """Add the moving average and the trading signal to the table."""
    df = df.copy()

    # Average oil price over the last MA_DAYS trading days
    df["oil_ma"] = df["oil"].rolling(MA_DAYS).mean()

    # Signal: 1 = oil in uptrend -> hold XLE,  0 = not -> hold SPY
    df["signal"] = (df["oil"] > df["oil_ma"]).astype(int)

    # IMPORTANT: we only know today's signal after today's close, so we can only
    # act on it TOMORROW. shift(1) moves the signal one day forward.
    # Skipping this step is called "lookahead bias" - the #1 backtesting mistake.
    df["position"] = df["signal"].shift(1)

    return df.dropna()


# ---------------------------------------------------------------------------
# STEP 3: BACKTEST
# ---------------------------------------------------------------------------
def run_backtest(df):
    """Calculate daily returns for the strategy and the two benchmarks."""
    df = df.copy()

    # Daily % change of each ETF
    df["spy_ret"] = df["SPY"].pct_change()
    df["xle_ret"] = df["XLE"].pct_change()

    # Strategy return: XLE's return on days we hold XLE, SPY's return otherwise
    df["strat_ret"] = df["position"] * df["xle_ret"] + (1 - df["position"]) * df["spy_ret"]

    # Subtract trading costs on days we switch (position changes from 0 to 1 or 1 to 0)
    df["switch"] = df["position"].diff().abs()
    df["strat_ret"] = df["strat_ret"] - df["switch"] * COST_PER_SWITCH

    return df.dropna()


# ---------------------------------------------------------------------------
# STEP 4: MEASURE RESULTS
# ---------------------------------------------------------------------------
def performance_stats(returns):
    """Turn a series of daily returns into the key numbers investors look at."""
    years = len(returns) / 252                        # ~252 trading days per year
    growth = (1 + returns).prod()                     # $1 grows to this much
    cagr = growth ** (1 / years) - 1                  # average yearly return
    volatility = returns.std() * 252 ** 0.5           # yearly ups and downs
    sharpe = cagr / volatility if volatility > 0 else 0  # return per unit of risk

    # Max drawdown: the worst fall from a previous peak
    equity = (1 + returns).cumprod()
    drawdown = equity / equity.cummax() - 1

    return {
        "Total return": f"{growth - 1:.1%}",
        "CAGR": f"{cagr:.1%}",
        "Volatility": f"{volatility:.1%}",
        "Sharpe": f"{sharpe:.2f}",
        "Max drawdown": f"{drawdown.min():.1%}",
    }


def compare(df, label):
    """Print a table comparing the strategy with buy-and-hold SPY and XLE."""
    table = pd.DataFrame({
        "Strategy": performance_stats(df["strat_ret"]),
        "Hold SPY": performance_stats(df["spy_ret"]),
        "Hold XLE": performance_stats(df["xle_ret"]),
    })
    print(f"\n=== {label}: {df.index[0].date()} to {df.index[-1].date()} ===")
    print(table.to_string())
    print(f"Time in XLE: {df['position'].mean():.0%}   |   Switches: {int(df['switch'].sum())}")


# ---------------------------------------------------------------------------
# STEP 5: CHART
# ---------------------------------------------------------------------------
def plot_results(df):
    """Two charts: growth of $1, and oil vs. its moving average."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=True)

    (1 + df["strat_ret"]).cumprod().plot(ax=ax1, label="Strategy", linewidth=2)
    (1 + df["spy_ret"]).cumprod().plot(ax=ax1, label="Hold SPY", alpha=0.7)
    (1 + df["xle_ret"]).cumprod().plot(ax=ax1, label="Hold XLE", alpha=0.7)
    ax1.set_yscale("log")   # log scale makes long-term growth easier to compare
    ax1.set_title("Growth of $1")
    ax1.axvline(pd.Timestamp(OUT_OF_SAMPLE_START), color="grey", linestyle="--")
    ax1.legend()

    df["oil"].plot(ax=ax2, label="WTI oil", color="black", linewidth=1)
    df["oil_ma"].plot(ax=ax2, label=f"{MA_DAYS}-day average", color="orange")
    # Shade the periods when the strategy held XLE
    ax2.fill_between(df.index, 0, df["oil"].max(), where=df["position"] == 1,
                     color="green", alpha=0.1, label="Holding XLE")
    ax2.set_title("Oil price and signal")
    ax2.legend()

    plt.tight_layout()
    plt.savefig("results.png", dpi=150)
    print("\nChart saved to results.png")
    plt.show()


# ---------------------------------------------------------------------------
# RUN EVERYTHING
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    data = build_dataset()
    data = add_signal(data)
    data = run_backtest(data)

    # In-sample: the history we'd use to develop the idea
    compare(data[data.index < OUT_OF_SAMPLE_START], "In-sample (development)")
    # Out-of-sample: 2026, the Iran war period, as an honest test
    compare(data[data.index >= OUT_OF_SAMPLE_START], "Out-of-sample (2026)")

    plot_results(data)
