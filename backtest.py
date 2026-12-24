"""Brent-WTI spread mean reversion, walk-forward. Spot prices (research proxy, not tradeable futures)."""
import itertools
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint

COST = 0.04  # USD/bbl per unit change in spread position (both legs); an assumption

def load():
    r = lambda f: pd.read_csv(f, parse_dates=["Date"], index_col="Date")["Price"]
    return pd.concat({"brent": r("data/oil-prices_brent-daily.csv"), "wti": r("data/oil-prices_wti-daily.csv")}, axis=1).dropna()

def positions(s, window, entry, exit_):
    z = (s - s.rolling(window).mean()) / s.rolling(window).std()
    pos, p = [], 0
    for v in z:
        if np.isnan(v): p = 0
        elif p == 0 and abs(v) > entry: p = -int(np.sign(v))
        elif (p == 1 and v > -exit_) or (p == -1 and v < exit_): p = 0
        pos.append(p)
    return pd.Series(pos, index=s.index)

def pnl(s, pos, cost=COST):
    held = pos.shift(1).fillna(0)  # signal at close t, filled at close t, earns from t+1
    return held * s.diff().fillna(0) - cost * held.diff().abs().fillna(0)

def sharpe(x): return float(x.mean() / x.std() * np.sqrt(252)) if x.std() > 0 else 0.0

def walk_forward(s, cost=COST, train_years=5):
    grid = list(itertools.product([20, 40, 60, 120], [1.0, 1.5, 2.0], [0.0, 0.5]))
    runs = {g: positions(s, *g) for g in grid}
    nets = {g: pnl(s, p, cost) for g, p in runs.items()}
    pos = pd.Series(np.nan, index=s.index); picks = {}
    for y in range(s.index[0].year + train_years, s.index[-1].year + 1):
        tr = (s.index.year >= y - train_years) & (s.index.year < y)
        best = max(grid, key=lambda g: sharpe(nets[g][tr]))
        picks[y] = best; pos[s.index.year == y] = runs[best][s.index.year == y]
    pos = pos.dropna()
    return pnl(s.loc[pos.index], pos, cost), pos, picks

def stats(net, pos):
    eq = net.cumsum()
    return dict(start=str(net.index[0].date()), end=str(net.index[-1].date()), sharpe=round(sharpe(net), 2),
                total_usd_bbl=round(eq.iloc[-1], 1), max_dd_usd_bbl=round((eq - eq.cummax()).min(), 1),
                trades=int(((pos != 0) & (pos != pos.shift())).sum()))

if __name__ == "__main__":
    df = load(); s = df.brent - df.wti
    print("obs", len(df), df.index[0].date(), df.index[-1].date())
    for name, part in [("full", df), ("2015+", df["2015":])]:
        sp = part.brent - part.wti
        x = sp.values; b = sm.OLS(np.diff(x), sm.add_constant(x[:-1])).fit().params[1]
        print(name, "ADF p=%.4f" % adfuller(sp)[1], "coint p=%.4f" % coint(part.brent, part.wti)[1], "half-life=%.1f d" % (-np.log(2) / np.log1p(b)))
    for c in [0, 0.02, COST, 0.10]:
        net, pos, picks = walk_forward(s, c)
        print("cost", c, stats(net, pos))
    net, pos, picks = walk_forward(s)
    for a, b in [("1992", "2009"), ("2010", "2019"), ("2020", "2026")]:
        print(a, b, stats(net[a:b], pos[a:b]))
    ex = net[(net.index < "2020-03-01") | (net.index > "2020-05-31")]
    print("ex Mar-May 2020 sharpe", round(sharpe(ex), 2))
    lag = pnl(s.loc[pos.index], pos.shift(1).fillna(0))
    print("extra 1-day delay sharpe", round(sharpe(lag), 2))
