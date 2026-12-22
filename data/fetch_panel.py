# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Download the daily S&P 500 panel used in the paper (yfinance, auto-adjusted OHLCV).

  python data/fetch_panel.py            # main panel 2016-01-01 .. 2025-12-31 -> data/panel.pkl
  python data/fetch_panel.py --recent   # 2023-01-01 .. today -> data/panel_recent.pkl (fresh 2026 window)

The ticker list (data/tickers.txt) is the 498 current constituents used in the paper, so the universe carries
survivorship bias; it is identical across all arms. yfinance re-bases adjusted prices over time, so a fresh
download will not reproduce the paper's numbers to the last digit.
"""
import argparse, os, time
import pandas as pd
import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))


def fetch(start, end, out):
    tickers = open(os.path.join(HERE, "tickers.txt")).read().split()
    frames = {f: {} for f in ("open", "high", "low", "close", "volume")}
    for i in range(0, len(tickers), 100):
        b = tickers[i:i + 100]
        raw = yf.download(b, start=start, end=end, group_by="ticker", auto_adjust=True, progress=False, threads=True)
        for t in b:
            try:
                d = raw[t].dropna(subset=["Close"])
            except KeyError:
                continue
            for f, c in (("open", "Open"), ("high", "High"), ("low", "Low"), ("close", "Close"), ("volume", "Volume")):
                frames[f][t] = d[c]
        print("batch", i // 100 + 1, flush=True)
        time.sleep(2)
    P = {f: pd.DataFrame(v).reindex(columns=tickers).astype(float) for f, v in frames.items()}
    for f in P:
        P[f].index = pd.to_datetime(P[f].index).tz_localize(None)
    P["close"] = P["close"].where(P["close"] > 0)
    pd.to_pickle(P, out)
    print(out, P["close"].shape, P["close"].index.min().date(), P["close"].index.max().date())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--recent", action="store_true")
    a = ap.parse_args()
    if a.recent:
        fetch("2023-01-01", pd.Timestamp.today().strftime("%Y-%m-%d"), os.path.join(HERE, "panel_recent.pkl"))
    else:
        fetch("2016-01-01", "2025-12-31", os.path.join(HERE, "panel.pkl"))
