# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# Evaluate canonical DSL trees on a daily panel (DataFrames: date x asset).
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view as swv


class Unsupported(Exception):
    pass


def load_panel(path, start=None, end=None):
    d = pd.read_parquet(path)
    if start or end:
        dt = d.index.get_level_values("date")
        d = d[(dt >= (start or dt.min())) & (dt <= (end or dt.max()))]
    w = {c: d[c].unstack("asset").astype(float) for c in ("open", "high", "low", "close", "volume", "vwap")}
    w["returns"] = w["close"].pct_change(fill_method=None)
    w["amount"] = w["close"] * w["volume"]
    w["cap"] = w["close"] * w["volume"].rolling(20, min_periods=5).mean()
    return w


def win(c):
    if c[0] != "const" or isinstance(c[1], str):
        raise Unsupported("window must be a number")
    return max(1, int(np.floor(c[1])))


def roll_apply(x, w, fn):
    a = x.values
    if w > len(a):
        return pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    v = swv(a, w, axis=0)  # (T-w+1, N, w)
    out = np.full(a.shape, np.nan)
    with np.errstate(all="ignore"):
        out[w - 1:] = fn(v)
    return pd.DataFrame(out, index=x.index, columns=x.columns)


def _tsrank(v):
    last = v[..., -1:]
    ok = ~np.isnan(v)
    r = ((v <= last) & ok).sum(-1) / ok.sum(-1)
    r[np.isnan(last[..., 0])] = np.nan
    return r


def _decay(v):
    w = np.arange(1, v.shape[-1] + 1, dtype=float)
    return (v * w).sum(-1) / w.sum()


def _wma(v):
    w = 0.9 ** np.arange(v.shape[-1] - 1, -1, -1, dtype=float)
    return (v * w).sum(-1) / w.sum()


def _argmax(v):
    v = np.where(np.isnan(v), -np.inf, v)
    return v.argmax(-1).astype(float)


def _argmin(v):
    v = np.where(np.isnan(v), np.inf, v)
    return v.argmin(-1).astype(float)


def _num(x, like):
    return x if isinstance(x, pd.DataFrame) else pd.DataFrame(float(x), index=like.index, columns=like.columns)


def ev(t, P):
    k = t[0]
    if k == "field":
        if t[1] not in P:
            raise Unsupported("field " + t[1])
        return P[t[1]]
    if k == "const":
        if isinstance(t[1], str):
            raise Unsupported("string const")
        return float(t[1])
    if k == "indneutralize":  # no industry data here: demean across all assets
        x = ev(t[1], P)
        return x.sub(x.mean(axis=1), axis=0)
    if k in ("delay", "delta", "ts_mean", "ts_sum", "ts_std", "ts_min", "ts_max", "ts_rank", "decay_linear",
             "ts_wma", "ts_argmax", "ts_argmin", "ts_prod", "ts_highday", "ts_lowday"):
        x, w = ev(t[1], P), win(t[2])
        if not isinstance(x, pd.DataFrame):
            raise Unsupported("ts op on constant")
        if k == "delay":
            return x.shift(w)
        if k == "delta":
            return x - x.shift(w)
        r = x.rolling(w, min_periods=w)
        if k == "ts_mean":
            return r.mean()
        if k == "ts_sum":
            return r.sum()
        if k == "ts_std":
            return r.std()
        if k == "ts_min":
            return r.min()
        if k == "ts_max":
            return r.max()
        if k == "ts_prod":
            return np.exp(np.log(x.where(x > 0)).rolling(w, min_periods=w).sum())
        if k == "ts_rank":
            return roll_apply(x, w, _tsrank)
        if k == "decay_linear":
            return roll_apply(x, w, _decay)
        if k == "ts_wma":
            return roll_apply(x, w, _wma)
        if k in ("ts_argmax", "ts_highday"):
            return roll_apply(x, w, _argmax)
        return roll_apply(x, w, _argmin)
    if k in ("ts_corr", "ts_cov"):
        x, y, w = ev(t[1], P), ev(t[2], P), win(t[3])
        if not (isinstance(x, pd.DataFrame) and isinstance(y, pd.DataFrame)):
            raise Unsupported("corr of constant")
        r = x.rolling(w, min_periods=w)
        out = r.corr(y) if k == "ts_corr" else r.cov(y)
        return out.replace([np.inf, -np.inf], np.nan)
    if k == "ts_sma":  # GTJA SMA(A, n, m): EWM with alpha = m / n
        x, n, m = ev(t[1], P), t[2][1], t[3][1]
        return x.ewm(alpha=min(1.0, m / n), adjust=False).mean()
    kids = [ev(c, P) for c in t[1:]]
    like = next((c for c in kids if isinstance(c, pd.DataFrame)), None)
    with np.errstate(all="ignore"):
        if k == "rank":
            return kids[0].rank(axis=1, pct=True)
        if k == "scale":
            x = kids[0]
            return x.div(x.abs().sum(axis=1), axis=0)
        if like is None:
            raise Unsupported("constant expression")
        a = [_num(c, like) for c in kids]
        if k == "add":
            return a[0] + a[1]
        if k == "sub":
            return a[0] - a[1]
        if k == "mul":
            return a[0] * a[1]
        if k == "div":
            return (a[0] / a[1]).replace([np.inf, -np.inf], np.nan)
        if k == "neg":
            return -a[0]
        if k == "abs":
            return a[0].abs()
        if k == "log":
            return np.log(a[0].where(a[0] > 0))
        if k == "sign":
            return np.sign(a[0])
        if k in ("pow", "signedpower"):
            out = np.sign(a[0]) * a[0].abs() ** a[1] if k == "signedpower" else a[0] ** a[1]
            return out.replace([np.inf, -np.inf], np.nan)
        if k in ("lt", "gt", "le", "ge", "eq", "ne"):
            f = {"lt": np.less, "gt": np.greater, "le": np.less_equal, "ge": np.greater_equal, "eq": np.equal,
                 "ne": np.not_equal}[k]
            return f(a[0], a[1]).astype(float).where(a[0].notna() & a[1].notna())
        if k == "and":
            return ((a[0] > 0) & (a[1] > 0)).astype(float)
        if k == "or":
            return ((a[0] > 0) | (a[1] > 0)).astype(float)
        if k == "if":
            c = a[0]
            return a[1].where(c > 0, a[2]).where(c.notna())
        if k == "elem_max":
            return np.maximum(a[0], a[1])
        if k == "elem_min":
            return np.minimum(a[0], a[1])
    raise Unsupported("op " + k)
