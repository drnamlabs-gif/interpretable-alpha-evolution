# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
"""Shared pieces for the LLM-operator ablation: panel, IC judge, Alpha101 surface printer/parser,
random grammar, blind GP operators, opaque-name masking."""
import os, random, re, sys
import numpy as np
import pandas as pd

SRC = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(SRC)
HERE = ROOT  # outputs (runs/, results/) live at the repo root
sys.path.insert(0, SRC)
import dsl, ops  # noqa: E402

SPLITS = {"train": ("2017-01-01", "2021-12-31"), "val": ("2022-01-01", "2023-12-31"),
          "test": ("2024-01-01", "2025-12-31"), "fresh": ("2026-01-01", "2026-12-31")}
MAX_SIZE = 30

# ------------------------------------------------------------------ data
def build_panel(path):
    raw = pd.read_pickle(path)
    P = {k: raw[k].astype(float) for k in ("open", "high", "low", "close", "volume")}
    P["vwap"] = (P["high"] + P["low"] + P["close"]) / 3.0          # typical price; panel has no vwap
    P["returns"] = P["close"].pct_change(fill_method=None)
    P["amount"] = P["close"] * P["volume"]
    P["cap"] = P["close"] * P["volume"].rolling(20, min_periods=5).mean()
    R = (P["close"] / P["open"] - 1).shift(-1)                    # T+0: enter open t+1, exit close t+1
    return P, R


def mask_of(idx, name):
    a, b = SPLITS[name]
    return (idx >= pd.Timestamp(a)) & (idx <= pd.Timestamp(b))


def daily_ic(S, R, min_names=100):
    """Cross-sectional Spearman IC per day. S, R: DataFrames (date x asset)."""
    S = S.replace([np.inf, -np.inf], np.nan)
    m = S.notna() & R.notna()
    a = S.where(m).rank(axis=1).values
    b = R.where(m).rank(axis=1).values
    n = m.values.sum(axis=1)
    with np.errstate(all="ignore"):
        a = a - np.nanmean(a, axis=1, keepdims=True)
        b = b - np.nanmean(b, axis=1, keepdims=True)
        num = np.nansum(a * b, axis=1)
        den = np.sqrt(np.nansum(a * a, axis=1) * np.nansum(b * b, axis=1))
        ic = num / den
    ic[(n < min_names) | ~np.isfinite(ic)] = np.nan
    return pd.Series(ic, index=S.index)


PLANT = "rank(correlation(ts_rank((high - low), 10), delta(volume, 3), 20))"


def plant_z(P):
    S = ops.ev(parse_text(PLANT), P).rank(axis=1)
    return S.sub(S.mean(axis=1), axis=0).div(S.std(axis=1), axis=0)


def calibrate_kappa(P, R, ic_target):
    """kappa such that the plant's mean train IC on R + kappa * sigma_t * Z equals ic_target."""
    Z, sig = plant_z(P), R.std(axis=1)
    m = mask_of(R.index, "train")
    f = lambda k: daily_ic(Z, R + Z.mul(sig, axis=0) * k)[m].mean()
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < ic_target else (lo, mid)
    return (lo + hi) / 2


class Judge:
    def __init__(self, path=os.path.join(ROOT, "data", "panel.pkl"), splits=("train", "val", "test"), snr=0.0):
        self.P, self.R = build_panel(path)
        self.kappa = 0.0
        if snr > 0:
            cache = os.path.join(ROOT, "data", "kappa_cache.json")
            import json
            kc = json.load(open(cache)) if os.path.exists(cache) else {}
            if str(snr) not in kc:
                kc[str(snr)] = calibrate_kappa(self.P, self.R, snr)
                json.dump(kc, open(cache, "w"), indent=1)
            self.kappa = kc[str(snr)]
            Z = plant_z(self.P)
            self.Z = Z
            self.R = self.R + Z.mul(self.R.std(axis=1), axis=0) * self.kappa
        self.splits = splits
        self.masks = {s: mask_of(self.R.index, s) for s in splits}

    def signal(self, tree):
        S = ops.ev(tree, self.P)
        if not isinstance(S, pd.DataFrame):
            raise ops.Unsupported("constant")
        return S

    def judge(self, tree):
        try:
            with np.errstate(all="ignore"):
                ic = daily_ic(self.signal(tree), self.R)
        except Exception as e:
            return dict(valid=False, fit=-1.0, why=type(e).__name__)
        out = dict(valid=True)
        for s, m in self.masks.items():
            x = ic[m]
            out[s + "_cover"] = float(x.notna().mean())
            out[s + "_ic"] = float(x.mean()) if x.notna().any() else None
        tr = out.get("train_ic")
        if tr is None or out["train_cover"] < 0.5 or not np.isfinite(tr):
            out.update(valid=False, fit=-1.0, why="coverage")
        else:
            out["fit"] = tr
        return out


# ------------------------------------------------------------------ vocabulary
FIELDS = ["open", "high", "low", "close", "volume", "vwap", "returns", "amount"]
UN = ["rank", "abs", "log", "sign", "scale"]                       # f(a)
TS1 = ["delay", "delta", "ts_mean", "ts_sum", "ts_std", "ts_min", "ts_max", "ts_rank", "decay_linear",
       "ts_argmax", "ts_argmin"]                                    # f(a, n)
TS2 = ["ts_corr", "ts_cov"]                                         # f(a, b, n)
BIN = ["add", "sub", "mul", "div"]
WINS = [2, 3, 5, 10, 20, 30, 60]
# canonical -> Alpha101 surface name
SURF = {"rank": "rank", "abs": "abs", "log": "log", "sign": "sign", "scale": "scale", "delay": "delay",
        "delta": "delta", "ts_mean": "ts_mean", "ts_sum": "sum", "ts_std": "stddev", "ts_min": "ts_min",
        "ts_max": "ts_max", "ts_rank": "ts_rank", "decay_linear": "decay_linear", "ts_argmax": "ts_argmax",
        "ts_argmin": "ts_argmin", "ts_corr": "correlation", "ts_cov": "covariance",
        "signedpower": "signedpower", "elem_max": "max", "elem_min": "min"}
INFIX = {"add": "+", "sub": "-", "mul": "*", "div": "/", "lt": "<", "gt": ">", "le": "<=", "ge": ">=",
         "pow": "^", "eq": "==", "ne": "!="}
dsl.MAPS["llm"] = dict(dsl.A101, ts_mean="ts_mean", mean="ts_mean", ts_sum="ts_sum", ts_std="ts_std",
                       ts_corr="ts_corr", ts_cov="ts_cov", stddev="ts_std", corr="ts_corr")
ALLOWED = set(UN) | set(TS1) | set(TS2) | set(BIN) | {"neg", "signedpower", "lt", "gt", "le", "ge", "if",
                                                      "elem_max", "elem_min", "pow", "field", "const"}


def signature_lines(names):
    """One line per function in the prompt: name(args). `names` maps canonical -> shown name."""
    out = []
    for c in UN:
        out.append("%s(a)" % names[c])
    for c in TS1:
        out.append("%s(a, n)" % names[c])
    for c in TS2:
        out.append("%s(a, b, n)" % names[c])
    out.append("%s(a, p)" % names["signedpower"])
    out.append("%s(a, b)" % names["elem_max"])
    out.append("%s(a, b)" % names["elem_min"])
    return out


def to_text(t, names=SURF, fields=None):
    k = t[0]
    if k == "field":
        return fields[t[1]] if fields else t[1]
    if k == "const":
        v = t[1]
        return str(int(v)) if float(v) == int(v) else "%g" % v
    if k == "neg":
        return "-(%s)" % to_text(t[1], names, fields)
    if k in INFIX:
        return "(%s %s %s)" % (to_text(t[1], names, fields), INFIX[k], to_text(t[2], names, fields))
    if k == "if":
        return "(%s ? %s : %s)" % tuple(to_text(c, names, fields) for c in t[1:])
    if k == "ts_mean" and t[1][0] == "field" and t[1][1] == "amount" and not fields and names is SURF:
        pass
    return "%s(%s)" % (names[k], ", ".join(to_text(c, names, fields) for c in t[1:]))


def ops_in(t):
    if t[0] in ("field", "const"):
        return {t[0]}
    s = {t[0]}
    for c in t[1:]:
        s |= ops_in(c)
    return s


def parse_text(s, unmask=None):
    """Parse one LLM line (Alpha101 surface). unmask: dict opaque token -> surface token."""
    s = s.strip().strip("`").strip()
    s = re.sub(r"^\s*(\d+[\.\):]|[-*•]|\[\d+\])\s+", "", s)
    s = re.sub(r"^(alpha|formula)\s*\d*\s*[:=]\s*", "", s, flags=re.I)
    s = re.sub(r"\s*(score\s*=.*|#.*)$", "", s, flags=re.I)
    if unmask:
        s = re.sub(r"\b([fx]\d+)\b", lambda m: unmask.get(m.group(1), m.group(1)), s)
    if not s or "(" not in s and not re.search(r"[A-Za-z]", s):
        return None
    try:
        t = dsl.parse(s, "llm")
    except Exception:
        return None
    if not ops_in(t) <= ALLOWED or dsl.size(t) > MAX_SIZE:
        return None
    return t


def key(t):
    return dsl.prefix(t)


def abstract_key(t):
    return dsl.prefix(dsl.abstract(t))


# ------------------------------------------------------------------ masking (llm_mask arm)
def make_mask(rng):
    canon = UN + TS1 + TS2 + ["signedpower", "elem_max", "elem_min"]
    order = canon[:]; rng.shuffle(order)
    names = {c: "f%d" % (i + 1) for i, c in enumerate(order)}
    forder = FIELDS[:]; rng.shuffle(forder)
    fields = {f: "x%d" % (i + 1) for i, f in enumerate(forder)}
    unmask = {v: SURF[c] for c, v in names.items()}
    unmask.update({v: f for f, v in fields.items()})
    return names, fields, unmask


# ------------------------------------------------------------------ random grammar + blind GP
def rand_tree(rng, depth=3):
    if depth <= 0 or rng.random() < 0.25:
        return ("field", rng.choice(FIELDS))
    r = rng.random()
    if r < 0.2:
        return (rng.choice(UN), rand_tree(rng, depth - 1))
    if r < 0.55:
        return (rng.choice(TS1), rand_tree(rng, depth - 1), ("const", float(rng.choice(WINS))))
    if r < 0.7:
        return (rng.choice(TS2), rand_tree(rng, depth - 1), rand_tree(rng, depth - 1),
                ("const", float(rng.choice(WINS[1:]))))
    return (rng.choice(BIN), rand_tree(rng, depth - 1), rand_tree(rng, depth - 1))


def random_formula(rng):
    while True:
        t = ("rank", rand_tree(rng, rng.randint(2, 4))) if rng.random() < 0.5 else rand_tree(rng, rng.randint(2, 4))
        if t[0] != "field" and dsl.size(t) <= MAX_SIZE:
            return t


WINDOW_OPS = set(TS1) | set(TS2)


def paths(t, p=()):
    """Paths to series-typed nodes (window constants excluded)."""
    out = [p]
    if t[0] in ("field", "const"):
        return out
    for j, c in enumerate(t[1:]):
        if t[0] in WINDOW_OPS and j == len(t) - 2:
            continue
        out += paths(c, p + (j + 1,))
    return out


def win_paths(t, p=()):
    out = []
    if t[0] in ("field", "const"):
        return out
    if t[0] in WINDOW_OPS:
        out.append(p + (len(t) - 1,))
    for j, c in enumerate(t[1:]):
        out += win_paths(c, p + (j + 1,))
    return out


def get(t, p):
    for i in p:
        t = t[i]
    return t


def put(t, p, s):
    if not p:
        return s
    l = list(t)
    l[p[0]] = put(t[p[0]], p[1:], s)
    return tuple(l)


def gp_cross(rng, a, b):
    pa, pb = rng.choice(paths(a)), rng.choice(paths(b))
    return put(a, pa, get(b, pb)), put(b, pb, get(a, pa))


def gp_mut(rng, a):
    wp = win_paths(a)
    if wp and rng.random() < 0.3:
        return put(a, rng.choice(wp), ("const", float(rng.choice(WINS))))
    return put(a, rng.choice(paths(a)), rand_tree(rng, 2))
