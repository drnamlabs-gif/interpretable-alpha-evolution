# Dr. Nam H. Le. drnamlabs.com, bunnyquant.com
# One canonical DSL for formulaic alphas from different corpora
# (WorldQuant Alpha101, GTJA Alpha191, Qlib Alpha158).
# A formula is parsed to a tree: ("field", name) | ("const", value) | (op, child, ...).
import re

# ---------------------------------------------------------------- tokenizer
TOK = re.compile(r"""
    (?P<num>\d+\.\d*|\.\d+|\d+(?:[eE][-+]?\d+)?) |
    (?P<name>\$?[A-Za-z_][A-Za-z_0-9]*(?:\.[A-Za-z_][A-Za-z_0-9]*)?) |
    (?P<op>\|\||&&|<=|>=|==|!=|[-+*/^?:(),<>=|&])
""", re.X)


def tokenize(s):
    s = s.replace("，", ",").replace("（", "(").replace("）", ")")
    out, i = [], 0
    while i < len(s):
        if s[i].isspace():
            i += 1
            continue
        m = TOK.match(s, i)
        if not m:
            raise SyntaxError("bad char %r at %d" % (s[i], i))
        kind = m.lastgroup
        val = m.group(kind)
        if kind == "op":
            val = {"=": "==", "&": "&&", "|": "||"}.get(val, val)
        out.append((kind, val))
        i = m.end()
    return out


# ---------------------------------------------------------------- Pratt parser
BIN = {"?": 1, "||": 2, "&&": 3, "<": 4, ">": 4, "<=": 4, ">=": 4, "==": 4, "!=": 4,
       "+": 5, "-": 5, "*": 6, "/": 6, "^": 7}
OPNAME = {"||": "or", "&&": "and", "<": "lt", ">": "gt", "<=": "le", ">=": "ge", "==": "eq", "!=": "ne",
          "+": "add", "-": "sub", "*": "mul", "/": "div", "^": "pow"}


class Parser:
    def __init__(self, toks):
        self.t, self.i = toks, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else (None, None)

    def take(self, val=None):
        k, v = self.peek()
        if val is not None and v != val:
            raise SyntaxError("expected %r got %r" % (val, v))
        self.i += 1
        return k, v

    def expr(self, rbp=0):
        left = self.prefix()
        while True:
            k, v = self.peek()
            if k != "op" or v not in BIN or BIN[v] <= rbp:
                break
            self.take()
            if v == "?":
                a = self.expr(0)
                self.take(":")
                b = self.expr(0)
                left = ("if", left, a, b)
            elif v == "^":
                left = ("pow", left, self.expr(BIN[v] - 1))
            else:
                left = (OPNAME[v], left, self.expr(BIN[v]))
        return left

    def prefix(self):
        k, v = self.take()
        if k == "num":
            return ("const", float(v))
        if v == "-":
            e = self.expr(6)
            return ("const", -e[1]) if e[0] == "const" else ("neg", e)
        if v == "+":
            return self.expr(6)
        if v == "(":
            e = self.expr(0)
            self.take(")")
            return e
        if k == "name":
            if self.peek()[1] == "(":
                self.take("(")
                args = []
                if self.peek()[1] != ")":
                    args.append(self.expr(0))
                    while self.peek()[1] == ",":
                        self.take(",")
                        args.append(self.expr(0))
                self.take(")")
                return ("call", v, args)
            return ("name", v)
        raise SyntaxError("unexpected %r" % v)


def parse_raw(s):
    p = Parser(tokenize(s))
    e = p.expr(0)
    if p.i != len(p.t):
        raise SyntaxError("trailing tokens: %r" % (p.t[p.i:],))
    return e


# ---------------------------------------------------------------- canonicalisation
FIELDS = {"open", "high", "low", "close", "volume", "vwap", "returns", "amount", "cap"}
# GTJA appendix macros, expanded so every corpus shares one vocabulary.
GTJA_MACROS = {
    "RET": "CLOSE/DELAY(CLOSE,1)-1",
    "DTM": "(OPEN<=DELAY(OPEN,1)?0:MAX((HIGH-OPEN),(OPEN-DELAY(OPEN,1))))",
    "DBM": "(OPEN>=DELAY(OPEN,1)?0:MAX((OPEN-LOW),(OPEN-DELAY(OPEN,1))))",
    "TR": "MAX(MAX(HIGH-LOW,ABS(HIGH-DELAY(CLOSE,1))),ABS(LOW-DELAY(CLOSE,1)))",
    "HD": "HIGH-DELAY(HIGH,1)",
    "LD": "DELAY(LOW,1)-LOW",
}
EXTRA_FIELDS = {"banchmarkindexclose": "bm_close", "banchmarkindexopen": "bm_open",
                "benchmarkindexclose": "bm_close", "benchmarkindexopen": "bm_open",
                "mkt": "mkt", "smb": "smb", "hml": "hml"}

COMMON = {"rank": "rank", "delay": "delay", "delta": "delta", "scale": "scale", "abs": "abs", "log": "log",
          "sign": "sign", "signedpower": "signedpower", "indneutralize": "indneutralize",
          "decay_linear": "decay_linear", "decaylinear": "decay_linear"}
A101 = dict(COMMON, correlation="ts_corr", covariance="ts_cov", sum="ts_sum", product="ts_prod",
            stddev="ts_std", ts_min="ts_min", ts_max="ts_max", ts_argmax="ts_argmax", ts_argmin="ts_argmin",
            ts_rank="ts_rank")
GTJA = dict(COMMON, corr="ts_corr", cov="ts_cov", coviance="ts_cov", covariance="ts_cov", sum="ts_sum",
            mean="ts_mean", std="ts_std", tsmax="ts_max", tsmin="ts_min", tsrank="ts_rank", prod="ts_prod",
            sma="ts_sma", wma="ts_wma", regbeta="ts_regbeta", regresi="ts_regresi", count="ts_count",
            sumif="ts_sumif", ma="ts_mean", smean="ts_sma", delat="delta", highday="ts_highday", lowday="ts_lowday", sumac="cumsum", sequence="sequence",
            filter="filter", max="elem_max", min="elem_min")
QLIB = {"ref": "delay", "mean": "ts_mean", "std": "ts_std", "sum": "ts_sum", "max": "ts_max", "min": "ts_min",
        "greater": "elem_max", "less": "elem_min", "abs": "abs", "log": "log", "corr": "ts_corr",
        "slope": "ts_slope", "rsquare": "ts_rsquare", "resi": "ts_resi", "quantile": "ts_quantile",
        "rank": "ts_rank", "idxmax": "ts_argmax", "idxmin": "ts_argmin"}
MAPS = {"alpha101": A101, "gtja191": GTJA, "alpha158": QLIB}


class Unsupported(Exception):
    pass


def canon(raw, corpus):
    m = MAPS[corpus]
    kind = raw[0]
    if kind == "const":
        return raw
    if kind == "name":
        n = raw[1].lstrip("$").lower()
        if n in FIELDS:
            return ("field", n)
        if n in EXTRA_FIELDS:
            return ("field", EXTRA_FIELDS[n])
        a = re.fullmatch(r"adv(\d+)", n)
        if a:  # average daily dollar volume over d days
            return ("ts_mean", ("field", "amount"), ("const", float(a.group(1))))
        if n.startswith("indclass."):
            return ("field", n)
        if corpus == "gtja191" and raw[1].upper() in GTJA_MACROS:
            return canon(parse_raw(GTJA_MACROS[raw[1].upper()]), corpus)
        if n in ("vol",):
            return ("field", "volume")
        if n == "sequence":
            return ("field", "seq")
        if n == "self":
            raise Unsupported("recursive SELF")
        raise Unsupported("unknown name %s" % raw[1])
    if kind == "call":
        name, args = raw[1].lower(), [canon(a, corpus) for a in raw[2]]
        if name in ("min", "max") and len(args) == 2 and corpus in ("alpha101", "gtja191"):
            # min(x, d) with an integer window d >= 2 is the time-series op; otherwise elementwise
            d = args[1]
            ts = d[0] == "const" and d[1] >= 2 and d[1] == int(d[1])
            return (("ts_" if ts else "elem_") + name, *args)
        if name not in m:
            raise Unsupported("unknown op %s" % raw[1])
        return (m[name], *args)
    return (kind, *[canon(c, corpus) for c in raw[1:]])


def parse(formula, corpus):
    return canon(parse_raw(formula), corpus)


# ---------------------------------------------------------------- views
TS_OPS = {"delay", "delta", "decay_linear", "ts_corr", "ts_cov", "ts_sum", "ts_prod", "ts_std", "ts_mean",
          "ts_min", "ts_max", "ts_argmax", "ts_argmin", "ts_rank", "ts_sma", "ts_wma", "ts_regbeta",
          "ts_regresi", "ts_count", "ts_sumif", "ts_highday", "ts_lowday", "ts_slope", "ts_rsquare",
          "ts_resi", "ts_quantile"}


def prefix(t):
    if t[0] == "field":
        return t[1]
    if t[0] == "const":
        v = t[1]
        if isinstance(v, str):
            return v
        return str(int(v)) if v == int(v) else "%g" % v
    return "(" + " ".join([t[0]] + [prefix(c) for c in t[1:]]) + ")"


def abstract(t, window_slot=False):
    """Replace numeric constants: windows of time-series ops by W, other numbers by C."""
    if t[0] == "field":
        return t
    if t[0] == "const":
        return ("const", "W" if window_slot else "C")
    kids = []
    for j, c in enumerate(t[1:]):
        is_window = t[0] in TS_OPS and c[0] == "const" and j >= 1
        kids.append(abstract(c, is_window))
    return (t[0], *kids)


def size(t):
    return 1 if t[0] in ("field", "const") else 1 + sum(size(c) for c in t[1:])


def subtrees(t):
    yield t
    if t[0] not in ("field", "const"):
        for c in t[1:]:
            yield from subtrees(c)
