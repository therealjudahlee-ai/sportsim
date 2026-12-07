"""Market-anchored calibration, learned from the app's own track record.

The first 10 days of logged Kalshi picks showed the raw model is ~10 points overconfident
in every probability range, while Kalshi's own prices were almost perfectly calibrated.
So instead of trusting the model outright, every probability is passed through

        logit(p) = a + b * logit(kalshi price) + c * logit(model probability)

fit separately per market type (sport / kind / stat) on graded results. With no evidence
the fit stays at (a=0, b=1, c=0) = "trust the market"; the model only earns weight (c > 0)
where it has actually added information. The fit is re-run every day by the refresh job.

Each group also gets a time-ordered holdout test: "proven" = the calibrated probabilities
beat Kalshi's price on games the fit never saw. The UI only treats proven groups as edges.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

CAL_PATH = Path(__file__).with_name("calibration.json")
LEVELS = (("sport", "kind", "stat"), ("sport", "kind"), ("kind",), ())
MIN_N = 150           # graded contracts needed before a group gets its own fit
PRIOR = np.array([0.0, 1.0, 0.0])
LAMBDA = 40.0         # strength of the pull toward "trust the market"
PROVEN_MARGIN = 0.002 # holdout log-loss improvement over the price needed to call a group proven
MIN_TEST = 100

_cache: dict | None = None


def _clip(p):
    return np.clip(np.asarray(p, dtype=float), 0.01, 0.99)


def _logit(p):
    p = _clip(p)
    return np.log(p / (1 - p))


def _sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def _logloss(p, y):
    p = _clip(p)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _fit_group(price, model, won, lam: float = LAMBDA) -> np.ndarray:
    y = np.asarray(won, dtype=float)
    X = np.column_stack([np.ones(len(y)), _logit(price), _logit(model)])
    n = len(y)

    def loss(w):
        z = X @ w
        return -np.mean(y * z - np.logaddexp(0, z)) + lam / n * np.sum((w - PRIOR) ** 2)

    return minimize(loss, PRIOR.copy(), method="BFGS").x


def _key(level: tuple, row) -> str:
    return "|".join(str(row[c]) for c in level) if level else "*"


def fit(graded: pd.DataFrame, holdout_frac: float = 0.3) -> dict:
    """graded: kalshi_track.graded() output (needs sport, kind, stat, price, model_prob=RAW, won, logged_at)."""
    g = graded.dropna(subset=["price", "model_prob"]).copy()
    g["stat"] = g["stat"].fillna("").astype(str)
    g = g.sort_values("logged_at")
    groups = {}
    for level in LEVELS:
        parts = [((), g)] if not level else list(g.groupby(list(level)))
        for keyvals, d in parts:
            if len(d) < MIN_N:
                continue
            keyvals = keyvals if isinstance(keyvals, tuple) else (keyvals,)
            key = "|".join(str(k) for k in keyvals) if level else "*"
            w = _fit_group(d["price"], d["model_prob"], d["won"])
            # time-ordered holdout: fit on the earlier part, test on the later part
            cut = int(len(d) * (1 - holdout_frac))
            tr, te = d.iloc[:cut], d.iloc[cut:]
            proven, ll_price, ll_cal = False, np.nan, np.nan
            if len(te) >= MIN_TEST and len(tr) >= MIN_N // 2:
                wt = _fit_group(tr["price"], tr["model_prob"], tr["won"])
                yt = te["won"].astype(float).values
                pc = _sig(wt[0] + wt[1] * _logit(te["price"]) + wt[2] * _logit(te["model_prob"]))
                ll_price, ll_cal = _logloss(te["price"], yt), _logloss(pc, yt)
                proven = bool(ll_cal < ll_price - PROVEN_MARGIN and wt[2] > 0.05)
            groups[f"{len(level)}:{key}"] = {
                "a": float(w[0]), "b": float(w[1]), "c": float(w[2]), "n": int(len(d)),
                "proven": proven, "holdout_logloss_price": ll_price, "holdout_logloss_cal": ll_cal,
            }
    return {"fitted_at": pd.Timestamp.now(tz="UTC").isoformat(), "n_total": int(len(g)), "groups": groups}


def save(cal: dict, path: Path | None = None) -> None:
    global _cache
    (path or CAL_PATH).write_text(json.dumps(cal, indent=2, default=lambda x: None if pd.isna(x) else x))
    if path is None:
        _cache = cal


def load(path: Path | None = None) -> dict:
    global _cache
    if _cache is not None and path is None:
        return _cache
    p = path or CAL_PATH
    cal = json.loads(p.read_text()) if p.exists() else {"groups": {}}
    if path is None:
        _cache = cal
    return cal


def reset_cache():
    global _cache
    _cache = None


# Identity calibration (probability = raw model) — used by tests and for comparisons.
RAW = {"groups": {"0:*": {"a": 0.0, "b": 0.0, "c": 1.0, "n": 0, "proven": True}}}

# Before any data exists: lean on the market, give the model a small say.
DEFAULT = {"a": 0.0, "b": 0.8, "c": 0.2, "n": 0, "proven": False}


def lookup(sport: str, kind: str, stat, cal: dict | None = None) -> dict:
    cal = cal if cal is not None else load()
    gr = cal.get("groups", {})
    stat = "" if stat is None or (isinstance(stat, float) and np.isnan(stat)) else str(stat)
    for k in (f"3:{sport}|{kind}|{stat}", f"2:{sport}|{kind}", f"1:{kind}", "0:*"):
        if k in gr:
            return {**gr[k], "group": k}
    return {**DEFAULT, "group": "default"}


def apply(sport: str, kind: str, stat, price, model, cal: dict | None = None) -> tuple[np.ndarray, dict]:
    """Calibrated probability for buying a side at `price` that the raw model rates `model`."""
    g = lookup(sport, kind, stat, cal)
    p = _sig(g["a"] + g["b"] * _logit(price) + g["c"] * _logit(model))
    return p, g


def table(cal: dict | None = None) -> pd.DataFrame:
    cal = cal if cal is not None else load()
    rows = []
    for k, v in cal.get("groups", {}).items():
        lvl, name = k.split(":", 1)
        rows.append({"market": name.replace("|", " · ").replace("*", "all markets").strip(" ·"), "level": int(lvl),
                     "contracts": v["n"], "model_weight": v["c"], "market_weight": v["b"], "proven": v["proven"],
                     "holdout_vs_price": (v["holdout_logloss_price"] - v["holdout_logloss_cal"])
                     if v.get("holdout_logloss_price") is not None else np.nan})
    df = pd.DataFrame(rows)
    return df.sort_values(["level", "contracts"], ascending=[False, False]) if not df.empty else df
