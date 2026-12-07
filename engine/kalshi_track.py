"""Track record for Kalshi edges — no account or key needed.

Every scheduled refresh logs the contracts the model flags (price at that moment),
then grades them once Kalshi settles the market. That answers the real question:
"if I'd bought what the app flagged, at the price it showed, would I be up after fees?"
Closing-line value (CLV) compares the logged price with the last traded price before
the market closed — positive CLV means the market moved toward the model.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .common import Diagnostics
from .kalshi import event_of, fetch_event_markets, fetch_market, parse_event, taker_fee

ROOT = Path(__file__).resolve().parents[1]
EDGES_PATH = ROOT / "predictions" / "kalshi_edges.csv"
RESULTS_PATH = ROOT / "predictions" / "kalshi_results.csv"
# model_prob = RAW model probability (what calibration learns from); model_cal / ev_cal = calibrated
COLS = ["logged_at", "sport", "kind", "stat", "game", "contract", "ticker", "side", "price", "model_prob",
        "ev_taker", "close_time", "model_cal", "ev_cal"]


def log_edges(edges: pd.DataFrame, logged_at, min_ev: float = 0.02, liquid_only: bool = True,
              min_volume: float = 25, path: Path | None = None) -> int:
    """Logs contracts the RAW model flags (EV >= min_ev). Logging on the raw model — not the calibrated one —
    keeps collecting the disagreements the calibration needs to learn whether the model has an edge."""
    path = path or EDGES_PATH
    if edges is None or edges.empty:
        return 0
    e = edges.copy()
    if "model_raw" in e.columns:            # scored with calibration
        e["model_cal"], e["ev_cal"] = e["model_prob"], e["ev_taker"]
        e["model_prob"], e["ev_taker"] = e["model_raw"], e["ev_raw"]
    e = e[e["ev_taker"] >= min_ev]
    if liquid_only and "liquid" in e.columns:
        e = e[e["liquid"]]
    if "suspect" in e.columns:
        e = e[~e["suspect"]]
    if "volume" in e.columns:
        e = e[e["volume"].fillna(0) >= min_volume]
    if e.empty:
        return 0
    e["logged_at"] = pd.Timestamp(logged_at)
    for c in COLS:
        if c not in e.columns:
            e[c] = np.nan
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        header = list(pd.read_csv(path, nrows=0).columns)
        if header != COLS:                  # older file without the calibration columns: migrate once
            old = pd.read_csv(path, dtype={"ticker": str})
            for c in COLS:
                if c not in old.columns:
                    old[c] = np.nan
            old[COLS].to_csv(path, index=False)
    e[COLS].to_csv(path, mode="a", header=not path.exists(), index=False)
    return len(e)


def _load(path: Path, cols: list | None = None) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=cols or [])
    return pd.read_csv(path, dtype={"ticker": str})


def grade(now=None, diag: Diagnostics | None = None, edges_path: Path | None = None,
          results_path: Path | None = None, max_events: int = 2500) -> int:
    """Look up results for logged contracts whose games are over — one request per GAME/event
    (all ladder rungs at once) instead of one per contract."""
    edges_path, results_path = edges_path or EDGES_PATH, results_path or RESULTS_PATH
    log = _load(edges_path, COLS)
    if log.empty:
        return 0
    done = _load(results_path)
    done_t = set(done["ticker"]) if not done.empty else set()
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    pending = log[~log["ticker"].isin(done_t)][["ticker"]].drop_duplicates()
    if pending.empty:
        return 0
    pending["event"] = pending["ticker"].map(event_of)
    # game date comes from the ticker; Kalshi's official close time can be weeks after the game
    gdate = pending["event"].map(lambda e: parse_event(e)[0])
    over = gdate.isna() | (pd.to_datetime(gdate).dt.tz_localize("UTC") + pd.Timedelta(days=1) <= now)
    pending = pending[over.values]
    want = set(pending["ticker"])
    rows = []
    for ev in pending["event"].drop_duplicates().head(max_events):
        mkts = fetch_event_markets(ev, diag)
        if not mkts:                        # fall back to per-contract lookups for this event
            mkts = [m for t in pending.loc[pending["event"] == ev, "ticker"] if (m := fetch_market(t, diag))]
        for m in mkts:
            t = m.get("ticker")
            res = str(m.get("result", "")).lower()
            if t in want and res in ("yes", "no"):
                last = pd.to_numeric(m.get("last_price_dollars"), errors="coerce")
                rows.append({"ticker": t, "result": res, "close_price": last})
    if rows:
        new = pd.DataFrame(rows)
        out = pd.concat([done, new], ignore_index=True).drop_duplicates("ticker", keep="last") if not done.empty else new
        results_path.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(results_path, index=False)
    return len(rows)


def graded(edges_path: Path | None = None, results_path: Path | None = None) -> pd.DataFrame:
    log = _load(edges_path or EDGES_PATH, COLS)
    res = _load(results_path or RESULTS_PATH)
    if log.empty or res.empty:
        return pd.DataFrame()
    log["logged_at"] = pd.to_datetime(log["logged_at"], utc=True, errors="coerce", format="mixed")
    first = log.sort_values("logged_at").drop_duplicates(["ticker", "side"], keep="first")   # what you'd have bought
    g = first.merge(res, on="ticker")
    if g.empty:
        return g
    g["won"] = ((g["side"] == "YES") & (g["result"] == "yes")) | ((g["side"] == "NO") & (g["result"] == "no"))
    g["fee"] = taker_fee(g["price"])
    g["profit"] = np.where(g["won"], 1.0 - g["price"], -g["price"]) - g["fee"]      # per contract, after fees
    side_close = np.where(g["side"] == "YES", g["close_price"], 1 - g["close_price"])
    g["clv"] = np.where(pd.notna(g["close_price"]) & (g["close_price"] > 0), side_close - g["price"], np.nan)
    return g


def summary(g: pd.DataFrame, calibrated_only: bool = False, min_ev: float = 0.02) -> dict:
    """calibrated_only: only contracts the CALIBRATED model would also have flagged."""
    if g is None or g.empty:
        return {}
    if calibrated_only:
        if "ev_cal" not in g.columns:
            return {}
        g = g[pd.to_numeric(g["ev_cal"], errors="coerce") >= min_ev]
        if g.empty:
            return {"contracts": 0}
    staked = float((g["price"] + g["fee"]).sum())
    return {
        "contracts": int(len(g)), "win_rate": float(g["won"].mean()),
        "avg_price": float(g["price"].mean()), "avg_model_prob": float(g["model_prob"].mean()),
        "profit_per_contract": float(g["profit"].mean()), "total_profit": float(g["profit"].sum()),
        "roi": float(g["profit"].sum() / staked) if staked else np.nan,
        "avg_clv": float(g["clv"].mean()) if g["clv"].notna().any() else np.nan,
    }
