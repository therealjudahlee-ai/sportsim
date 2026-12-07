import numpy as np
import pandas as pd

from engine import calibrate

rng = np.random.default_rng(0)


def _sig(z):
    return 1 / (1 + np.exp(-z))


def _synthetic(n, model_info: bool, kind="prop", sport="nba", stat="PTS"):
    """truth -> market price is noisy truth; model either has independent info or is overconfident noise."""
    z = rng.normal(0, 1.2, n)
    truth = _sig(z)
    price = _sig(z + rng.normal(0, 0.5, n))
    if model_info:
        model = _sig(z + rng.normal(0, 0.5, n))                    # independent, useful view
    else:
        model = _sig(1.6 * np.log(price / (1 - price)) + rng.normal(0, 0.8, n))   # overconfident noise
    won = rng.random(n) < truth
    return pd.DataFrame({"sport": sport, "kind": kind, "stat": stat, "price": np.clip(price, .02, .98),
                         "model_prob": np.clip(model, .02, .98), "won": won,
                         "logged_at": pd.date_range("2026-11-01", periods=n, freq="min", tz="UTC")})


def test_learns_to_trust_useful_model_and_ignore_noise():
    good = _synthetic(3000, True, stat="PTS")
    bad = _synthetic(3000, False, stat="REB")
    cal = calibrate.fit(pd.concat([good, bad]))
    g_good = calibrate.lookup("nba", "prop", "PTS", cal)
    g_bad = calibrate.lookup("nba", "prop", "REB", cal)
    assert g_good["c"] > 0.3 and g_good["proven"]
    assert g_bad["c"] < 0.1 and not g_bad["proven"]


def test_fallback_levels_and_default():
    cal = calibrate.fit(_synthetic(400, True, kind="spread", sport="ncaab", stat=None))
    assert calibrate.lookup("ncaab", "spread", None, cal)["group"].startswith("2:ncaab|spread") or \
        calibrate.lookup("ncaab", "spread", None, cal)["group"].startswith("3:")
    assert calibrate.lookup("nfl", "total", None, cal)["group"] == "0:*"          # falls back to the global fit
    assert calibrate.lookup("nfl", "total", None, {"groups": {}})["group"] == "default"
    p, _ = calibrate.apply("nfl", "total", None, 0.5, 0.9, calibrate.RAW)
    assert abs(float(p) - 0.9) < 1e-9


def test_small_groups_stay_near_market():
    tiny = _synthetic(160, False, stat="STL")
    w = calibrate._fit_group(tiny["price"], tiny["model_prob"], tiny["won"])
    assert abs(w[2]) < 0.4                                                     # shrinkage toward "trust market"


def test_save_load_roundtrip(tmp_path):
    cal = calibrate.fit(_synthetic(500, True))
    calibrate.save(cal, tmp_path / "c.json")
    calibrate.reset_cache()
    back = calibrate.load(tmp_path / "c.json")
    assert back["groups"].keys() == cal["groups"].keys()
    assert not calibrate.table(back).empty
