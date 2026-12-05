"""Baselines: settlement, scoring, normalisation and the matched-random control.

Run from the repo root:  python -m tests.test_baselines
Uses synthetic data, no input files required. Takes a few seconds.
"""

import numpy as np
import pandas as pd

from golfmodel.backtest import apply_strategies
from golfmodel.baselines import (RANDOM_BANDS, below_cap, compare, event_table,
                                 matched_random, paired_bootstrap, random_picks,
                                 same_total_as_ensemble, score, self_check, settle,
                                 tick_size)
from golfmodel.config import LAY_ODDS_COLS

rng = np.random.default_rng(3)


def logit(p):
    return np.log(p / (1 - p))


def expit(z):
    return 1 / (1 + np.exp(-z))


def synthetic_year(year: int, first_event: int, n_events: int = 25, field: int = 80,
                   model_skill: float = 1.0) -> pd.DataFrame:
    """Workbook-like Top 20 rows for one test year.

    Finishing order comes from skill plus noise, scored in whole shots so ties
    straddle the cut. The lay price and the bookmaker price are the true
    probability with independent errors; the model sees `model_skill` of the
    truth and otherwise copies the lay price's error.
    """
    rows = []
    for e in range(first_event, first_event + n_events):
        skill = rng.normal(0, 1, field)
        sims = np.round(-skill + rng.normal(0, 2.5, (400, field)))
        p_true = ((sims[:, None, :] < sims[:, :, None]).sum(2) + 1 <= 20).mean(0)
        p_true = np.clip(p_true, 0.005, 0.99)

        score = np.round(-skill + rng.normal(0, 2.5, field))
        posn = (score[None, :] < score[:, None]).sum(1) + 1          # golf ties
        lay_err = rng.normal(0, 0.4, field)
        p_lay = expit(logit(p_true) + lay_err)
        p_book = expit(logit(p_true) + rng.normal(0, 0.4, field))
        p_model = expit(logit(p_true) + (1 - model_skill) * lay_err + rng.normal(0, 0.1, field))
        p_model = p_model / p_model.sum() * 20

        rows.append(pd.DataFrame({
            "EventID": e, "eventID": e, "playerID": np.arange(field),
            "Date": pd.Timestamp(f"{year}-03-01") + pd.Timedelta(days=7 * (e - first_event)),
            "Test_Year": year, "Market": "Top20", "posn": posn.astype(float),
            "top_20": (posn <= 20).astype(int),
            "Lay_top20": np.round(1 / p_lay, 2),
            "Top20_odds": np.round(0.95 / p_book, 2),
            "rating_field_zscore": (skill - skill.mean()) / skill.std() + rng.normal(0, 0.5, field),
            "Probability": p_model, "Normalised_Probability": p_model,
            "Normalised_Model_Odds": np.round(1 / p_model, 2),
        }))
    return pd.concat(rows, ignore_index=True)


def as_workbook(df: pd.DataFrame) -> pd.DataFrame:
    """Add the settlement columns exactly as the walk-forward writes them."""
    out = []
    for _, ev in df.groupby("EventID"):
        res = apply_strategies(ev.copy(), ev, "Top20", "Lay_top20", "top_20")
        out.append(res.assign(Actual=res["top_20"]))
    return pd.concat(out, ignore_index=True)


def prepared(df: pd.DataFrame) -> pd.DataFrame:
    """What baselines.prepare gives at raw prices, without the Excel files."""
    df = df.assign(Price=df[LAY_ODDS_COLS["Top20"]])
    return settle(df[df["Price"] > 1].reset_index(drop=True))


# ===== settlement =====

s = settle(pd.DataFrame({"Price": [4.0, 4.0, 4.0], "Actual": [1, 0, 1],
                         "DeadHeat_RF": [1.0, 1.0, 1 / 3]}))
assert np.allclose(s["PnL"], [-3.0, 1.0, 1 - 4 / 3]), s["PnL"].tolist()
assert np.allclose(s["Liability"], 3.0)
assert np.allclose(tick_size(np.array([2.0, 4.9, 49.0])), [0.02, 0.1, 2.0])
print("settle + tick size: OK")

# ===== event table: per-event commission, every event kept =====

ev_df = pd.DataFrame({"EventID": [1, 1, 2, 3], "Test_Year": 2024,
                      "PnL": [12.0, -2.0, -5.0, 1.0], "Liability": [3.0, 3.0, 4.0, 1.0],
                      "Price": 4.0, "Actual": 0})
bet = pd.Series([True, True, True, False])
ev = event_table(ev_df, bet, commission=0.03)
assert np.allclose(ev["PnL"], [10 * 0.97, -5.0, 0.0]), ev["PnL"].tolist()
assert ev.loc[3, "Bets"] == 0 and ev.loc[3, "Liability"] == 0      # unbet event kept
# A stake of 2 doubles P&L and liability, so return on liability is unchanged
assert np.isclose(score(ev_df, bet, stake=2.0)["RoL_%"], score(ev_df, bet)["RoL_%"])
print("event table + commission: OK")

# ===== against the pipeline's own settlement =====

train = pd.concat([synthetic_year(y, 100 * (y - 2018)) for y in (2020, 2021)], ignore_index=True)
test = pd.concat([synthetic_year(y, 100 * (y - 2018)) for y in (2022, 2023)], ignore_index=True)
df = prepared(as_workbook(test))
self_check(df, "Top20")            # raises if settle() disagrees with apply_strategies
print("self-check against apply_strategies: OK")

# ===== normalisation shared with the ensemble =====

prob = pd.Series(rng.uniform(0.01, 0.5, len(df)))
prob[::7] = np.nan                                  # a model that could not price everyone
scaled = same_total_as_ensemble(df, prob)
priced = prob.notna()
assert np.allclose(scaled[priced].groupby(df["EventID"]).sum(),
                   df.loc[priced, "Normalised_Probability"].groupby(df["EventID"]).sum())
print("same total as the ensemble: OK")

# ===== paired bootstrap =====

ens = (df["Normalised_Model_Odds"] > df["Price"]) & below_cap(df, "Top20")
same = paired_bootstrap(df, ens, ens, n=200)
assert all(v == 0 for v in same.values()), same
print("paired bootstrap (a strategy against itself is zero): OK")

# ===== matched random: same count in every event and odds band =====

pick = random_picks(df, ens, np.random.default_rng(0))
cells = [df["EventID"], np.digitize(df["Price"], RANDOM_BANDS)]
assert (pick.groupby(cells).sum() == ens.groupby(cells).sum()).all()
assert not (pick & ~below_cap(df, "Top20")).any()       # the cap carries over
print("matched random copies the ensemble's lays per event and band: OK")

# A model that knows the truth (and the prices don't) must beat random selection
draws = matched_random(df, ens, n=100)
assert (draws["Bets"] == ens.sum()).all()
assert (draws["RoL_%"] < score(df, ens)["RoL_%"]).mean() > 0.95
print("an informed model beats matched random: OK")

# ===== end to end =====

summary, by_year, draws = compare(df, train, "Top20", n_random=50)
assert list(summary["Strategy"][:4]) == ["Ensemble", "Lay all", "Market", "Simple model"]
assert summary["Bets"].iloc[:4].gt(0).all()
assert {"RoL_diff_lo", "RoL_diff_hi", "Random_beats_ensemble_%"} <= set(summary.columns)
assert list(by_year.columns) == [2022, 2023]
print("compare(): every baseline scored, with intervals and years: OK")

print("\nALL BASELINE TESTS PASSED")
