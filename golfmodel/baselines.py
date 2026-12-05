"""Baseline strategies: the yardsticks the ensemble's lay rule is measured against.

A lay rule can make money for reasons that have nothing to do with the model:
the exchange prices in the data may be generous to layers, or laying any player
in a given price range may pay. Each baseline removes one ingredient of the live
rule (lay where Normalised_Model_Odds exceeds the lay price, below the odds cap),
so the gap between it and the ensemble is what that ingredient adds.

    Lay all         no model: lay every player below the odds cap
    Market          the model replaced by the bookmaker price (the market's
                    odds_col), de-vigged within each event
    Simple model    logistic regression on two inputs, the bookmaker log-odds and
                    the rating's field z-score, refitted on the same training window
    Matched random  the ensemble's number of lays in each event and narrow odds
                    band, picked at random (N_RANDOM draws)

Every strategy is settled the same way: £1 lay stake, dead heats from
DeadHeat_RF, commission on each event's net P&L, and every event in the market
counted (zero P&L where a strategy places no bets), so Sharpe ratios compare like
for like.

Prices are either the raw files' lay quotes ("raw") or the Betfair archive's last
traded price before the off plus one tick ("archive"). Section 3b of
docs/backtest_results.md explains why the second is the realistic test.

Reading the output: Ensemble_RoL_gain is the ensemble's return on liability
minus the baseline's, in percentage points. For the three fixed baselines its
95% interval (RoL_diff_lo, RoL_diff_hi) comes from a paired bootstrap over
events. For matched random it is the spread across the random draws, and
Random_beats_ensemble_% is the share of draws that did at least as well as the
ensemble: a one-sided p-value for "the model picks better lays than chance".

Run from the repo root:
    python -m golfmodel baselines [--tour PGA] [--market Top20|all] [--tag NAME]
                                  [--prices raw|archive] [--random N]
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from .backtest import net_of_commission
from .config import (BACKTESTS_DIR, COMMISSION, EXCHANGE_ODDS_COLS, LAY_FIXED_STAKE,
                     LAY_ODDS_COLS, MARKETS, RANDOM_SEED, TRAINING_YEARS)
from .modeling import market_logit

# The live rule's odds cap (golf-paper-trader lay_trader.py); other markets are uncapped.
ODDS_CAPS = {"Top20": 50.0}

N_RANDOM = 1000   # matched-random draws
N_BOOT   = 2000   # paired bootstrap resamples over events

# Matched-random odds bands. Narrow enough that a random pick in a band carries
# about the same liability as the model's pick, whose price it stands in for.
RANDOM_BANDS = [1.5, 2, 2.5, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 30, 40, 50,
                70, 100, 150, 200, 300, 500]

# Betfair price ladder: (exclusive upper bound, tick size).
LADDER = [(2, .01), (3, .02), (4, .05), (6, .1), (10, .2),
          (20, .5), (30, 1), (50, 2), (100, 5), (1000, 10)]


def tick_size(prices: np.ndarray) -> np.ndarray:
    bounds = np.array([b for b, _ in LADDER])
    ticks  = np.array([t for _, t in LADDER])
    return ticks[np.clip(np.searchsorted(bounds, prices, side="right"), 0, len(ticks) - 1)]


# ===== DATA =====

def wf_path(tour: str, tag: str | None = None):
    name = (f"{tour}_WalkForward_Backtest_{tag}.xlsx" if tag
            else f"{tour}_WalkForward_Backtest.xlsx")
    return BACKTESTS_DIR / name


def load_predictions(tour: str, tag: str | None = None) -> pd.DataFrame:
    """Every market's out-of-sample predictions from a walk-forward workbook."""
    return pd.read_excel(wf_path(tour, tag), sheet_name="All_Predictions")


def join_book_inputs(df: pd.DataFrame, hist: pd.DataFrame, market: str) -> pd.DataFrame:
    """Add the bookmaker odds and rating z-score from the processed historical file,
    which the workbook does not keep."""
    cols = [MARKETS[market]["odds_col"], "rating_field_zscore"]
    right = (hist[["eventID", "playerID"] + cols]
             .drop_duplicates(["eventID", "playerID"])
             .rename(columns={"eventID": "EventID"}))
    right[cols] = right[cols].apply(pd.to_numeric, errors="coerce")
    df = df.drop(columns=[c for c in cols if c in df.columns])
    return df.merge(right, on=["EventID", "playerID"], how="left")


def archive_prices(df: pd.DataFrame, market: str) -> pd.DataFrame:
    """Price = the Betfair archive's last trade before the off, plus one tick.
    Rows the archive did not price are dropped."""
    from .data import join_exchange_prices
    df = join_exchange_prices(df.assign(Date=pd.to_datetime(df["Date"])))
    df = df[df[EXCHANGE_ODDS_COLS[market]].notna()].reset_index(drop=True)
    last = df[EXCHANGE_ODDS_COLS[market]].to_numpy(dtype=float)
    df["Price"] = last + tick_size(last)
    return df


def settle(df: pd.DataFrame) -> pd.DataFrame:
    """P&L and liability of a £1 lay at Price, gross of commission.

    The layer wins the £1 stake if the player misses the places, and otherwise
    loses RF x Price - 1, where RF < 1 only when a dead heat straddles the cut
    (RF = 1 gives the usual loss of Price - 1).
    """
    df = df.copy()
    placed = df["Actual"] == 1
    df["PnL"] = np.where(placed, 1 - df["DeadHeat_RF"] * df["Price"], 1.0)
    df["Liability"] = df["Price"] - 1
    return df


def prepare(preds: pd.DataFrame, hist: pd.DataFrame, market: str,
            prices: str = "raw") -> pd.DataFrame:
    """One market's rows, priced and settled, with the inputs the baselines need."""
    df = preds[preds["Market"] == market].reset_index(drop=True)
    df = join_book_inputs(df, hist, market)
    if prices == "archive":
        df = archive_prices(df, market)
    else:
        df["Price"] = df[LAY_ODDS_COLS[market]]
    df = df[df["Price"] > 1].reset_index(drop=True)      # no price, no bet
    return settle(df)


# ===== SCORING =====

def event_table(df: pd.DataFrame, bet: pd.Series, stake=1.0,
                commission: float = COMMISSION) -> pd.DataFrame:
    """Net P&L, liability and number of bets per event for the rows in `bet`.

    stake is the £ lay stake per row (a number or a Series). Every event in df
    is kept, with zeros where nothing was bet, and commission is charged on each
    event's net, as Betfair charges it per market.
    """
    on = bet.astype(float) * stake
    rows = pd.DataFrame({"EventID": df["EventID"], "Year": df["Test_Year"],
                         "PnL": df["PnL"] * on, "Liability": df["Liability"] * on,
                         "Bets": bet.astype(int)})
    ev = rows.groupby("EventID").agg(Year=("Year", "first"), PnL=("PnL", "sum"),
                                     Liability=("Liability", "sum"), Bets=("Bets", "sum"))
    ev["PnL"] = net_of_commission(ev["PnL"].to_numpy(), commission)
    return ev


def score(df: pd.DataFrame, bet: pd.Series, stake=1.0,
          commission: float = COMMISSION) -> dict:
    """The headline measures of docs/backtest_results.md Table 4, for one strategy."""
    ev = event_table(df, bet, stake, commission)
    by_year = ev.groupby("Year")["PnL"].sum()
    pnl, liability, sd = ev["PnL"].sum(), ev["Liability"].sum(), ev["PnL"].std()
    return {
        "Bets":                int(bet.sum()),
        "Bets_per_event":      round(ev["Bets"].mean(), 1),
        "Avg_odds":            round(df.loc[bet, "Price"].mean(), 2),
        "Loss_rate_%":         round(100 * df.loc[bet, "Actual"].mean(), 1),
        "PnL_per_event":       round(ev["PnL"].mean(), 2),
        "Liability_per_event": round(ev["Liability"].mean(), 1),
        "RoL_%":               round(100 * pnl / liability, 2) if liability > 0 else np.nan,
        "Sharpe":              round(ev["PnL"].mean() / sd, 3) if sd > 0 else np.nan,
        "Worst_event":         round(ev["PnL"].min(), 2),
        "Years_profitable":    f"{int((by_year > 0).sum())}/{len(by_year)}",
    }


def rol_by_year(df: pd.DataFrame, bet: pd.Series, stake=1.0,
                commission: float = COMMISSION) -> pd.Series:
    """Return on liability (%) in each test year."""
    year = event_table(df, bet, stake, commission).groupby("Year")[["PnL", "Liability"]].sum()
    return (100 * year["PnL"] / year["Liability"]).round(2)


def paired_bootstrap(df: pd.DataFrame, bet_a: pd.Series, bet_b: pd.Series,
                     n: int = N_BOOT, seed: int = RANDOM_SEED,
                     commission: float = COMMISSION) -> dict:
    """95% intervals for RoL(a) - RoL(b) and Sharpe(a) - Sharpe(b).

    Events are resampled with replacement and both strategies are scored on the
    same resample, so the variation the two share (a freak event that hurts
    every lay strategy) cancels out of the difference.
    """
    a = event_table(df, bet_a, commission=commission)
    b = event_table(df, bet_b, commission=commission)
    idx = np.random.default_rng(seed).integers(0, len(a), size=(n, len(a)))

    def rol(ev):
        return 100 * ev["PnL"].to_numpy()[idx].sum(1) / ev["Liability"].to_numpy()[idx].sum(1)

    def sharpe(ev):
        x = ev["PnL"].to_numpy()[idx]
        return x.mean(1) / x.std(1, ddof=1)

    with np.errstate(divide="ignore", invalid="ignore"):
        d_rol, d_sharpe = rol(a) - rol(b), sharpe(a) - sharpe(b)
    lo_r, hi_r = np.nanpercentile(d_rol, [2.5, 97.5])
    lo_s, hi_s = np.nanpercentile(d_sharpe, [2.5, 97.5])
    return {"RoL_diff_lo": round(lo_r, 2), "RoL_diff_hi": round(hi_r, 2),
            "Sharpe_diff_lo": round(lo_s, 3), "Sharpe_diff_hi": round(hi_s, 3)}


# ===== STRATEGIES =====

def below_cap(df: pd.DataFrame, market: str) -> pd.Series:
    return df["Price"] < ODDS_CAPS.get(market, np.inf)


def lay_rule(df: pd.DataFrame, model_odds: pd.Series, market: str) -> pd.Series:
    """The live rule's shape: lay where the model's odds exceed the price, below the cap."""
    return (model_odds > df["Price"]) & below_cap(df, market)


def same_total_as_ensemble(df: pd.DataFrame, prob: pd.Series) -> pd.Series:
    """Rescale prob within each event to the ensemble's total Normalised_Probability
    over the same rows, so every model shares the ensemble's normalisation (places
    paid, times the share of the market held by the players it priced)."""
    target = df["Normalised_Probability"].where(prob.notna())
    by_event = df["EventID"]
    return prob / prob.groupby(by_event).transform("sum") * target.groupby(by_event).transform("sum")


def market_probability(df: pd.DataFrame, market: str) -> pd.Series:
    """The bookmaker price as a probability, de-vigged within each event."""
    odds = df[MARKETS[market]["odds_col"]]
    return same_total_as_ensemble(df, 1 / odds.where(odds > 1))


def _simple_inputs(d: pd.DataFrame, odds_col: str) -> np.ndarray:
    return np.column_stack([market_logit(d[odds_col].to_numpy(dtype=float)),
                            d["rating_field_zscore"].to_numpy(dtype=float)])


def simple_model_probability(df: pd.DataFrame, hist: pd.DataFrame, market: str,
                             window: str = "rolling") -> pd.Series:
    """A two-input version of the meta-model: logistic regression of the binary
    target on the bookmaker log-odds and the rating's field z-score.

    For each test year it is fitted on the same training years as the ensemble
    (the TRAINING_YEARS before it, or every earlier year with window="expanding"),
    then rescaled like the ensemble.
    """
    odds_col, target = MARKETS[market]["odds_col"], MARKETS[market]["target_col"]
    hist = hist.copy()
    for col in ["posn", odds_col, "rating_field_zscore"]:
        hist[col] = pd.to_numeric(hist[col], errors="coerce")
    usable = hist["posn"].notna() & hist[odds_col].gt(1) & hist["rating_field_zscore"].notna()
    hist = hist[usable]

    prob = pd.Series(np.nan, index=df.index)
    for year in sorted(df["Test_Year"].unique()):
        first = hist["Date"].dt.year.min() if window == "expanding" else year - TRAINING_YEARS
        train = hist[hist["Date"].dt.year.between(first, year - 1)]
        if train[target].nunique() < 2:
            continue
        fit = LogisticRegression(C=1.0, max_iter=2000).fit(
            _simple_inputs(train, odds_col), train[target].astype(int))
        test = ((df["Test_Year"] == year) & df[odds_col].gt(1)
                & df["rating_field_zscore"].notna())
        if test.any():
            prob[test] = fit.predict_proba(_simple_inputs(df[test], odds_col))[:, 1]
    return same_total_as_ensemble(df, prob)


def baseline_bets(df: pd.DataFrame, hist: pd.DataFrame, market: str,
                  window: str = "rolling") -> dict:
    """{strategy name: boolean Series of the rows it lays}. Ensemble first."""
    return {
        "Ensemble":     lay_rule(df, df["Normalised_Model_Odds"], market),
        "Lay all":      below_cap(df, market),
        "Market":       lay_rule(df, 1 / market_probability(df, market), market),
        "Simple model": lay_rule(df, 1 / simple_model_probability(df, hist, market, window),
                                 market),
    }


def random_picks(df: pd.DataFrame, bet: pd.Series, rng: np.random.Generator) -> pd.Series:
    """One random selection with `bet`'s number of lays in each event and odds band.

    The bands keep the picks to the prices `bet` used, so an odds cap carries
    over without being applied here (50 is a band edge).
    """
    cell = [df["EventID"].to_numpy(), np.digitize(df["Price"], RANDOM_BANDS)]
    wanted = bet.astype(int).groupby(cell).transform("sum")
    rank = pd.Series(rng.random(len(df)), index=df.index).groupby(cell).rank(method="first")
    return rank <= wanted


def matched_random(df: pd.DataFrame, bet: pd.Series, n: int = N_RANDOM,
                   seed: int = RANDOM_SEED, commission: float = COMMISSION) -> pd.DataFrame:
    """Scores of n random selections matched to `bet` (see random_picks).

    They share the strategy's events, prices and liability, so the only thing
    that differs is which players were picked: the model's skill at selection.
    """
    rng = np.random.default_rng(seed)
    return pd.DataFrame([score(df, random_picks(df, bet, rng), commission=commission)
                         for _ in range(n)])


# ===== REPORT =====

def self_check(df: pd.DataFrame, market: str) -> None:
    """At raw prices, the settlement here must reproduce the workbook's own
    fixed-stake lay P&L and lay flags (no cap)."""
    bet = df["Lay_Bet"].astype(bool)
    assert (df["Normalised_Model_Odds"] > df["Price"]).eq(bet).all(), \
        f"{market}: lay flags differ from the workbook's"
    ours = df.loc[bet, "PnL"] * LAY_FIXED_STAKE[market]
    diff = float((ours - df.loc[bet, "Lay_PnL_FixedStake"]).abs().max()) if bet.any() else 0.0
    assert diff < 0.01, f"{market}: P&L differs from the workbook's by up to {diff:.4f}"


def compare(df: pd.DataFrame, hist: pd.DataFrame, market: str, window: str = "rolling",
            n_random: int = N_RANDOM, commission: float = COMMISSION):
    """(summary rows, RoL by year, random draws) for one tour's market."""
    bets = baseline_bets(df, hist, market, window)
    ens = bets["Ensemble"]
    ens_score = score(df, ens, commission=commission)

    rows, years = [], {}
    for name, bet in bets.items():
        row = {"Strategy": name, **score(df, bet, commission=commission)}
        if name != "Ensemble":
            row["Ensemble_RoL_gain"] = round(ens_score["RoL_%"] - row["RoL_%"], 2)
            row.update(paired_bootstrap(df, ens, bet, commission=commission))
        rows.append(row)
        years[name] = rol_by_year(df, bet, commission=commission)

    draws = matched_random(df, ens, n_random, commission=commission)
    if len(draws):
        gain = ens_score["RoL_%"] - draws["RoL_%"]
        sharpe_gain = ens_score["Sharpe"] - draws["Sharpe"]
        rows.append({
            "Strategy": f"Matched random (median of {len(draws)})",
            **draws.drop(columns="Years_profitable").median().round(2).to_dict(),
            "Years_profitable": draws["Years_profitable"].mode().iloc[0],
            "Ensemble_RoL_gain": round(float(gain.median()), 2),
            "RoL_diff_lo": round(float(gain.quantile(0.025)), 2),
            "RoL_diff_hi": round(float(gain.quantile(0.975)), 2),
            "Sharpe_diff_lo": round(float(sharpe_gain.quantile(0.025)), 3),
            "Sharpe_diff_hi": round(float(sharpe_gain.quantile(0.975)), 3),
            "Random_beats_ensemble_%": round(100 * float((gain <= 0).mean()), 1),
        })
    return pd.DataFrame(rows), pd.DataFrame(years).T, draws


def run(tours: list[str], markets: list[str], tag: str | None = None, prices: str = "raw",
        n_random: int = N_RANDOM, commission: float = COMMISSION, track: bool = True):
    """Score the ensemble and every baseline for each tour and market, print the
    summary and write Output/Backtests/Baselines[_tag]_<prices>.xlsx."""
    from .data import load_processed_historical
    from .excel_out import write_workbook

    window = "expanding" if tag and "expanding" in tag else "rolling"
    summary, by_year, draws = [], [], []
    for tour in tours:
        if not wf_path(tour, tag).exists():
            print(f"  {tour}: no walk-forward workbook ({wf_path(tour, tag).name}), skipped")
            continue
        preds = load_predictions(tour, tag)
        hist = load_processed_historical(tour)
        for market in markets:
            df = prepare(preds, hist, market, prices)
            if df.empty:
                continue
            if prices == "raw":
                self_check(df, market)
            s, y, d = compare(df, hist, market, window, n_random, commission)
            key = {"Tour": tour, "Market": market}
            summary.append(s.assign(**key))
            by_year.append(y.rename_axis("Strategy").reset_index().assign(**key))
            draws.append(d.assign(**key))
            print(f"\n{tour} {market} ({prices} prices, cap "
                  f"{ODDS_CAPS.get(market, 'none')}, commission {commission:.0%})")
            print(s[["Strategy", "Bets_per_event", "Avg_odds", "RoL_%", "Sharpe",
                     "Years_profitable", "Ensemble_RoL_gain", "RoL_diff_lo",
                     "RoL_diff_hi", "Random_beats_ensemble_%"]].to_string(index=False))
            print("  RoL % by year:")
            print(y.to_string())

    if not summary:
        raise SystemExit("No walk-forward workbooks found.")
    lead = ["Tour", "Market", "Strategy"]
    summary = pd.concat(summary, ignore_index=True)
    summary = summary[lead + [c for c in summary.columns if c not in lead]]
    by_year = pd.concat(by_year, ignore_index=True)
    by_year = by_year[lead + [c for c in by_year.columns if c not in lead]]
    out = BACKTESTS_DIR / f"Baselines{f'_{tag}' if tag else ''}_{prices}.xlsx"
    write_workbook(out, {"Summary": summary, "RoL_by_Year": by_year,
                         "Random_Draws": pd.concat(draws, ignore_index=True)})
    print(f"\nWrote {out}")

    if track:
        from .tracking import log_table, tracked_run
        params = {"tours": tours, "markets": markets, "tag": tag, "prices": prices,
                  "n_random": n_random, "commission": commission}
        with tracked_run("screens", out.stem, params, {"workbook": str(out)}):
            log_table(summary, lead, ["RoL_%", "Sharpe", "Bets_per_event", "Ensemble_RoL_gain"])
    return summary
