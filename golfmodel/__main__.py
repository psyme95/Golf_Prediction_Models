"""Golf prediction pipeline CLI.

  python -m golfmodel preprocess  [--kind historical|weekly]
  python -m golfmodel train       [--trials N] [--window rolling|expanding]
  python -m golfmodel predict
  python -m golfmodel season      [--year Y] [--no-grid]
  python -m golfmodel walkforward [--trials N] [--window rolling|expanding]
                                  [--model ensemble|bayes] [--tag NAME] ...
  python -m golfmodel baselines   [--market Top20|all] [--tag NAME]
                                  [--prices raw|archive] [--random N]
  python -m golfmodel paper       --date dd-mm-yyyy

All commands except paper take --tour PGA|Euro (default: both).
Run `python -m golfmodel <command> -h` for the full options.
"""

import argparse
import subprocess
import sys
from datetime import datetime

import pandas as pd

from .config import (ANCHORS, COMMISSION, LOGS_DIR, MARKETS, OPTUNA_TRIALS, PAPER_DIR,
                     RANDOM_SEED, TOURS, WINDOWS)

# Consoles on legacy code pages (cp1252) can't encode characters like '→';
# degrade them to '?' instead of crashing with UnicodeEncodeError.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(errors="replace")

WF_DEFAULT_TRIALS = 30   # walk-forward default (vs production trials for train)


def _tours(args) -> list[str]:
    return [args.tour] if args.tour else list(TOURS)


def cmd_preprocess(args):
    from .data import preprocess
    kinds = [args.kind] if args.kind else ["historical", "weekly"]
    for tour in _tours(args):
        for kind in kinds:
            preprocess(tour, kind)


def cmd_train(args):
    from .modeling import train_tour
    for tour in _tours(args):
        train_tour(tour, n_trials=args.trials, labels=args.labels,
                   features=args.features, objective=args.objective,
                   window=args.window)


def cmd_predict(args):
    from .modeling import predict_weekly
    for tour in _tours(args):
        predict_weekly(tour)


def cmd_season(args):
    from .backtest import run_static
    for tour in _tours(args):
        run_static(tour, args.year, no_grid=args.no_grid)


def cmd_walkforward(args):
    if args.parallel and not args.tour:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        procs = {}
        for tour in TOURS:
            cmd = [sys.executable, "-u", "-m", "golfmodel", "walkforward", "--tour", tour,
                   "--trials", str(args.trials),
                   "--labels", args.labels,
                   "--features", args.features,
                   "--objective", args.objective,
                   "--window", args.window,
                   "--anchor", args.anchor,
                   "--model", args.model,
                   "--prior", args.prior,
                   "--seed", str(args.seed)]       # -u: unbuffered → logs stream live
            if args.start_year:    cmd += ["--start-year", str(args.start_year)]
            if args.min_test_year: cmd += ["--min-test-year", str(args.min_test_year)]
            if args.max_test_year: cmd += ["--max-test-year", str(args.max_test_year)]
            if args.force_retrain: cmd += ["--force-retrain"]
            if args.tag:           cmd += ["--tag", args.tag]
            log_path = LOGS_DIR / f"{tour}_walkforward_{args.model}.log"
            log = log_path.open("w", encoding="utf-8")
            procs[tour] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log)
            print(f"Launched {tour} → {log_path}")
        failed = False
        for tour, (proc, log) in procs.items():
            proc.wait()
            log.close()
            status = "OK" if proc.returncode == 0 else f"FAILED ({proc.returncode})"
            print(f"{tour}: {status}")
            failed |= proc.returncode != 0
        sys.exit(1 if failed else 0)

    if args.model == "bayes":
        from .backtest import run_bayes_walkforward
        for tour in _tours(args):
            run_bayes_walkforward(tour, prior=args.prior,
                                  start_year=args.start_year,
                                  min_test_year=args.min_test_year,
                                  max_test_year=args.max_test_year,
                                  tag=args.tag, seed=args.seed,
                                  window=args.window)
        return

    from .backtest import run_walkforward
    for tour in _tours(args):
        run_walkforward(tour, n_trials=args.trials, start_year=args.start_year,
                        min_test_year=args.min_test_year,
                        max_test_year=args.max_test_year,
                        force_retrain=args.force_retrain, tag=args.tag,
                        labels=args.labels, features=args.features,
                        objective=args.objective, window=args.window,
                        anchor=args.anchor)


def cmd_baselines(args):
    from .baselines import run
    markets = list(MARKETS) if args.market == "all" else [args.market]
    run(_tours(args), markets, tag=args.tag, prices=args.prices,
        n_random=args.random, commission=args.commission)


def cmd_paper(args):
    """Summarise a paper-testing workbook. BACK/LAY profit totals live in the
    header row next to a 'Profit:' label, located by label, not position."""
    markets = {"Winner": ("Winner_Market", 1000), "Top 5": ("Top5_Market", 200),
               "Top 10": ("Top10_Market", 100), "Top 20": ("Top20_Market", 50)}
    for tour in TOURS:
        path = PAPER_DIR / f"{tour}_{args.date}.xlsx"
        if not path.exists():
            print(f"{tour}: no file for {args.date} ({path.name})")
            continue

        rows = []
        for market, (sheet, max_liability) in markets.items():
            df = pd.read_excel(path, sheet_name=sheet)

            header = list(df.columns)
            try:
                i = header.index("Profit:")
                back_profit = header[header.index("BACK", i) + 1]
                lay_profit  = header[header.index("LAY", i) + 1]
            except ValueError:
                print(f"  {tour}/{market}: no 'Profit:' block in header, skipped")
                continue

            fixed_stake = round(max_liability / df["Normalised_Model_Odds"].max(), 2)
            lay = df[df["Bet"] == "LAY"]
            unit_profit = (lay["Profit"] / lay["Stake"]).sum()
            rows.append({
                "Market": market,
                "Back Profit": back_profit,
                "FL Lay Profit": lay_profit,
                "£1 Stake Profit": round(unit_profit, 2),
                "FS Lay Profit": round(unit_profit * fixed_stake, 2),
            })

        summary = pd.DataFrame(rows)
        totals = summary.select_dtypes("number").sum().rename("Total")
        summary = pd.concat([summary, totals.to_frame().T.assign(Market="Total")],
                            ignore_index=True)
        print(f"\n{tour}")
        print(summary.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(prog="golfmodel", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def add(name, fn, **extra_args):
        p = sub.add_parser(name)
        p.add_argument("--tour", choices=list(TOURS), default=None)
        for flag, kwargs in extra_args.items():
            p.add_argument(flag, **kwargs)
        p.set_defaults(fn=fn)
        return p

    add("preprocess", cmd_preprocess, **{
        "--kind": dict(choices=["historical", "weekly"], default=None,
                       help="process only this file kind (default: both)"),
    })
    labels_arg = dict(choices=["naive", "frac"], default="naive",
                      help="naive = binary posn<=k (lay baseline, default); "
                           "frac = dead-heat-adjusted settled fraction")
    objective_arg = dict(choices=["logloss", "shortprice"], default="logloss",
                         help="logloss = plain calibration (lay baseline, default); "
                              "shortprice = tilt the objective toward backable prices")
    features_arg = dict(choices=["base", "form", "cross", "odds"], default="base",
                        help="base = skill/course-fit only (lay baseline, default); "
                             "form = + field z-scores of the form ratings; "
                             "cross = + de-vigged cross-market prices; "
                             "odds = cross-market prices ONLY (ablation arm)")
    window_arg = dict(choices=WINDOWS, default="rolling",
                      help="rolling = last TRAINING_YEARS years (default); "
                           "expanding = every year from the start of the data")
    add("train", cmd_train, **{"--trials": dict(type=int, default=OPTUNA_TRIALS),
                               "--window": window_arg,
                               "--labels": labels_arg,
                               "--features": features_arg,
                               "--objective": objective_arg})
    add("predict", cmd_predict)
    add("season", cmd_season, **{
        "--year": dict(type=int, default=datetime.now().year),
        "--no-grid": dict(action="store_true"),
    })
    add("walkforward", cmd_walkforward, **{
        "--trials": dict(type=int, default=WF_DEFAULT_TRIALS),
        "--start-year": dict(type=int, default=None),
        "--min-test-year": dict(type=int, default=None),
        "--max-test-year": dict(type=int, default=None,
                                help="stop the walk early; exports cached windows"),
        "--force-retrain": dict(action="store_true"),
        "--window": window_arg,
        "--parallel": dict(action="store_true"),
        "--tag": dict(default=None, help="segregate cache/output for A/B runs"),
        "--labels": labels_arg,
        "--features": features_arg,
        "--objective": objective_arg,
        "--anchor": dict(choices=ANCHORS, default="book",
                         help="book = raw-file odds as the meta-model's market input (default); "
                              "exchange = Betfair archive price before the off; "
                              "none = no market input"),
        "--model": dict(choices=["ensemble", "bayes"], default="ensemble",
                        help="ensemble = per-market classifier stacks (default); "
                             "bayes = posterior-predictive field simulation, all "
                             "four markets off one coherent finishing order"),
        "--seed": dict(type=int, default=RANDOM_SEED,
                       help="bayes only: Monte-Carlo seed, for seed-stability checks"),
        "--prior": dict(choices=["features", "market"], default="features",
                        help="bayes only. features = skill/course-fit, market-blind "
                             "(default); market = + de-vigged cross-market prices"),
    })
    add("baselines", cmd_baselines, **{
        "--market": dict(choices=list(MARKETS) + ["all"], default="Top20"),
        "--tag": dict(default=None, help="the walk-forward run to score (its --tag)"),
        "--prices": dict(choices=["raw", "archive"], default="raw",
                         help="raw = the raw files' lay quotes (default); "
                              "archive = Betfair archive last trade + 1 tick"),
        "--random": dict(type=int, default=1000, help="matched-random draws"),
        "--commission": dict(type=float, default=COMMISSION),
    })
    p_paper = sub.add_parser("paper")
    p_paper.add_argument("--date", required=True, help="dd-mm-yyyy")
    p_paper.set_defaults(fn=cmd_paper)

    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
