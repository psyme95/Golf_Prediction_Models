"""AWS Lambda entry point (template.yaml). S3 is the bots' disk.

Every run copies the bots' state from S3 into /tmp/golf (GOLF_ROOT), runs both
paper-trading bots, and writes back the files that changed. A run triggered by
uploading Input/This_Week_<TOUR>[_2].csv first preprocesses and predicts that tour
and loads the model odds into the lay bot, as analysis/start_week.py does locally.
The Betfair login and the Tour-Tips key come from the SSM parameters /golf/* (README).
"""
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

import boto3

BUCKET = os.environ["BUCKET"]
ROOT = Path(os.environ["GOLF_ROOT"])
CODE = Path(__file__).resolve().parent
STATE = ["Output/PaperTrades/", "Output/LayTrades/"]
WEEKLY = "Input/This_Week_"
SECRETS = ["BETFAIR_APP_KEY", "BETFAIR_USER", "BETFAIR_PASS", "TOURTIPS_API_KEY"]   # Tour-Tips: settlement fallback

s3 = boto3.client("s3")
for p in boto3.client("ssm").get_parameters(Names=[f"/golf/{k}" for k in SECRETS],
                                            WithDecryption=True)["Parameters"]:
    os.environ[p["Name"].removeprefix("/golf/")] = p["Value"]   # the bots' subprocesses inherit it
seen = {}   # S3 key -> md5 when downloaded, so unchanged files aren't uploaded again


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def download(prefix: str):
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=prefix):
        for obj in page.get("Contents", []):
            path = ROOT / obj["Key"]
            path.parent.mkdir(parents=True, exist_ok=True)
            s3.download_file(BUCKET, obj["Key"], str(path))
            seen[obj["Key"]] = md5(path)


def upload(prefix: str):
    for path in (ROOT / prefix).rglob("*"):
        key = path.relative_to(ROOT).as_posix()
        if path.is_file() and seen.get(key) != md5(path):
            print("upload", key, flush=True)
            s3.upload_file(str(path), BUCKET, key)


def run(*args) -> bool:
    print(">", *args, flush=True)
    return subprocess.run([sys.executable, *args], cwd=CODE).returncode == 0


def handler(event, context):
    shutil.rmtree(ROOT, ignore_errors=True)   # warm containers keep /tmp; S3 is the truth
    seen.clear()
    for prefix in STATE:
        download(prefix)
    if "Output/PaperTrades/paper_trades.csv" not in seen:
        raise RuntimeError(f"No bot state in s3://{BUCKET}/Output/: copy it in first (README).")

    ok = True
    # Only an S3 upload event carries a dict detail; the scheduler sends detail "{}" (a string)
    detail = event.get("detail") if isinstance(event, dict) else None
    key = detail.get("object", {}).get("key", "") if isinstance(detail, dict) else ""
    if key.startswith(WEEKLY):
        name = key.removeprefix(WEEKLY).removesuffix(".csv")   # Euro, or Euro_2 for a second event that week
        tour = name.split("_")[0]
        path = ROOT / "Input" / f"This_Week_{tour}.csv"         # the only name golfmodel reads
        path.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(BUCKET, key, str(path))
        download(f"Output/Models/{tour}_Trained_Models_")
        ok = (run("-m", "golfmodel", "preprocess", "--kind", "weekly", "--tour", tour)
              and run("-m", "golfmodel", "predict", "--tour", tour))
        preds = list((ROOT / "Output" / "Predictions").glob(f"{tour}_Predictions_*.xlsx"))
        if name != tour:   # Euro_2_Predictions_...: keeps the first event's workbook and model odds
            preds = [p.rename(p.with_name(name + p.name.removeprefix(tour))) for p in preds]
        ok = ok and len(preds) == 1 and run("analysis/lay_trader.py", "load", str(preds[0]))

    ok &= run("analysis/paper_trader.py", "bot", "--once")
    ok &= run("analysis/lay_trader.py", "bot")
    for prefix in STATE + ["Output/Predictions/"]:
        upload(prefix)
    if not ok:
        raise RuntimeError("A step failed: see the log above.")
