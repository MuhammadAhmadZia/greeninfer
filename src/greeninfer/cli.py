"""Command line: greeninfer bench --model model.json --data rows.csv"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from .bench import DEFAULT_GRID_G_PER_KWH, benchmark
from .models import load_model


def _load_data(path: str, drop: list, max_rows: int):
    try:
        import pandas as pd
        df = pd.read_csv(path, nrows=max_rows)
        df = df.drop(columns=[c for c in drop if c in df.columns])
        return df.select_dtypes(include=["number", "bool"]).to_numpy(dtype=np.float32)
    except ImportError:
        with open(path) as f:
            header = f.readline().strip().split(",")
        keep = [i for i, c in enumerate(header) if c not in drop]
        data = np.genfromtxt(path, delimiter=",", skip_header=1, usecols=keep, max_rows=max_rows, dtype=np.float32)
        return data if data.ndim == 2 else data.reshape(-1, 1)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="greeninfer", description="Latency, energy, CO2 and cost per prediction for saved models.")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench", help="benchmark one or more saved models")
    b.add_argument("--model", action="append", required=True, help="path to a saved model (.json/.ubj xgboost, .txt lightgbm, .cbm catboost, .joblib/.pkl sklearn). Repeat to compare.")
    b.add_argument("--kind", default="auto", help="auto, xgboost, lightgbm, catboost, joblib, pickle")
    b.add_argument("--data", required=True, help="CSV with feature columns (numeric). Rows are sampled for each batch.")
    b.add_argument("--drop", default="", help="comma-separated columns to drop (for example the target)")
    b.add_argument("--max-rows", type=int, default=100000)
    b.add_argument("--batch-sizes", default="1,32,1024")
    b.add_argument("--seconds", type=float, default=2.0, help="minimum timed seconds per batch size")
    b.add_argument("--energy", default="auto", choices=["auto", "rapl", "cpu-time"])
    b.add_argument("--tdp", type=float, default=85.0, help="CPU TDP in watts for the cpu-time estimate")
    b.add_argument("--grid", type=float, default=DEFAULT_GRID_G_PER_KWH, help="grid carbon intensity, gCO2 per kWh")
    b.add_argument("--repeats", type=int, default=3, help="independent timed runs per batch size (median reported)")
    b.add_argument("--threads", type=int, default=None, help="prediction threads for the model library")
    b.add_argument("--idle-seconds", type=float, default=2.0, help="RAPL only: measure idle power first and subtract it (0 = off)")
    b.add_argument("--memory-gb", type=float, default=0.0, help="cpu-time estimate: add memory power for this many GB")
    b.add_argument("--pue", type=float, default=1.0, help="data-centre PUE applied to energy and CO2")
    b.add_argument("--usd-per-hour", type=float, default=None, help="machine price per hour, for $ per million predictions")
    b.add_argument("--csv", help="save results as CSV (for example to /content/drive/MyDrive/...)")
    b.add_argument("--json", help="save results and environment as JSON")
    a = p.parse_args(argv)

    X = _load_data(a.data, [c.strip() for c in a.drop.split(",") if c.strip()], a.max_rows)
    models = {path.rsplit("/", 1)[-1]: load_model(path, a.kind) for path in a.model}
    res = benchmark(models, X, [int(x) for x in a.batch_sizes.split(",")], min_seconds=a.seconds, energy=a.energy,
                    tdp_watts=a.tdp, grid_g_per_kwh=a.grid, usd_per_hour=a.usd_per_hour, repeats=a.repeats,
                    n_threads=a.threads, idle_seconds=a.idle_seconds, memory_gb=a.memory_gb, pue=a.pue)
    print(res.summary())
    if a.csv:
        print(f"\nSaved {res.to_csv(a.csv)}")
    if a.json:
        res.to_json(a.json)
        print(f"Saved {a.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
