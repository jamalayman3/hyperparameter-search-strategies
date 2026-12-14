"""Parallel, resumable experiment runner: one CSV per (model, method, seed).

Usage:  python -m ciohpo.run                                             baseline experiment
        python -m ciohpo.run --methods nsga2 nsga2_log --out results/mo  A+ extension

A run is skipped if its file already exists under the same settings.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from .config import load_config, path
from .models import MODELS
from .objective import BudgetedObjective
from .searchers import METHODS, MO_METHODS, run_search

# Config sections that affect results (not the seed list, so adding seeds keeps old runs).
_HASHED_SECTIONS = ("dataset", "split", "cv", "metric", "models", "search_spaces", "budgets")


def config_hash(method: str | None = None) -> str:
    """Fingerprint of the settings; A+ runs also include `multi_objective`, so the two never interfere."""
    cfg = load_config()
    sections = _HASHED_SECTIONS + (("multi_objective",) if method in MO_METHODS else ())
    blob = json.dumps({k: cfg[k] for k in sections}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:12]


def run_file(out: Path, model: str, method: str, seed: int) -> Path:
    return out / model / f"{method}_seed{seed:02d}.csv"


def is_done(file: Path, chash: str) -> bool:
    if not file.exists():
        return False
    try:
        return bool(pd.read_csv(file, usecols=["config_hash"], dtype=str)["config_hash"].eq(chash).all())
    except (ValueError, OSError, pd.errors.ParserError):
        return False


def run_one(model: str, method: str, seed: int, out: str, chash: str) -> dict:
    obj = BudgetedObjective(model, method, seed)  # starts the run clock
    run_search(method, obj, seed)
    df = obj.to_frame()
    df["config_hash"] = chash
    file = run_file(Path(out), model, method, seed)
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, file)
    return {"model": model, "method": method, "seed": seed, "best_rmse": obj.best["rmse"],
            "run_s": float(df["elapsed_s"].iloc[-1]), "evals": obj.used}


def keep_awake() -> None:
    """Stop Windows from idle-sleeping while the experiment runs."""
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS + MO_METHODS,
                    help="default: the five baselines; A+ extension: --methods nsga2 nsga2_log --out results/mo")
    ap.add_argument("--seeds", nargs="+", type=int, default=cfg["seeds"])
    ap.add_argument("--workers", type=int, default=8, help="parallel processes (default 8 = physical cores)")
    ap.add_argument("--out", default="results/runs")
    args = ap.parse_args()

    # One thread per process, so wall-clock times are comparable across methods.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    keep_awake()

    out = path(args.out)
    hashes = {meth: config_hash(meth) for meth in args.methods}
    # Seed-major order: all methods of a seed run side by side under similar load.
    jobs = [(m, meth, s) for s in args.seeds for m in args.models for meth in args.methods]
    todo = [j for j in jobs if not is_done(run_file(out, *j), hashes[j[1]])]
    print(f"{len(jobs)} runs requested, {len(jobs) - len(todo)} already done, "
          f"{len(todo)} to run on {args.workers} workers -> {out}  (config {sorted(set(hashes.values()))})",
          flush=True)

    t0, failed = time.perf_counter(), []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_one, *j, str(out), hashes[j[1]]): j for j in todo}
        for k, fut in enumerate(as_completed(futures), 1):
            try:
                r = fut.result()
            except Exception as e:  # keep the other runs going; report at the end
                failed.append((futures[fut], repr(e)))
                print(f"[{k:>3}/{len(todo)}] FAILED {futures[fut]}: {e!r}", flush=True)
                continue
            print(f"[{k:>3}/{len(todo)}] {r['model']:3s} {r['method']:6s} seed {r['seed']:>2}  "
                  f"best RMSE {r['best_rmse']:6.3f}  run {r['run_s'] / 60:5.1f} min  "
                  f"(total elapsed {(time.perf_counter() - t0) / 60:5.1f} min)", flush=True)

    print(f"\nFinished in {(time.perf_counter() - t0) / 60:.1f} min; {len(failed)} failed.")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
