"""Reproduce every result, step by step.

Usage:  python -m ciohpo.reproduce              everything (about 6 h on 8 cores)
        python -m ciohpo.reproduce --analysis   rebuild all tables and figures from the logs (about 10 min)
"""
import argparse
import subprocess
import sys
import time

SEARCH_STEPS = [
    ("download and checksum the UCI data", ["ciohpo.download"]),
    ("clean and split the data", ["ciohpo.data"]),
    ("baseline experiment: 3 models x 5 strategies x 20 seeds", ["ciohpo.run"]),
    ("A+ extension: NSGA-II and log-crowding NSGA-II x 20 seeds",
     ["ciohpo.run", "--methods", "nsga2", "nsga2_log", "--out", "results/mo"]),
]
ANALYSIS_STEPS = [
    ("run health checks and budget adequacy", ["ciohpo.summarize", "--runs", "results/runs"]),
    ("re-score selected settings on fresh folds and the test set", ["ciohpo.test_eval"]),
    ("statistics on the search's own CV error", ["ciohpo.stats", "--metric", "cv"]),
    ("statistics on fresh-fold error", ["ciohpo.stats", "--metric", "fresh"]),
    ("statistics on test error", ["ciohpo.stats", "--metric", "test"]),
    ("statistics on optimism (selection bias)", ["ciohpo.stats", "--metric", "optimism"]),
    ("hyperparameter importance", ["ciohpo.importance"]),
    ("A+ hypervolume statistics and knee points", ["ciohpo.mo_analysis"]),
    ("paper figures", ["ciohpo.figures"]),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--analysis", action="store_true", help="skip data download and searches")
    args = ap.parse_args()
    steps = ([] if args.analysis else SEARCH_STEPS) + ANALYSIS_STEPS
    steps.append(("test suite", ["pytest", "-q"]))
    t0 = time.perf_counter()
    for i, (what, cmd) in enumerate(steps, 1):
        print(f"\n=== [{i}/{len(steps)}] {what}: python -m {' '.join(cmd)}", flush=True)
        if subprocess.run([sys.executable, "-m", *cmd]).returncode != 0:
            sys.exit(f"Step failed: {what}")
    print(f"\nAll {len(steps)} steps finished in {(time.perf_counter() - t0) / 60:.1f} min.")


if __name__ == "__main__":
    main()
