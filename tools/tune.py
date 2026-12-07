"""Pick the settings on the tuning sessions. The held-out sessions are never read here.

    python tools/tune.py --data path/to/UAVmulticrop --out results/tuning.json

Step 1 searches the index variant. Step 2 keeps those settings and searches the two row settings.
The objective is F1 averaged over the tuning sessions. One set of settings for every crop.
"""
import argparse
import itertools
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from exgcount.dataset import sessions, split_of  # noqa: E402
from exgcount.detect import Params  # noqa: E402
from exgcount.evaluate import evaluate, summary  # noqa: E402

# The grid. Fixed before the first run.
THRESHOLDS = [{"threshold": "otsu"}] + [
    {"threshold": "soil", "k": k, "min_offset": off} for k in (3.0, 4.0, 6.0) for off in (0.03, 0.05, 0.08)
]
CLOSE = (0.0, 0.2, 0.4)
FLOOR = (0.15, 0.3)
PEAK = (0.5, 0.8)
ROW_TOLERANCE = (0.5, 0.75, 1.0)
ROW_MIN = (0.2, 0.35, 0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    everything = sessions(Path(args.data))
    split = split_of(everything)
    tune = [s for s in everything if split[s.key] == "tune"]
    assert not any(split[s.key] != "tune" for s in tune)
    print(f"{len(tune)} tuning sessions")

    def run(values):
        per_session = evaluate(tune, Params(**values), workers=args.workers)
        return summary(per_session)

    log = {"index": [], "rows": []}
    t0 = time.perf_counter()
    best, best_values = -1.0, None
    for thr, close, floor, peak in itertools.product(THRESHOLDS, CLOSE, FLOOR, PEAK):
        values = dict(thr, close=close, floor=floor, peak=peak, rows=False)
        s = run(values)
        log["index"].append({"params": values, "mean_f1": s["mean_f1"], "passed": s["passed"]})
        if s["mean_f1"] > best:
            best, best_values = s["mean_f1"], values
            print(f"  index  mean F1 {best:.4f}  passed {s['passed']}/{s['sessions']}  {values}  [{time.perf_counter() - t0:.0f} s]")
    index_values = best_values

    best, best_values = -1.0, None
    for tol, rmin in itertools.product(ROW_TOLERANCE, ROW_MIN):
        values = dict(index_values, rows=True, row_tolerance=tol, row_min=rmin)
        s = run(values)
        log["rows"].append({"params": values, "mean_f1": s["mean_f1"], "passed": s["passed"]})
        if s["mean_f1"] > best:
            best, best_values = s["mean_f1"], values
            print(f"  rows   mean F1 {best:.4f}  passed {s['passed']}/{s['sessions']}  {values}  [{time.perf_counter() - t0:.0f} s]")

    out = {"variants": {"index": Params(**index_values).to_dict(), "index_and_rows": Params(**best_values).to_dict()},
           "tried": {"index": len(log["index"]), "rows": len(log["rows"])}, "log": log}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print("chosen:", json.dumps(out["variants"], indent=2))


if __name__ == "__main__":
    main()
