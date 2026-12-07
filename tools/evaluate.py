"""Score the detector on one side of the split.

    python tools/evaluate.py --data path/to/UAVmulticrop --split tune --params params.json --out results/tune.json

The held-out side is meant to be run once, after params.json is frozen. See PROTOCOL.md.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from exgcount.dataset import sessions, split_of  # noqa: E402
from exgcount.detect import Params  # noqa: E402
from exgcount.evaluate import evaluate, summary  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="the unpacked UAVmulticrop folder")
    ap.add_argument("--split", required=True, choices=["tune", "held-out"])
    ap.add_argument("--params", required=True, help="a JSON file with one entry per variant")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    everything = sessions(Path(args.data))
    split = split_of(everything)
    chosen = [s for s in everything if split[s.key] == args.split]
    variants = json.loads(Path(args.params).read_text(encoding="utf-8"))["variants"]
    report = {"split": args.split, "sessions": [s.key for s in chosen], "variants": {}}
    for name, values in variants.items():
        t0 = time.perf_counter()
        per_session = evaluate(chosen, Params(**values), workers=args.workers)
        report["variants"][name] = {"params": values, "summary": summary(per_session), "per_session": per_session}
        s = report["variants"][name]["summary"]
        print(f"{name}: {s['passed']} of {s['sessions']} sessions pass, mean F1 {s['mean_f1']:.3f}, "
              f"pooled P {s['pooled_precision']:.3f} R {s['pooled_recall']:.3f}, {time.perf_counter() - t0:.0f} s")
        for key, r in per_session.items():
            print(f"   {key:38s} P {r['precision']:.3f} R {r['recall']:.3f} F1 {r['f1']:.3f} count {r['count_error']:+.1%} {'pass' if r['pass'] else 'FAIL'}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
