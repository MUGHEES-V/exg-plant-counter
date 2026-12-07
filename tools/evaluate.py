"""Score the detector on one side of the split.

    python tools/evaluate.py --data path/to/UAVmulticrop --split tune --out results/tune.json

The settings and the rule come from exgcount/frozen.json unless --params names another file.
The held-out side is meant to be run once, after that file is committed. See PROTOCOL.md.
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
from exgcount.rule import holds  # noqa: E402

FROZEN_FILE = Path(__file__).resolve().parent.parent / "exgcount" / "frozen.json"


def rule_table(rule, per_session):
    """Predicted pass or fail against actual, for the index-and-rows variant."""
    table = {"said_pass_passed": 0, "said_pass_failed": 0, "said_fail_passed": 0, "said_fail_failed": 0}
    said = {}
    for key, r in per_session.items():
        said[key] = all(holds(c, r["measures"]) for c in rule)
        table[("said_pass" if said[key] else "said_fail") + ("_passed" if r["pass"] else "_failed")] += 1
    return table, said


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="the unpacked UAVmulticrop folder")
    ap.add_argument("--split", required=True, choices=["tune", "held-out"])
    ap.add_argument("--params", default=str(FROZEN_FILE), help="a JSON file with the variants and the rule")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    everything = sessions(Path(args.data))
    split = split_of(everything)
    chosen = [s for s in everything if split[s.key] == args.split]
    frozen = json.loads(Path(args.params).read_text(encoding="utf-8"))
    variants = frozen["variants"]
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
    if "rule" in frozen and "index_and_rows" in report["variants"]:
        per_session = report["variants"]["index_and_rows"]["per_session"]
        table, said = rule_table(frozen["rule"], per_session)
        n, failed = len(per_session), sum(1 for r in per_session.values() if not r["pass"])
        right = table["said_pass_passed"] + table["said_fail_failed"]
        report["rule"] = {"conditions": frozen["rule"], "table": table, "right": right, "sessions": n,
                          "always_fail_right": failed, "said": said}
        print("the measure-first rule, on index_and_rows: " + ", ".join(f"{c['measure']} {c['op']} {c['threshold']}" for c in frozen["rule"]))
        print(f"   said pass, passed {table['said_pass_passed']}; said pass, failed {table['said_pass_failed']}; "
              f"said fail, passed {table['said_fail_passed']}; said fail, failed {table['said_fail_failed']}")
        print(f"   right on {right} of {n}; always saying fail would be right on {failed} of {n}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
