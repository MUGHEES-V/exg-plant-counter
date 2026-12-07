"""Fit the measure-first rule on the tuning sessions. The held-out sessions are never read here.

    python tools/fit_rule.py --tune results/tune.json --params results/tuning.json --out exgcount/frozen.json

The rule says "the index and rows variant will pass here" when every one of its conditions holds.
It is one or two conditions, each a threshold on one label-free measurement. The search is mechanical:

- thresholds are the midpoints between neighbouring values seen on the tuning sessions;
- directions are fixed where the meaning is clear: more separation is better, and less merging
  and fewer detections off the rows are better. Plant size may go either way;
- the rule with the most tuning sessions right wins. Ties go to the rule with fewer conditions,
  then to the one whose thresholds sit furthest from any tuning session.

It also prints what happens when each site is left out in turn and the rule is fitted on the rest,
which is a fairer guess at how the rule will do on new sites than the fit itself.
"""
import argparse
import itertools
import json
from pathlib import Path

MEASURES = ("separation", "size", "merged", "off_rows")      # the four named in PROTOCOL.md
DIRECTIONS = {"separation": (">=",), "size": ("<=", ">="), "merged": ("<=",), "off_rows": ("<=",)}


def holds(condition, measures) -> bool:
    name, op, t = condition
    return measures[name] >= t if op == ">=" else measures[name] <= t


def predict(rule, measures) -> bool:
    return all(holds(c, measures) for c in rule)


def conditions(rows):
    out = []
    for name in MEASURES:
        values = sorted({r["measures"][name] for r in rows})
        span = (values[-1] - values[0]) or 1.0
        for lo, hi in zip(values, values[1:]):
            for op in DIRECTIONS[name]:
                out.append(((name, op, round((lo + hi) / 2.0, 4)), (hi - lo) / 2.0 / span))
    return out


def fit(rows):
    """Return (rule, number right). rows: [{"measures": {...}, "pass": bool}]."""
    cands = conditions(rows)
    best = None
    singles = [((c,), m) for c, m in cands]
    pairs = [((a, b), min(ma, mb)) for (a, ma), (b, mb) in itertools.combinations(cands, 2) if (a[0], a[1]) != (b[0], b[1])]
    for rule, margin in singles + pairs:
        right = sum(predict(rule, r["measures"]) == r["pass"] for r in rows)
        key = (right, -len(rule), margin, tuple(-ord(ch) for c in rule for ch in c[0]))
        if best is None or key > best[0]:
            best = (key, rule, right)
    return list(best[1]), best[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", required=True, help="the tuning-side report of tools/evaluate.py")
    ap.add_argument("--params", required=True, help="the output of tools/tune.py")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    report = json.loads(Path(args.tune).read_text(encoding="utf-8"))
    assert report["split"] == "tune", "the rule is fitted on the tuning sessions only"
    per_session = report["variants"]["index_and_rows"]["per_session"]
    rows = [dict(v, key=k) for k, v in per_session.items()]
    n, passed = len(rows), sum(r["pass"] for r in rows)

    rule, right = fit(rows)
    print(f"{n} tuning sessions, {passed} pass")
    print(f"always saying 'will not pass' is right on {n - passed} of {n}")
    print(f"fitted rule is right on {right} of {n}:")
    for name, op, t in rule:
        print(f"   {name} {op} {t}")
    for r in rows:
        said = predict(rule, r["measures"])
        if said != r["pass"]:
            print(f"   wrong on {r['key']}: said {'pass' if said else 'fail'}, was {'pass' if r['pass'] else 'fail'}")

    # Leave one site out: fit on the other sites, predict this one.
    sites = sorted({(r["crop"], r["site"]) for r in rows})
    loo_right, table = 0, {"pp": 0, "pf": 0, "fp": 0, "ff": 0}
    for site in sites:
        inside = [r for r in rows if (r["crop"], r["site"]) == site]
        rest = [r for r in rows if (r["crop"], r["site"]) != site]
        fitted, _ = fit(rest)
        for r in inside:
            said = predict(fitted, r["measures"])
            loo_right += said == r["pass"]
            table[("p" if said else "f") + ("p" if r["pass"] else "f")] += 1
    print(f"leaving one site out at a time ({len(sites)} sites): right on {loo_right} of {n}")
    print(f"   said pass, passed {table['pp']}; said pass, failed {table['pf']}; "
          f"said fail, passed {table['fp']}; said fail, failed {table['ff']}")

    variants = json.loads(Path(args.params).read_text(encoding="utf-8"))["variants"]
    frozen = {
        "variants": variants,
        "rule": [{"measure": name, "op": op, "threshold": t} for name, op, t in rule],
        "fit": {"sessions": n, "passed": passed, "right": right, "always_fail_right": n - passed,
                "leave_one_site_out_right": loo_right, "leave_one_site_out_table": {
                    "said_pass_passed": table["pp"], "said_pass_failed": table["pf"],
                    "said_fail_passed": table["fp"], "said_fail_failed": table["ff"]}},
    }
    Path(args.out).write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"written to {args.out}")


if __name__ == "__main__":
    main()
