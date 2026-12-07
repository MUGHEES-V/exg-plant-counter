"""Print the tables of the README from the result files, so no number is typed by hand.

    python tools/tables.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


def mark(r):
    return "pass" if r["pass"] else "**fail**"


def sessions_table(report):
    a, b = report["variants"]["index"]["per_session"], report["variants"]["index_and_rows"]["per_session"]
    said = report.get("rule", {}).get("said", {})
    print("| Session | Pictures | Plants | Index: F1 | count | | Index and rows: precision | recall | F1 | count | | Rule said |")
    print("|---|--:|--:|--:|--:|---|--:|--:|--:|--:|---|---|")
    for key in sorted(b, key=lambda k: -b[k]["f1"]):
        x, y = a[key], b[key]
        print(f"| `{key}` | {y['images']} | {y['labelled']:,} | {x['f1']:.3f} | {x['count_error']:+.1%} | {mark(x)} | "
              f"{y['precision']:.3f} | {y['recall']:.3f} | {y['f1']:.3f} | {y['count_error']:+.1%} | {mark(y)} | "
              f"{'pass' if said.get(key) else 'fail'} |")
    print()


def summary_table(reports):
    print("| | Sessions | Pictures | Plants | Index: sessions that pass | Index and rows: sessions that pass |")
    print("|---|--:|--:|--:|--:|--:|")
    for label, report in reports:
        a, b = report["variants"]["index"], report["variants"]["index_and_rows"]
        pictures = sum(r["images"] for r in b["per_session"].values())
        print(f"| {label} | {b['summary']['sessions']} | {pictures} | {b['summary']['labelled']:,} | "
              f"{a['summary']['passed']} of {a['summary']['sessions']} | {b['summary']['passed']} of {b['summary']['sessions']} |")
    print()


def stage_table(reports):
    print("| First number in the session name | " + " | ".join(label for label, _ in reports) + " |")
    print("|---|" + "--:|" * len(reports))
    for stage in (1, 2, 3):
        cells = []
        for _, report in reports:
            rows = [r for r in report["variants"]["index_and_rows"]["per_session"].values() if r["stage"] == stage]
            cells.append(f"{sum(r['pass'] for r in rows)} of {len(rows)}")
        print(f"| {stage} | " + " | ".join(cells) + " |")
    print()


def rule_table(label, report):
    t, r = report["rule"]["table"], report["rule"]
    passed = t["said_pass_passed"] + t["said_fail_passed"]
    print(f"| {label} | Passed | Failed |")
    print("|---|--:|--:|")
    print(f"| Rule said pass | {t['said_pass_passed']} | {t['said_pass_failed']} |")
    print(f"| Rule said fail | {t['said_fail_passed']} | {t['said_fail_failed']} |")
    print(f"\nright on {r['right']} of {r['sessions']}; always fail: {r['always_fail_right']}; always pass: {passed}\n")


def main():
    tune, held = load("tune.json"), load("held_out.json")
    reports = [("Held-out sessions", held), ("Tuning sessions", tune)]
    summary_table(reports)
    print("Held-out:\n"); sessions_table(held)
    print("Tuning:\n"); sessions_table(tune)
    stage_table(reports)
    rule_table("Held-out sessions", held)
    rule_table("Tuning sessions (the rule was fitted on these)", tune)


if __name__ == "__main__":
    main()
