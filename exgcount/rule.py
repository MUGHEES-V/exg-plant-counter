"""The frozen settings and the measure-first rule.

Both live in frozen.json, which tools/tune.py and tools/fit_rule.py wrote from the tuning sessions
and which was committed before the held-out sessions were run. See PROTOCOL.md.
"""
from __future__ import annotations

import json
from pathlib import Path

_FROZEN = json.loads(Path(__file__).with_name("frozen.json").read_text(encoding="utf-8"))

FROZEN: dict = _FROZEN["variants"]          # the settings of the two variants
RULE: list = _FROZEN["rule"]                # conditions; the rule says "pass" when all of them hold
FIT: dict = _FROZEN["fit"]                  # how the rule did on the sessions it was fitted on

NAMES = {
    "separation": "separation of plant and soil on the index",
    "size": "plant size in pixels",
    "merged": "share of the green area in merged blobs",
    "off_rows": "share of detections off the rows",
}


def holds(condition: dict, measures: dict) -> bool:
    value, t = measures[condition["measure"]], condition["threshold"]
    return value >= t if condition["op"] == ">=" else value <= t


def verdict(measures: dict, rule: list | None = None) -> tuple[bool, list[str]]:
    """Apply the rule. Returns (every condition holds, one line per condition)."""
    rule = RULE if rule is None else rule
    ok, lines = True, []
    for c in rule:
        value, good = measures[c["measure"]], holds(c, measures)
        ok = ok and good
        want = "at least" if c["op"] == ">=" else "at most"
        lines.append(f"{NAMES.get(c['measure'], c['measure'])}: {value:.3f}, the rule wants {want} {c['threshold']:.3f}"
                     + ("" if good else "  <- not met"))
    return ok, lines
