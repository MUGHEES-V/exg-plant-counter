"""Run the detector over labelled sessions and score it. Also the label-free measurements of a picture."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .dataset import Session, images, read_image
from .detect import Detection, Params, detect
from .match import Score, score

# The pass marks. They were written down before the first run of any kind: see PROTOCOL.md.
PASS_F1 = 0.90
PASS_COUNT_ERROR = 0.10


def passes(s: Score) -> bool:
    return s.f1 >= PASS_F1 and abs(s.count_error) <= PASS_COUNT_ERROR


def measure(d: Detection) -> dict:
    """What can be said about a picture without labels.

    separation   how far apart plant and soil sit on the index, in pooled standard deviations
    size         side of the typical plant, in pixels
    merged       share of the green area in blobs large enough to need splitting
    green        share of the usable picture that is plant
    """
    plant, soil = d.exg[d.mask], d.exg[d.valid & ~d.mask]
    if plant.size < 2 or soil.size < 2:
        separation = 0.0
    else:
        pooled = np.sqrt((plant.var() + soil.var()) / 2.0)
        separation = float((plant.mean() - soil.mean()) / pooled) if pooled > 0 else 0.0
    usable = int(d.valid.sum())
    return {
        "separation": separation,
        "size": d.size,
        "merged": d.merged_share,
        "green": float(d.mask.sum() / usable) if usable else 0.0,
    }


def measure_set(per_picture: list[dict]) -> dict:
    """The measurements of a set of pictures: the median over the pictures, and for the rows the share
    of all detections that the row filter dropped. Each entry is measure() plus "dropped" and "kept"."""
    out = {k: float(np.median([m[k] for m in per_picture])) for k in ("separation", "size", "merged", "green")}
    dropped = sum(m["dropped"] for m in per_picture)
    found = dropped + sum(m["kept"] for m in per_picture)
    out["off_rows"] = dropped / found if found else 0.0
    return out


def _one_image(job):
    path, boxes, params = job
    d = detect(read_image(Path(path)), Params(**params))
    s = score(d.points, boxes)
    g = score(d.points, boxes, greedy=True)
    m = measure(d)
    m["dropped"], m["kept"] = d.off_rows, len(d.points)
    return (s.tp, s.fp, s.fn), g.tp, m


def evaluate(sessions: list[Session], params: Params, workers: int = 1) -> dict:
    """Score every picture of every session. Returns {session key: {...}} with totals per session."""
    jobs, owner = [], []
    for s in sessions:
        for name, path, boxes in images(s):
            jobs.append((str(path), boxes, params.to_dict()))
            owner.append(s.key)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_one_image, jobs, chunksize=4))
    else:
        results = [_one_image(j) for j in jobs]

    out: dict[str, dict] = {}
    for s in sessions:
        mine = [r for r, k in zip(results, owner) if k == s.key]
        total = Score()
        for (tp, fp, fn), _, _ in mine:
            total = total + Score(tp, fp, fn)
        measures = measure_set([m for _, _, m in mine])
        out[s.key] = {
            "crop": s.crop, "site": s.site, "stage": s.stage, "images": len(mine),
            "labelled": total.labelled, "detected": total.detected,
            "tp": total.tp, "fp": total.fp, "fn": total.fn,
            "precision": round(total.precision, 4), "recall": round(total.recall, 4), "f1": round(total.f1, 4),
            "count_error": round(total.count_error, 4), "pass": passes(total),
            "greedy_tp": sum(g for _, g, _ in mine),
            "measures": {k: round(v, 4) for k, v in measures.items()},
        }
    return out


def summary(per_session: dict) -> dict:
    rows = list(per_session.values())
    total = Score(sum(r["tp"] for r in rows), sum(r["fp"] for r in rows), sum(r["fn"] for r in rows))
    return {
        "sessions": len(rows),
        "passed": sum(1 for r in rows if r["pass"]),
        "mean_f1": round(float(np.mean([r["f1"] for r in rows])), 4) if rows else 0.0,
        "pooled_precision": round(total.precision, 4),
        "pooled_recall": round(total.recall, 4),
        "pooled_f1": round(total.f1, 4),
        "labelled": total.labelled,
        "detected": total.detected,
        "mean_abs_count_error": round(float(np.mean([abs(r["count_error"]) for r in rows])), 4) if rows else 0.0,
    }
