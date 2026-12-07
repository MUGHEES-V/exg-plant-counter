"""Make the two example pictures of the README from held-out sessions. Run after the held-out result.

    python tools/examples.py --data path/to/UAVmulticrop --out media/

Each is a 960 x 540 cut-out of one dataset picture with the frozen index-and-rows result drawn on it:
the plant mask outlined, one dot per detection, and the labelled boxes in white.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from exgcount.dataset import images, sessions  # noqa: E402
from exgcount.detect import Params, detect  # noqa: E402
from exgcount.export import overlay  # noqa: E402
from exgcount.match import score  # noqa: E402
from exgcount.rule import FROZEN  # noqa: E402

EXAMPLES = {"works": "sugarbeet/1_memmie_2017_1", "fails": "sugarbeet/3_charmont_2018_2"}
W, H = 960, 540


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    by_key = {s.key: s for s in sessions(Path(args.data))}
    params = Params(**FROZEN["index_and_rows"])
    for name, key in EXAMPLES.items():
        picture, path, boxes = next(iter(images(by_key[key])))
        bgr = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        d = detect(bgr, params)
        s = score(d.points, boxes)
        drawn = overlay(bgr, d.points, d.mask, boxes)
        cx, cy = np.median(boxes[:, 0] + boxes[:, 2] / 2), np.median(boxes[:, 1] + boxes[:, 3] / 2)
        x0 = int(np.clip(cx - W / 2, 0, max(0, bgr.shape[1] - W)))
        y0 = int(np.clip(cy - H / 2, 0, max(0, bgr.shape[0] - H)))
        ok, data = cv2.imencode(".jpg", drawn[y0:y0 + H, x0:x0 + W], [cv2.IMWRITE_JPEG_QUALITY, 88])
        assert ok
        data.tofile(str(out / f"{name}.jpg"))
        print(f"{name}: {key} {picture}, whole picture {bgr.shape[1]} x {bgr.shape[0]}: "
              f"{len(boxes)} labelled, {len(d.points)} detected, {s.tp} right, plant size {d.size:.0f} px")


if __name__ == "__main__":
    main()
