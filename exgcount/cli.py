"""Command line: count the plants in a picture, or measure pictures without labels and apply the rule.

    exgcount count field.png --out out/ [--rows] [--tile 1024] [--tiles]
    exgcount measure field.png [more pictures ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2

from .dataset import read_image
from .detect import Params, detect
from .evaluate import measure, measure_set
from .export import coco_keypoints, find_world_file, overlay, read_world_file, write_csv, write_geojson, write_tiles
from .rule import FIT, FROZEN, verdict


def load_params(path: str | None, rows: bool) -> Params:
    name = "index_and_rows" if rows else "index"
    if path:
        values = json.loads(Path(path).read_text(encoding="utf-8"))["variants"][name]
    else:
        values = FROZEN[name]
    return Params(**values)


def count(args) -> int:
    image = Path(args.image)
    bgr = read_image(image)
    params = load_params(args.params, args.rows)
    t0 = time.perf_counter()
    d = detect(bgr, params)
    seconds = time.perf_counter() - t0

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    world_path = find_world_file(image)
    world = read_world_file(world_path) if world_path else None
    write_csv(out / "plants.csv", d.points, d.areas, world)
    write_geojson(out / "plants.geojson", d.points, d.areas, world, args.crs)
    coco = coco_keypoints(image.name, bgr.shape[1], bgr.shape[0], d.points, args.tile)
    (out / "plants.coco.json").write_text(json.dumps(coco) + "\n", encoding="utf-8", newline="\n")
    if args.tiles:
        write_tiles(out / "tiles", bgr, image.name, args.tile)
    ok, data = cv2.imencode(".jpg", overlay(bgr, d.points, d.mask), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if ok:
        data.tofile(str(out / "overlay.jpg"))

    megapixels = bgr.shape[0] * bgr.shape[1] / 1e6
    print(f"{len(d.points)} plants in {seconds:.2f} s ({megapixels:.1f} megapixels)")
    print(f"typical plant: {d.size:.0f} pixels across; threshold {d.threshold:.3f}; "
          f"{d.merged_share:.0%} of the green area was in merged blobs"
          + (f"; {d.off_rows} detections off the rows were dropped" if params.rows else ""))
    print("coordinates: " + (f"map, from {world_path.name}" if world else "pixels (no world file next to the picture)"))
    print(f"written to {out}")
    return 0


def measure_cmd(args) -> int:
    params = load_params(args.params, rows=True)
    per_picture = []
    for path in args.images:
        d = detect(read_image(Path(path)), params)
        m = measure(d)
        m["dropped"], m["kept"] = d.off_rows, len(d.points)
        per_picture.append(m)
        found = m["dropped"] + m["kept"]
        print(f"{Path(path).name}: separation {m['separation']:.2f}, plant size {m['size']:.0f} px, "
              f"merged {m['merged']:.0%}, off the rows {m['dropped'] / found if found else 0:.0%}, green cover {m['green']:.1%}")
    ok, lines = verdict(measure_set(per_picture))
    print()
    print(f"Over these {len(per_picture)} pictures:")
    for line in lines:
        print("  " + line)
    print("The rule says: " + ("the index-and-rows count would meet the pass marks."
                               if ok else "the index-and-rows count would not meet the pass marks."))
    print(f"On the {FIT['sessions']} sessions it was fitted on the rule was right {FIT['right']} times; "
          f"with each site left out in turn, {FIT['leave_one_site_out_right']} times. Read the README before trusting it.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="exgcount", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)

    c = sub.add_parser("count", help="count the plants in one picture and write the points out")
    c.add_argument("image")
    c.add_argument("--out", required=True, help="folder for plants.csv, plants.geojson, plants.coco.json and overlay.jpg")
    c.add_argument("--rows", action="store_true", help="keep only the detections on the sown rows")
    c.add_argument("--params", help="a settings file; default: the frozen settings")
    c.add_argument("--tile", type=int, default=1024, help="tile size for the COCO file")
    c.add_argument("--tiles", action="store_true", help="also write the tile pictures")
    c.add_argument("--crs", help="name of the coordinate system to record in the GeoJSON, for example EPSG:32643")
    c.set_defaults(run=count)

    m = sub.add_parser("measure", help="measure pictures without labels and apply the measure-first rule")
    m.add_argument("images", nargs="+")
    m.add_argument("--params")
    m.set_defaults(run=measure_cmd)

    args = ap.parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
