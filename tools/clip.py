"""The short clip at the top of the README, drawn from the two pictures of tools/examples.py.

    python tools/clip.py --data path/to/UAVmulticrop --out media/clip.gif --mp4 clip.mp4

It runs the same code as tools/examples.py on the same two pictures: the first picture of the held-out session
`sugarbeet/1_memmie_2017_1` and of `sugarbeet/3_charmont_2018_2`, the frozen index-and-rows settings and the same
960 x 540 cut-outs. First, the young sugar beet: the cut-out, then the excess-green index as the package computes it
(`Detection.exg`, brighter is greener, stretched for display between the 1st and the 99.5th percentile of the valid
pixels of the whole picture), then the plant mask outlined and one red dot per detection, then the dataset's boxes in
white. Then the later sugar beet, where plants touch along the row: the mask and the dots, then the boxes, most of
which have no dot. Nothing is drawn that the package did not return. The timing is for reading, not the speed of the
tool. Needs Pillow and ffmpeg, which the package does not.
"""
import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from examples import EXAMPLES, H, W  # noqa: E402
from exgcount.dataset import images, sessions  # noqa: E402
from exgcount.detect import Params, detect  # noqa: E402
from exgcount.rule import FROZEN  # noqa: E402

CREDIT = "Pictures: UAVmulticrop, David et al. 2021, CC BY 4.0"
# (start, end, caption) in seconds. The first picture runs until CUT, the second after it.
CAPTIONS = [(0.0, 1.2, "Young sugar beet on bare soil"),
            (1.2, 3.0, "The excess-green index: brighter is greener"),
            (3.0, 4.4, "Plant mask outlined, one red dot each"),
            (4.4, 5.8, "White boxes: the dataset's labels"),
            (5.8, 7.4, "Later: plants touch along the rows"),
            (7.4, 9.2, "Fails: most labelled plants get no dot")]
CUT, END = 5.8, 9.2
INDEX_AT, PHOTO_AT, MARKS_AT, BOXES_AT = 1.2, 3.0, 3.2, 4.4
MARKS_B_AT, BOXES_B_AT = 5.9, 7.5
FADE = 0.3
DARK = (17, 20, 24)
CYAN, WHITE, RED = (0, 255, 255), (255, 255, 255), (255, 0, 0)  # RGB


def ease(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return 1 - (1 - x) ** 3


def compute(data: Path) -> list[dict]:
    by_key = {s.key: s for s in sessions(data)}
    params = Params(**FROZEN["index_and_rows"])
    out = []
    for key in EXAMPLES.values():
        _, path, boxes = next(iter(images(by_key[key])))
        bgr = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
        d = detect(bgr, params)
        cx, cy = np.median(boxes[:, 0] + boxes[:, 2] / 2), np.median(boxes[:, 1] + boxes[:, 3] / 2)
        x0 = int(np.clip(cx - W / 2, 0, max(0, bgr.shape[1] - W)))
        y0 = int(np.clip(cy - H / 2, 0, max(0, bgr.shape[0] - H)))
        lo, hi = np.percentile(d.exg[d.valid], [1, 99.5])
        grey = np.where(d.valid, np.clip((d.exg - lo) / (hi - lo), 0, 1), 0)
        cut = np.s_[y0:y0 + H, x0:x0 + W]
        contours, _ = cv2.findContours(d.mask[cut].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        shift = np.array([x0, y0], dtype=float)
        out.append({"photo": cv2.cvtColor(bgr[cut], cv2.COLOR_BGR2RGB),
                    "index": np.repeat((grey[cut] * 255).astype(np.uint8)[..., None], 3, axis=2),
                    "contours": contours, "points": np.asarray(d.points, dtype=float).reshape(-1, 2) - shift,
                    "boxes": np.asarray(boxes, dtype=float).reshape(-1, 4) - np.array([x0, y0, 0, 0]),
                    "radius": max(2, int(round(min(bgr.shape[:2]) / 250)))})
    return out


def blend(a: np.ndarray, b: np.ndarray, p: float) -> np.ndarray:
    return b if p >= 1 else a if p <= 0 else cv2.addWeighted(a, 1 - p, b, p, 0)


def layer(img: np.ndarray, p: float, draw) -> np.ndarray:
    if p <= 0:
        return img
    top = img.copy()
    draw(top)
    return blend(img, top, p)


def marks(img: np.ndarray, sc: dict, k: float, what: str) -> None:
    """Mask outline, dots or boxes, in the pixels of the clip. Same colours and sizes as exgcount.export.overlay."""
    if what == "mask":
        for c in sc["contours"]:
            line = np.round(c.astype(float) * k).astype(np.int32)
            cv2.polylines(img, [line], True, CYAN, max(1, round(k)), cv2.LINE_AA)
    elif what == "boxes":
        for x, y, w, h in sc["boxes"]:
            cv2.rectangle(img, (round(x * k), round(y * k)), (round((x + w) * k), round((y + h) * k)), WHITE,
                          max(1, round(k)), cv2.LINE_AA)
    else:
        r = max(2, round(sc["radius"] * k))
        for x, y in sc["points"]:
            cv2.circle(img, (round(x * k), round(y * k)), r + 1, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, (round(x * k), round(y * k)), r, RED, -1, cv2.LINE_AA)


def picture(t: float, scenes: list[dict], width: int, area: int) -> np.ndarray:
    k = width / W
    a, b = scenes
    size = (width, area)
    fit = lambda x: cv2.resize(x, size, interpolation=cv2.INTER_AREA if width < W else cv2.INTER_CUBIC)
    if t < CUT:
        photo, index = fit(a["photo"]), fit(a["index"])
        img = blend(photo, index, ease((t - INDEX_AT) / FADE))
        img = blend(img, photo, ease((t - PHOTO_AT) / FADE))
        m = ease((t - MARKS_AT) / FADE)
        img = layer(img, m, lambda x: marks(x, a, k, "mask"))
        img = layer(img, ease((t - BOXES_AT) / FADE), lambda x: marks(x, a, k, "boxes"))
        return layer(img, m, lambda x: marks(x, a, k, "dots"))
    img = fit(b["photo"])
    m = ease((t - MARKS_B_AT) / FADE)
    img = layer(img, m, lambda x: marks(x, b, k, "mask"))
    img = layer(img, ease((t - BOXES_B_AT) / FADE), lambda x: marks(x, b, k, "boxes"))
    return layer(img, m, lambda x: marks(x, b, k, "dots"))


def frame_at(t: float, scenes: list[dict], width: int, height: int, area: int, fonts) -> np.ndarray:
    k = width / 800
    canvas = Image.new("RGB", (width, height), DARK)
    canvas.paste(Image.fromarray(picture(t, scenes, width, area)), (0, 0))
    text = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(text)
    mid = area + (height - area) / 2
    for start, end, caption in CAPTIONS:
        fade_in = ease((t - start) / 0.2)
        alpha = min(fade_in, 1 - ease((t - (end - 0.2)) / 0.2)) if end < END else fade_in
        if alpha > 0:
            draw.text((round(18 * k), mid), caption, font=fonts[0], fill=(242, 242, 242, round(255 * alpha)),
                      anchor="lm")
    draw.text((width - round(14 * k), mid), CREDIT, font=fonts[1], fill=(150, 156, 163, 255), anchor="rm")
    return np.asarray(Image.alpha_composite(canvas.convert("RGBA"), text).convert("RGB"))


def render(scenes: list[dict], width: int, fps: int, folder: Path) -> int:
    area = round(width * H / W)
    height = area + round(58 * width / 800)
    height += height % 2
    fonts = (ImageFont.load_default(size=round(21 * width / 800)), ImageFont.load_default(size=round(12 * width / 800)))
    n = round(END * fps)
    for i in range(n):
        Image.fromarray(frame_at(i / fps, scenes, width, height, area, fonts)).save(folder / f"{i:04d}.png")
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True, help="the GIF")
    ap.add_argument("--mp4", help="also write an MP4 at 1280 pixels wide")
    args = ap.parse_args()
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit("ffmpeg is not on the PATH")
    scenes = compute(Path(args.data))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        n = render(scenes, 800, 12, Path(tmp))
        subprocess.run([ffmpeg, "-v", "error", "-y", "-framerate", "12", "-i", str(Path(tmp) / "%04d.png"), "-vf",
                        "split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=4"
                        ":diff_mode=rectangle", "-loop", "0", str(out)], check=True)
        print(out, out.stat().st_size, "bytes,", n, "frames")
    if args.mp4:
        with tempfile.TemporaryDirectory() as tmp:
            n = render(scenes, 1280, 24, Path(tmp))
            subprocess.run([ffmpeg, "-v", "error", "-y", "-framerate", "24", "-i", str(Path(tmp) / "%04d.png"),
                            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "slow", "-movflags",
                            "+faststart", "-an", args.mp4], check=True)
            print(args.mp4, Path(args.mp4).stat().st_size, "bytes,", n, "frames")


if __name__ == "__main__":
    main()
