"""A drawn field with known plant positions, so the tests need no dataset."""
import cv2
import numpy as np

SOIL = (92, 118, 142)      # BGR: a light brown
PLANT = (58, 150, 72)      # BGR: a leaf green


def field(width=900, height=420, radius=9, rows=(120, 300), spacing=None, angle=0.0, seed=0,
          weeds=0, pairs=0, padding=0, cast=(0, 0, 0)):
    """Return (bgr, centres, boxes).

    Plants are discs of `radius` on straight rows at the given heights, `spacing` apart. `angle`
    tilts the rows, in degrees. `pairs` puts that many extra plants right against a neighbour so
    the two blobs touch. `weeds` scatters small green discs off the rows; they get no box, as in the
    real labels. `padding` adds a black border. `cast` is added to every pixel, to imitate a camera
    with a different white balance.
    """
    rng = np.random.default_rng(seed)
    spacing = spacing or radius * 5
    img = np.empty((height, width, 3), np.float32)
    img[:] = SOIL
    img += rng.normal(0, 5, img.shape)
    centres = []
    t = np.deg2rad(angle)
    for y0 in rows:
        for x in np.arange(radius * 3, width - radius * 3, spacing):
            y = y0 + (x - width / 2) * np.tan(t)
            if radius * 2 < y < height - radius * 2:
                centres.append((float(x + rng.uniform(-1, 1)), float(y + rng.uniform(-1, 1))))
    sown = len(centres)
    for i in range(pairs):                      # each extra plant leans on a different sown plant
        x, y = centres[(i * 3 + 1) % sown]
        centres.append((x + radius * 1.9, y))
    for x, y in centres:
        cv2.circle(img, (int(round(x)), int(round(y))), radius, PLANT, -1, cv2.LINE_AA)
    placed = []
    for _ in range(weeds):
        while True:                             # off the rows, and clear of the other weeds
            x, y = rng.uniform(radius * 2, width - radius * 2), rng.uniform(radius * 2, height - radius * 2)
            line = [y0 + (x - width / 2) * np.tan(t) for y0 in rows]
            if min(abs(y - ly) for ly in line) > radius * 4 and all(np.hypot(x - a, y - b) > radius * 3 for a, b in placed):
                break
        placed.append((x, y))
        cv2.circle(img, (int(x), int(y)), max(2, int(radius * 0.8)), PLANT, -1, cv2.LINE_AA)
    img += np.asarray(cast, np.float32)
    img = np.clip(img, 0, 255).astype(np.uint8)
    centres = np.asarray(centres)
    if padding:
        img = cv2.copyMakeBorder(img, padding, padding, padding, padding, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        centres = centres + padding
    r = radius * 1.3
    boxes = np.column_stack([centres[:, 0] - r, centres[:, 1] - r, np.full(len(centres), 2 * r), np.full(len(centres), 2 * r)])
    return img, centres, boxes
