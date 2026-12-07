import numpy as np
import pytest

from exgcount.dataset import Session, plain, split_of
from exgcount.detect import Params, detect, plant_area_of
from exgcount.evaluate import PASS_COUNT_ERROR, PASS_F1, measure, passes
from exgcount.index import excess_green, otsu_threshold, plant_mask, soil_threshold, valid_mask
from exgcount.match import Score, candidates, greedy_matching, maximum_matching, score
from exgcount.rows import find_rows, near_rows

from synthetic import field


# ---------- the index ----------

def test_excess_green_on_pure_colours():
    px = np.array([[[0, 255, 0], [128, 128, 128], [0, 0, 255], [255, 0, 0], [0, 0, 0]]], np.uint8)   # BGR
    e = excess_green(px)[0]
    assert e[0] == pytest.approx(2.0)        # green
    assert e[1] == pytest.approx(0.0)        # grey
    assert e[2] == pytest.approx(-1.0)       # red
    assert e[3] == pytest.approx(-1.0)       # blue
    assert e[4] == 0.0                       # black: defined, and masked out below


def test_dark_pixels_are_not_valid():
    px = np.array([[[0, 0, 0], [29, 29, 29], [0, 30, 0], [200, 200, 200]]], np.uint8)
    assert valid_mask(px)[0].tolist() == [False, False, True, True]


def test_black_padding_does_not_move_the_threshold():
    img, _, _ = field(seed=1)
    padded, _, _ = field(seed=1, padding=150)
    for mode in ("soil", "otsu"):
        _, _, _, plain_t = plant_mask(img, mode)
        _, _, _, padded_t = plant_mask(padded, mode)
        assert padded_t == pytest.approx(plain_t, abs=1e-6), mode


def test_the_soil_threshold_follows_a_colour_cast():
    # A redder camera lowers the index everywhere. A threshold measured from the soil moves with it.
    img, _, _ = field(seed=2)
    cast, _, _ = field(seed=2, cast=(0, -12, 18))
    e1, e2 = excess_green(img), excess_green(cast)
    v = np.ones(img.shape[:2], bool)
    t1, t2 = soil_threshold(e1, v, 4, 0.04), soil_threshold(e2, v, 4, 0.04)
    assert t2 < t1 - 0.03
    assert abs((e1 > t1).mean() - (e2 > t2).mean()) < 0.01     # and still marks about the same pixels


def test_soil_threshold_never_sits_closer_than_the_offset():
    flat = np.zeros((50, 50), np.float32)                      # no spread at all
    assert soil_threshold(flat, np.ones_like(flat, bool), 4, 0.04) == pytest.approx(0.04)


def test_otsu_separates_two_groups():
    e = np.concatenate([np.full(900, 0.01, np.float32), np.full(100, 0.4, np.float32)]).reshape(10, 100)
    t = otsu_threshold(e, np.ones_like(e, bool))
    assert 0.01 < t < 0.4


# ---------- matching ----------

def test_a_point_matches_only_a_box_that_contains_it():
    boxes = [[10, 10, 20, 20]]
    assert candidates([[15, 15], [30, 30], [31, 15]], boxes) == [[0], [0], []]     # the edge counts as inside


def test_maximum_matching_beats_first_come_first_served():
    # Point 0 fits boxes 0 and 1. Point 1 fits only box 0. Taking boxes in order strands point 1.
    adjacency = [[0, 1], [0]]
    assert sum(m >= 0 for m in greedy_matching(adjacency, 2)) == 1
    assert sorted(maximum_matching(adjacency, 2)) == [0, 1]


def test_maximum_matching_on_a_long_chain():
    n = 400                                   # each point fits its own box and the next: needs long augmenting paths
    adjacency = [[i, i + 1] if i + 1 < n else [i] for i in range(n)]
    adjacency = adjacency[::-1]
    assert sum(m >= 0 for m in maximum_matching(adjacency, n)) == n


def test_matching_never_uses_a_box_twice():
    rng = np.random.default_rng(0)
    for _ in range(30):
        adjacency = [sorted(set(rng.integers(0, 12, rng.integers(0, 4)).tolist())) for _ in range(15)]
        m = maximum_matching(adjacency, 12)
        used = [v for v in m if v >= 0]
        assert len(used) == len(set(used))
        assert all(v in adjacency[i] for i, v in enumerate(m) if v >= 0)
        assert len(used) >= sum(v >= 0 for v in greedy_matching(adjacency, 12))


def test_score_counts():
    boxes = [[0, 0, 10, 10], [20, 0, 10, 10], [40, 0, 10, 10]]
    s = score([[5, 5], [6, 6], [25, 5], [100, 100]], boxes)        # two points in one box, one stray, one box missed
    assert (s.tp, s.fp, s.fn) == (2, 2, 1)
    assert s.precision == pytest.approx(0.5)
    assert s.recall == pytest.approx(2 / 3)
    assert s.f1 == pytest.approx(2 * 2 / (2 * 2 + 2 + 1))
    assert s.count_error == pytest.approx(1 / 3)


def test_score_with_nothing():
    assert score(np.zeros((0, 2)), np.zeros((0, 4))).f1 == 0.0
    s = score(np.zeros((0, 2)), [[0, 0, 5, 5]])
    assert (s.tp, s.fp, s.fn) == (0, 0, 1) and s.count_error == -1.0


def test_pass_marks():
    assert (PASS_F1, PASS_COUNT_ERROR) == (0.90, 0.10)
    assert passes(Score(tp=95, fp=5, fn=5))
    assert not passes(Score(tp=85, fp=15, fn=15))                  # F1 0.85
    assert not passes(Score(tp=100, fp=13, fn=0))                  # F1 0.94, but 13% too many


# ---------- detection ----------

@pytest.mark.parametrize("radius", [5, 9, 20, 36])
def test_the_same_settings_work_at_every_plant_size(radius):
    img, centres, boxes = field(width=radius * 100, height=radius * 46, radius=radius, rows=(radius * 12, radius * 32), seed=radius)
    d = detect(img, Params())
    s = score(d.points, boxes)
    assert (s.fp, s.fn) == (0, 0), (radius, s)
    # The plant size is measured, not given. A drawn disc gains a soft edge, which matters most when it is small.
    assert d.size == pytest.approx(np.sqrt(np.pi) * radius, rel=0.25 if radius < 8 else 0.12)


def test_points_land_on_the_plants():
    img, centres, _ = field(seed=3)
    d = detect(img, Params())
    for x, y in d.points:
        assert np.hypot(centres[:, 0] - x, centres[:, 1] - y).min() < 2.0


def test_touching_plants_are_split():
    img, centres, boxes = field(seed=4, radius=12, pairs=10)
    merged = detect(img, Params(split=1e9))                                   # splitting switched off
    assert score(merged.points, boxes).fn == 10
    d = detect(img, Params())
    s = score(d.points, boxes)
    assert (s.fp, s.fn) == (0, 0)
    assert d.merged_share > 0.2


def test_black_padding_is_not_a_plant():
    img, _, boxes = field(seed=5, padding=120)
    s = score(detect(img, Params()).points, boxes)
    assert (s.fp, s.fn) == (0, 0)


def test_a_picture_with_no_plants():
    img = np.full((200, 300, 3), (92, 118, 142), np.uint8)
    assert len(detect(img, Params()).points) == 0
    assert len(detect(np.zeros((50, 50, 3), np.uint8), Params()).points) == 0


def test_plant_area_ignores_specks_and_is_not_dragged_by_merged_blobs():
    areas = np.array([100] * 40 + [5] * 300 + [900])
    assert plant_area_of(areas, 0.25) == 100


def test_measure_reports_the_four_quantities():
    img, _, _ = field(seed=6)
    m = measure(detect(img, Params()))
    assert set(m) == {"separation", "size", "merged", "green"}
    assert m["separation"] > 2 and 0 < m["green"] < 0.2 and m["merged"] == 0.0


# ---------- rows ----------

@pytest.mark.parametrize("angle", [0.0, 7.5, -14.0])
def test_rows_are_found_at_an_angle_and_weeds_are_dropped(angle):
    img, centres, boxes = field(seed=7, angle=angle, weeds=25, height=600, rows=(200, 400))
    plain_run = detect(img, Params())
    # Six of these 25 scattered weeds happen to line up at one angle, which is why a row must hold half as many
    # plants as the strongest row here. How strict to be on real fields is one of the tuned settings.
    with_rows = detect(img, Params(rows=True, row_min=0.5))
    assert score(plain_run.points, boxes).fp == 25                           # every weed is counted without rows
    s = score(with_rows.points, boxes)
    assert (s.fp, s.fn) == (0, 0)
    assert with_rows.off_rows == 25
    assert len(with_rows.rows["offsets"]) == 2
    assert with_rows.rows["angle"] == pytest.approx(angle, abs=0.5)


def test_too_few_points_means_no_row_filter():
    pts = np.array([[10.0, 10.0], [50.0, 80.0], [90.0, 20.0]])
    rows = find_rows(pts, 10.0)
    assert rows == {}
    assert near_rows(pts, rows, 5.0).all()


# ---------- the dataset's names and the split ----------

def _session(crop, name):
    from pathlib import Path
    return Session(crop, name, Path(name), Path(name + ".json"))


def test_names_are_read_into_stage_and_site():
    s = _session("sunflower", "1_terres_inovia_2019_1")
    assert (s.stage, s.site) == (1, "terres_inovia")
    assert _session("sunflower", "3_rivière_2017_1").site == "riviere"
    assert plain("rivière") == "riviere"


def test_the_split_keeps_a_site_on_one_side():
    names = {
        "maize": ["1_b_2019_1", "2_a_2019_1", "3_c_2016_1", "3_a_2016_2"],
        "sugarbeet": ["1_z_2018_1"],
        "sunflower": ["1_m_2019_1", "2_m_2019_3", "3_n_2017_1"],
    }
    ss = [_session(c, n) for c, lst in names.items() for n in lst]
    split = split_of(ss)
    assert split["maize/2_a_2019_1"] == split["maize/3_a_2016_2"] == "tune"      # site a: position 0
    assert split["maize/1_b_2019_1"] == "held-out"                               # site b: position 1
    assert split["maize/3_c_2016_1"] == "tune"
    assert split["sugarbeet/1_z_2018_1"] == "tune"
    assert split["sunflower/1_m_2019_1"] == split["sunflower/2_m_2019_3"] == "tune"
    assert split["sunflower/3_n_2017_1"] == "held-out"
