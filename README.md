# exg-plant-counter

[![tests](https://github.com/MUGHEES-V/exg-plant-counter/actions/workflows/test.yml/badge.svg)](https://github.com/MUGHEES-V/exg-plant-counter/actions/workflows/test.yml)

Counts crop plants in drone pictures with a vegetation index and plain image processing. There is no neural network in it and nothing to train. Where plants stand apart it counts them well: F1 between 0.955 and 0.986 on the five best of 11 held-out sessions of a public dataset, with the count within 6%. I froze the settings before the held-out part was run, and this page reports everything that came out, including where the method stops working and how to tell beforehand.

![Young sugar beet on bare soil, the excess-green index as a grey picture, the plant mask outlined with a red dot on every plant, and the dataset's boxes; then later sugar beet with plants touching along the row, where most boxes have no dot](media/clip.gif)

Made by [`tools/clip.py`](tools/clip.py) from the same two pictures and settings as the pictures below, in this order: the cut-out, the excess-green index as the package computes it (stretched for display, brighter is greener), the cyan plant mask and the red dots, then the dataset's white boxes; the same for the later sugar beet, where most boxes have no dot. The pace is set for reading, not the speed of the tool.

| Young sugar beet: 111 of 114 plants found | Later sugar beet: 34 of 80 plants found |
|---|---|
| ![Young sugar beet plants on bare soil, each with one dot](media/works.jpg) | ![Larger sugar beet plants touching along the row, most without a dot](media/fails.jpg) |

Red dots are detections, the cyan outline is the plant mask, white boxes are the dataset's labels. Both pictures are cut-outs from held-out sessions (`sugarbeet/1_memmie_2017_1` and `sugarbeet/3_charmont_2018_2`); the counts are for the whole picture each cut-out comes from.

## The result in one table

Dataset: UAVmulticrop (David et al. 2021), 27 sessions of maize, sugar beet and sunflower. A session passes when F1 is at least 0.90 and the count is within 10% of the labelled count. I set those two marks before the first run.

| | Sessions | Pictures | Plants | Index: sessions that pass | Index and rows: sessions that pass |
|---|--:|--:|--:|--:|--:|
| Held-out sessions | 11 | 68 | 6,770 | 6 of 11 | 7 of 11 |
| Tuning sessions | 16 | 121 | 9,352 | 4 of 16 | 5 of 16 |

Where plants stand apart, the index is enough: on the five best held-out sessions F1 is between 0.955 and 0.986 and the count is within 6%, with nothing trained. Where plants touch along the row it is not: on the two worst sessions it finds a third to a half of the plants. The rest of this page is about telling the two cases apart before labelling anything.

The held-out sessions turned out easier than the tuning sessions. Three of them are sugar beet at the earliest stage, which all pass, and the tuning side has no sugar beet at that stage. I wrote that weakness of the split down before the run. Do not read 7 of 11 as "works on two fields in three".

## How it counts

1. **Index.** For each pixel, the excess-green index `2g - r - b` on colours scaled to sum to one. Black padding and very dark pixels are left out of every statistic.
2. **Threshold.** Soil is the bulk of the picture, so the threshold is set from the soil: its median plus three robust standard deviations, and never less than 0.05 above the median.
3. **Plant size.** The typical plant area is measured from the blobs themselves, without labels. Every later size is a multiple of it, so no setting is in pixels apart from a 4-pixel speck filter.
4. **Clean-up and split.** Blobs under 0.3 plant areas are dropped. Blobs over 1.8 plant areas are split with a watershed on the distance transform.
5. **Rows (optional).** The sowing direction and the rows are found from the detections, and detections off the rows are dropped. This is the "index and rows" variant.

One set of settings for all three crops, chosen by a grid search on the tuning sessions (`tools/tune.py`, 129 settings tried). The chosen values are in [`exgcount/frozen.json`](exgcount/frozen.json).

## How it was tested

The order matters, so it is in the commit history:

1. [`PROTOCOL.md`](PROTOCOL.md), the detector and the scoring were committed before the detector had run on any picture of the dataset. The protocol fixes the split, the pass marks and the scoring, and says what I had already seen.
2. The split is by site name only: sites at even positions in the alphabet are for tuning, the others are held out. No held-out session is from a site I tuned on.
3. Settings and the rule below were chosen on the 16 tuning sessions and committed.
4. The 11 held-out sessions were run once. No setting and no line of the detector, the scoring or the rule was changed afterwards.

One thing weakens the word "held-out": before I wrote the split I had looked at one picture of `sugarbeet/3_charmont_2017_1` with its boxes drawn, and that session landed on the held-out side. I had no detection result for it. The protocol lists everything I had seen.

Scoring: a detection is one point. It is right when it lies inside a labelled box, and each box can be claimed once. Points and boxes are paired by a maximum matching, because neighbouring boxes overlap.

## Held-out sessions

Sorted by F1 of the index-and-rows variant. "Count" is (detected - labelled) / labelled.

| Session | Pictures | Plants | Index: F1 | count | | Index and rows: precision | recall | F1 | count | | Rule said |
|---|--:|--:|--:|--:|---|--:|--:|--:|--:|---|---|
| `sugarbeet/1_memmie_2017_1` | 6 | 667 | 0.986 | -1.8% | pass | 0.995 | 0.978 | 0.986 | -1.8% | pass | pass |
| `sugarbeet/1_charmont_2018_1` | 7 | 556 | 0.980 | -1.1% | pass | 0.995 | 0.973 | 0.984 | -2.2% | pass | pass |
| `sugarbeet/2_memmie_2017_2` | 6 | 679 | 0.974 | -1.0% | pass | 0.979 | 0.969 | 0.974 | -1.0% | pass | pass |
| `sugarbeet/1_memmie_2018_1` | 6 | 602 | 0.964 | -0.2% | pass | 0.968 | 0.964 | 0.966 | -0.5% | pass | pass |
| `maize/1_thenay_2017_1` | 6 | 617 | 0.972 | -2.3% | pass | 0.985 | 0.927 | 0.955 | -5.8% | pass | pass |
| `maize/3_menainville_2016_1` | 6 | 620 | 0.905 | +5.3% | pass | 0.938 | 0.923 | 0.930 | -1.6% | pass | fail |
| `maize/2_pleinefougeres_2019_1` | 2 | 504 | 0.879 | +1.8% | **fail** | 0.936 | 0.873 | 0.903 | -6.8% | pass | fail |
| `maize/2_castetis_2019_1` | 5 | 575 | 0.859 | -10.1% | **fail** | 0.951 | 0.812 | 0.876 | -14.6% | **fail** | fail |
| `sunflower/3_riviere_2017_1` | 8 | 634 | 0.736 | +11.8% | **fail** | 0.742 | 0.776 | 0.759 | +4.6% | **fail** | fail |
| `sugarbeet/3_charmont_2017_1` | 8 | 669 | 0.693 | -46.5% | **fail** | 0.994 | 0.519 | 0.682 | -47.8% | **fail** | fail |
| `sugarbeet/3_charmont_2018_2` | 8 | 647 | 0.506 | -65.5% | **fail** | 0.986 | 0.328 | 0.492 | -66.8% | **fail** | fail |

Over all 68 held-out pictures together, index and rows: precision 0.946, recall 0.817. The detector is rarely wrong about what it marks and often misses plants. The row filter raises precision a little and costs a little recall.

## Tuning sessions

These were used to choose the settings, so they flatter the method if anything. They are here because they show more of the failures.

| Session | Pictures | Plants | Index: F1 | count | | Index and rows: precision | recall | F1 | count | | Rule said |
|---|--:|--:|--:|--:|---|--:|--:|--:|--:|---|---|
| `maize/3_nerac_2016_1` | 8 | 594 | 0.946 | -1.4% | pass | 0.970 | 0.934 | 0.952 | -3.7% | pass | fail |
| `sunflower/1_terres_inovia_2019_1` | 4 | 385 | 0.948 | -6.0% | pass | 0.986 | 0.919 | 0.952 | -6.8% | pass | pass |
| `sugarbeet/2_bucy_2017_1` | 7 | 634 | 0.930 | -10.4% | **fail** | 0.984 | 0.882 | 0.930 | -10.4% | **fail** | fail |
| `sunflower/2_auzeville_2018_1` | 3 | 596 | 0.929 | -7.4% | pass | 0.969 | 0.893 | 0.929 | -7.9% | pass | pass |
| `maize/1_hermine_2019_1` | 4 | 542 | 0.911 | +8.1% | pass | 0.918 | 0.930 | 0.924 | +1.3% | pass | pass |
| `sunflower/1_auzeville_2019_1` | 12 | 578 | 0.888 | -6.4% | **fail** | 0.990 | 0.856 | 0.918 | -13.5% | **fail** | fail |
| `maize/2_blois_2019_1` | 7 | 579 | 0.868 | +10.2% | **fail** | 0.928 | 0.889 | 0.908 | -4.2% | pass | fail |
| `maize/3_villedieu_2016_1` | 6 | 716 | 0.869 | -5.3% | **fail** | 0.912 | 0.839 | 0.874 | -8.0% | **fail** | fail |
| `sunflower/1_auzeville_2019_2` | 12 | 640 | 0.838 | -4.7% | **fail** | 0.921 | 0.816 | 0.865 | -11.4% | **fail** | fail |
| `maize/1_selommes_2019_1` | 7 | 510 | 0.713 | +61.4% | **fail** | 0.833 | 0.851 | 0.842 | +2.2% | **fail** | fail |
| `sunflower/2_auzeville_2019_3` | 12 | 657 | 0.815 | -23.6% | **fail** | 0.940 | 0.711 | 0.809 | -24.3% | **fail** | fail |
| `sugarbeet/2_etienne_2017_1` | 6 | 635 | 0.793 | -26.1% | **fail** | 0.932 | 0.674 | 0.782 | -27.7% | **fail** | fail |
| `sunflower/3_auzeville_2019_5` | 12 | 565 | 0.736 | -32.6% | **fail** | 0.968 | 0.595 | 0.737 | -38.6% | **fail** | fail |
| `sunflower/2_auzeville_2019_4` | 12 | 603 | 0.746 | -24.4% | **fail** | 0.869 | 0.637 | 0.735 | -26.7% | **fail** | fail |
| `sunflower/3_auzeville_2018_2` | 3 | 560 | 0.492 | +168.2% | **fail** | 0.426 | 0.896 | 0.578 | +110.4% | **fail** | fail |
| `sugarbeet/3_bucy_2017_2` | 6 | 558 | 0.408 | -74.4% | **fail** | 1.000 | 0.174 | 0.296 | -82.6% | **fail** | fail |

## Where it fails, and why

From overlays of failing tuning sessions, and the held-out picture at the top:

- **Plants that touch.** Once leaves meet along the row, a blob is a chain of plants. The typical plant area is measured from the blobs, so it comes out as several plants, the split never triggers, and real single plants fall under the size floor. This is the sugar beet at the bottom of both tables. Counts there are 47% to 83% short.
- **Hard shadow.** Under low sun a plant breaks into separate leaves. The measured plant is then one leaf and every plant is counted several times. `sunflower/3_auzeville_2018_2` counts 110% too many.
- **Weeds.** Anything green off the rows is counted by the index variant. `maize/1_selommes_2019_1` goes from 61% too many to 2% too many with the row filter, though its F1 still misses the mark. A weed inside a row is counted by both variants.

The first number in a session name goes with plant size in this dataset (my reading of the pictures, not something I took from the paper). Sessions that pass, index and rows:

| First number in the session name | Held-out sessions | Tuning sessions |
|---|--:|--:|
| 1 | 4 of 4 | 2 of 5 |
| 2 | 2 of 3 | 2 of 6 |
| 3 | 1 of 4 | 1 of 5 |

Small plants help, and they are not enough on their own: three of the five tuning sessions marked 1 still fail.

## The measure-first rule

What I wanted from this repo was a way to tell, before labelling anything, whether the index will do on a new set of pictures. `exgcount measure` takes four measurements that need no labels: how far apart plant and soil sit on the index, the plant size in pixels, the share of green area in merged blobs, and the share of detections off the rows.

A rule of one or two thresholds was fitted on the 16 tuning sessions by a fixed search (`tools/fit_rule.py`) and frozen with the settings. It came out as: **merged share at most 0.296 and off-row share at most 0.067**.

| Held-out sessions | Passed | Failed |
|---|--:|--:|
| Rule said pass | 5 | 0 |
| Rule said fail | 2 | 4 |

Right on 9 of 11. Saying "pass" every time would be right on 7 of 11, and saying "fail" every time on 4 of 11.

How much weight this carries:

- Eleven sessions is a small sample, and the five sessions it said would pass are the five easiest ones in the table.
- Before the held-out run I checked the rule on the tuning side by leaving one site out at a time and fitting on the rest. It was right on 6 of 16, worse than always saying "fail" (11 of 16). I wrote in the protocol that I expected little. The held-out table is better than that check predicted, and one good table does not cancel the bad check.
- On the 16 sessions it was fitted on, the rule is right on 14. That number is a fit, not a test.
- In both tables the rule was never wrong when it said "pass" (5 of 5 held-out, 3 of 3 on the sessions it was fitted on). Its mistakes were all fields it warned about that passed anyway.
- The rule sits close to its edge exactly where the method is worst. Once a canopy has fully closed, the measured "plant" is a whole chain, nothing is larger than 1.8 of it, and the merged share reads low again. I saw this after the held-out run: on all eight pictures of `sugarbeet/3_charmont_2018_2` the merged share is 0.332 and the rule says "fail", but on the first three alone it is 0.276 and the rule says "pass", for a session where two plants in three are missed. The plant size it prints (82, 101 and 231 pixels on those three) is the better warning there, and the rule does not use it.

I would use `exgcount measure` as a warning light for merged canopy and weeds, read the plant size it prints as well, and still check a handful of plots by hand before trusting a count.

## Use it

```
pip install -e .
exgcount count plot.png --out out/ --rows
exgcount measure plot1.png plot2.png plot3.png
```

`count` writes into the output folder:

- `plants.csv`: one row per plant with its position and size in pixels;
- `plants.geojson`: one point per plant, for a GIS;
- `plants.coco.json`: COCO keypoints over 1024-pixel tiles, to correct the points in an annotation tool (`--tiles` also writes the tile pictures);
- `overlay.jpg`: the picture with the mask and the points drawn on it.

If a world file sits next to the picture (`plot.pgw` for `plot.png`), the CSV and the GeoJSON also carry map coordinates. Without `--rows` the index variant is used.

## Run it again

```
pip install -e ".[dev]"
pytest                                               # 44 tests, no dataset needed
python tools/download.py data/                       # 844 MB from Zenodo, checksum verified
python tools/evaluate.py --data data/UAVmulticrop --split held-out --out results/held_out.json
python tools/tables.py                               # the tables on this page
```

To redo the tuning and the rule fit as well, which overwrites the frozen file:

```
python tools/tune.py --data data/UAVmulticrop --out results/tuning.json
python tools/evaluate.py --data data/UAVmulticrop --split tune --params results/tuning.json --out results/tune.json
python tools/fit_rule.py --tune results/tune.json --params results/tuning.json --out exgcount/frozen.json
```

`tools/examples.py` makes the two pictures in the table, and `tools/clip.py --data data/UAVmulticrop --out media/clip.gif` makes the clip (it needs Pillow and ffmpeg). The result files behind every number here are in [`results/`](results/).

## What was run

December 2026, on Windows 11 with Python 3.12, NumPy 2.5.5 and OpenCV 5.1.0.

- The grid search on the 16 tuning sessions, the scoring of the tuning side with the chosen settings, the rule fit, and one run on the held-out side. The outputs are in `results/` as written by the tools.
- 44 tests on drawn fields: the index, the threshold, the split of touching plants, the row finder, the matching, the exports, the rule and both commands. They run on Python 3.10 and 3.13 on every push.

What was not run:

- No neural network, so there is no comparison with one. The authors of the dataset report in their abstract that deep learning generally did better than their handcrafted method. This repo can say where the index met my pass marks. It cannot say a network was unnecessary anywhere.
- Georeferencing and tiling are tested on drawn pictures with a made-up world file only. The dataset's pictures are plot cut-outs with no map position, so I have not run a whole georeferenced field map through it and I quote no speed for one.

## Limits

- 27 sessions, 11 of them held out, and only one held-out sunflower session.
- The scoring is lenient: a point anywhere inside a box counts. It says a plant was found, not that its centre is well placed.
- Weeds have no labels in the dataset. A detection on a weed off the rows counts as wrong; a weed inside a labelled box would count as right.
- The label files hold 16,122 boxes in 189 pictures. The paper's abstract gives 16,247 plants. I do not know where the difference comes from and I use what the files hold.
- The pass marks are mine. A grower who needs the count within 5% would pass fewer sessions.

## Credits and licence

The code is under the MIT licence.

The dataset is not in this repo. It is UAVmulticrop by Etienne David and co-authors: "Plant detection and counting from high-resolution RGB images acquired from UAVs: comparison between deep-learning and handcrafted methods with application to maize, sugar beet, and sunflower crops", bioRxiv 2021, [doi:10.1101/2021.04.27.441631](https://doi.org/10.1101/2021.04.27.441631). The data is on Zenodo, [record 4890370](https://zenodo.org/records/4890370), under CC BY 4.0.

The two pictures and the clip in `media/` are cut-outs of pictures from that dataset with my detections and the dataset's boxes drawn on them (changes: cropped, scaled, recompressed as JPEG or GIF, index picture, annotations and captions added). They stay under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) with the same credit.

The excess-green index is from Woebbecke, Meyer, Von Bargen and Mortensen, "Color indices for weed identification under various soil, residue, and lighting conditions", Transactions of the ASAE 38(1), 259-269, 1995, [doi:10.13031/2013.27838](https://doi.org/10.13031/2013.27838).
