# Protocol

Written on 8 December 2026, before the detector was run on any picture of the dataset. The commit that adds this file holds no result. Anything that changed afterwards is listed at the end, next to the first result and never in place of it.

## The data

UAVmulticrop, the dataset of David et al. (2021), Zenodo record 4890370, CC BY 4.0. By the label files it holds 27 sessions, 189 pictures and 16,122 labelled plants: 9 sessions each of maize, sugar beet and sunflower. Each picture is one plot cut out of a drone photo, often rotated, with black padding around it. Each plant in the sown rows has a box. Weeds have none.

## What I had already seen

Before writing this I had:

- computed, for every session, the number of pictures and plants, the median box size, how often a box centre lies in another box, and the share of padding and dark pixels;
- computed a first greenness statistic inside and outside the boxes for two pictures of each session (it was wrong, because it counted the padding as soil, and I do not use it);
- looked at three pictures with their boxes drawn: `maize/1_selommes_2019_1`, `maize/3_nerac_2016_1` and `sugarbeet/3_charmont_2017_1`. The third is in the held-out set.

From this I knew that the first number in a session name goes with plant size, that weeds are unlabelled, and that plant sizes run from about 25 to about 115 pixels. I had no detection result of any kind.

## The split

By names only. Within each crop the site names are sorted alphabetically. Sites at positions 0, 2, 4 and so on are for tuning. Sites at positions 1, 3, 5 and so on are held out. All sessions of a site go the same way, so no held-out session comes from a site I tuned on. The code is `split_of` in `exgcount/dataset.py`.

This gives 16 tuning sessions and 11 held-out sessions. Two weaknesses are visible already: the held-out set has one sunflower session, and the tuning set has no sugar beet at stage 1.

## The two variants

1. **Index**: excess-green index, threshold, clean-up, watershed split of blobs larger than 1.8 plant areas. No knowledge of rows.
2. **Index and rows**: the same, then only the detections on the sown rows are kept. Rows are found from the detections themselves.

One set of settings for all three crops. Every size setting is relative to the plant size measured from the picture, so nothing is given in pixels except a 4-pixel speck filter.

## Tuning

Only on the 16 tuning sessions. A grid search (`tools/tune.py`, the grid is in that file) picks the settings with the highest F1 averaged over the tuning sessions, first for the index variant, then the two row settings on top of it. No setting is chosen per crop or per session.

## Scoring

A detection is one point. It is right when it lies inside a labelled box, edges included, and each box can be claimed by one detection only. Points and boxes are paired by a maximum matching, because neighbouring boxes overlap. Per session, over all its pictures:

- precision, recall and F1;
- count error: (detected - labelled) / labelled.

## Pass marks

A session passes when F1 is at least 0.90 and the count is within 10% of the labelled count. Both must hold.

I report how many held-out sessions pass, per variant, and every session's numbers. I do not report an average in place of that.

## The measure-first check

The repo's claim is that a few label-free measurements of a picture set can tell you beforehand whether the index will be enough. The measurements are: how far apart plant and soil sit on the index, the plant size in pixels, the share of green area in merged blobs, and the share of detections off the rows.

After tuning I will fit a rule on the 16 tuning sessions that says "the index and rows variant will pass" or "it will not", using those measurements only. The rule is frozen with the settings. On the held-out sessions I report a table of four counts: predicted pass or fail against actual pass or fail. Eleven sessions is a small sample and I will say so.

Known hole: a weed growing inside a sown row looks like a plant to every measurement here.

## The held-out run

Run once, after the settings and the rule are committed. No tuning by hand on any held-out session. If I change anything after seeing the held-out result, the first result stays in the README and the change is reported beside it.

## What this does not test

No neural network is run. The authors of the dataset report that deep learning generally did better than their handcrafted method. This repo can say whether the index met the pass marks, session by session. It cannot say a network was unnecessary.

## Changes after this was written

### 8 December 2026, after tuning and before the held-out run

Nothing above was changed. These are the details that were open, and what I saw on the tuning sessions before freezing.

**The detector stayed as tuned.** With the chosen settings the index variant passes 4 of the 16 tuning sessions and the index-and-rows variant passes 5. I looked at overlays of the first picture of four failing tuning sessions (`sugarbeet/3_bucy_2017_2`, `sunflower/2_auzeville_2019_4`, `sunflower/3_auzeville_2018_2`, `maize/1_selommes_2019_1`). Two things go wrong: where the canopy has closed along the row the blobs are chains of plants, so the measured plant size is several plants; and under hard shadow a plant breaks into several blobs. Both come from measuring plant size from the blobs. I did not try a fix. The settings are the ones the grid search returned.

**The shape of the rule.** One or two conditions, each a threshold on one of the four measurements named above. Thresholds are midpoints between neighbouring tuning values. More separation, less merging and fewer detections off the rows count as better, and plant size may go either way. The rule with the most tuning sessions right wins; ties go to fewer conditions, then to the thresholds furthest from any tuning session. The code is `tools/fit_rule.py`.

The code also measures green cover. A first fit included it by mistake. It is not in the list above, so I took it out and fitted again. The rule from that first fit (plant size at most 46.8 pixels and green cover at most 7.8%) is not used anywhere.

**The fitted rule.** Merged share at most 0.296 and share of detections off the rows at most 0.067. On the 16 tuning sessions it is right 14 times. Always saying "will not pass" is right 11 times.

**What I expect on the held-out sessions.** Not much. When I leave one site out at a time and fit the rule on the rest, it is right on 6 of the 16 sessions, which is worse than always saying "will not pass". So the 14 of 16 is mostly a fit to these 16 sessions. I am freezing the rule as fitted anyway, because the protocol says to, and the held-out table will show whether the claim stands.

**Other comparisons I ran on the tuning sessions.** A one-condition rule and leaving one session out at a time, both with green cover still in the list: one condition was right on 9 of 16 with a site left out and 13 of 16 with a session left out; two conditions on 5 and 6. I did not use these to choose the rule's shape. The shape is the one described above.

**Where the frozen values are.** `exgcount/frozen.json` holds the settings of both variants and the rule. `tools/evaluate.py` reads it and prints the four-count table itself. On the tuning side it reproduces the 14 of 16.
