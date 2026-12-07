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

None yet.
