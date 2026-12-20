# Dataset audit (10 Dec 2026)

Every image's true size was read from its file header and every label was parsed in the dataset's own format
(`data_prep/audit_datasets.py`; raw numbers in `test_runs/audit/audit.json`). Raw datasets and the test set were
scanned completely; the large tiled folders were sampled (1,000-1,500 tiles per split) for person sizes, while the
leak check used every file name.

## Resolutions (exact)

| Dataset | Images | Resolution |
|---|---|---|
| VisDrone train (raw) | 6,471 | 11 sizes: 1400x1050 (2,498), 1400x788 (1,299), 2000x1500 (772), 1360x765 (743), 1916x1078 (537), 1920x1080 (339), 960x540 (250), 1398x1048 (30), 1344x756, 1389x1042, 480x360 (1 each) |
| VisDrone val (raw) | 548 | 1360x765 (408), 960x540 (121), 1920x1080 (19) |
| HERIDAL (raw, Roboflow "v2 yolo_non_412", no resize) | 1,546 | 4000x3000, all |
| SARD (Kaggle = Roboflow "Sard v17 TILES_3x3") | 4,041 train + 1,115 valid + 570 test | 640x640, all: 640x360 tiles of the original frames, **stretched** |
| UAV-SAR test | 300 | 1920x1080, all (filmed in 4K) |
| visdrone_tiled (current training) | 27,795 train / 2,546 val | 640x640, plus 640x540 from 960x540 frames |
| heridal_val15 (current training) | 3,434 train / 636 val | 640x640 |
| sard (current training) | 4,041 train / 570 val | 640x640 (stretched) |

## People: size and shape

| Dataset | People | Height mean / p10 / p50 / p90 (px) | Width p50 | Height:width p50 |
|---|---|---|---|---|
| VisDrone train (raw) | 106,396 | 29 / 11 / 24 / 54 | 13 | 1.95 |
| VisDrone val (raw) | 13,969 | 28 / 12 / 25 / 47 | 12 | 2.20 |
| HERIDAL (raw) | 2,892 | 65 / 39 / 60 / 94 | 60 | 1.00 (straight-down view) |
| SARD train (as downloaded) | 5,229 | 95 / 43 / 82 / 160 | 36 | 2.41 (stretched) |
| SARD un-stretched | same | - / 24 / 46 / 90 | 36 | 1.35 |
| UAV-SAR test | 663 | 67 / 34 / 56 / 113 | 37 | 1.46 |

VisDrone median person height by original size (train): 1400x788 17 px, 960x540 20, 1400x1050 23, 1916x1078 23,
1920x1080 27, 1360x765 28, 1389x1042 32, 1398x1048 34, 2000x1500 36.

## Flags

1. **SARD is stretched.** Roboflow cut each frame into 3x3 tiles of 640x360 and resized them to 640x640 with
   "Stretch". People are 1.78x too tall (height:width 2.39; 1.35 after un-stretching, close to the test set's 1.46).
   Part of the stage-3 drop is explained by this. Fix: `data_prep/fix_sard.py`.
2. **SARD splits leak and one folder is unusable.** The current `sard/val` is Roboflow's test folder: 194 of its 197
   frames have a training frame within 2 frame numbers. Roboflow's `valid` folder (1,115 images) has no labels at all.
   30% of SARD boxes touch a tile edge (people cut by the 3x3 tiling). Fix: pool train + test, re-split by blocks of
   50 frames (`fix_sard.py`).
3. **HERIDAL splits leak.** `heridal_val15/val`: 147 of 151 source frames have a training frame within 2 numbers;
   the older `heridal/val`: 91 of 94. Fix: re-tile with `--group-regex` (bursts of 20 together).
4. **VisDrone people are small, and the size depends on the frame size.** Median 24 px against 56 px on the test set;
   22% of boxes (22,952) are under 8 px wide or tall. Fix: `data_prep/prep_visdrone.py` scales each size group to a
   median near 48 px (factor 1.33-2.0) and greys out people still under 8 px (3.5% after scaling).
5. **VisDrone ignored regions hide unlabelled people.** 8,813 ignored regions in train, 1,378 in val, left visible in
   the current tiles. Fix: greyed out by `prep_visdrone.py`.
6. **Half-visible people are labelled.** Current tiles keep boxes with only 40% inside the tile: 23-27% of HERIDAL tile
   boxes and about 7% of VisDrone tile boxes touch a tile edge. Fix: `tile_dataset.py --min-vis 0.7 --grey-dropped`
   (the cut-off parts that are not labelled are greyed out).
7. **Few negatives, and none from empty frames.** 36% of HERIDAL frames (561) contain nobody, but the tiler only keeps
   empty tiles from frames that have people. Fix: `--empty-ratio 0.5` (about 33% empty tiles) and
   `--empty-image-tiles 2` (hard negatives from empty frames).
8. **VisDrone labelling conventions (cannot be fixed by script).** Riders on bicycles and motorbikes are labelled as the
   vehicle, not as people; some people cut by the frame edge have no label. Minor for our scenes.
9. **VisDrone val shares 24 frame-name prefixes with train.** No near-copies were found (0 within 2 frame numbers);
   probably the naming scheme, but check before using VisDrone val to choose checkpoints.
10. **Label files are otherwise clean.** No malformed lines, out-of-range boxes or wrong class ids in any YOLO set;
    HERIDAL's CSV sizes match the images.

## Size matching (target: median about 45-60 px, inside the 30-80 px band)

| Source | Now (median) | After fix | How |
|---|---|---|---|
| VisDrone | 24 px | 46 px train / 48 px val in the tiles (measured; p10 22-24, p90 87-94). `prep_visdrone.py` itself reports 44 / 46 px | Per-size factor 1.33-2.0 (`prep_visdrone.py`), cap 2.0 |
| HERIDAL | 60 px | 59 px train / 60 px val (measured) | Unchanged (scale 1.0) |
| SARD | 82 px, stretched | 45 px train / 61 px val (measured), true shape | Resize tiles to 640x360 (`fix_sard.py`) |
| UAV-SAR test | 56 px (30 m: 39-53) | - | Reference |
| Okutama test | - | 113 px median at 4K (p10 73, p90 163) | Above the 30-80 px band: needs the `--width` resolution sweep, not full-width inference |

Ultralytics' scale augmentation (+-50%) covers the remaining spread. The 2x cap keeps upscaled VisDrone frames from
getting too soft; the cost is a softer image than a real 4K frame and about 4x more tiles for the upscaled groups
(the mix lists sample a fixed number of tiles, so training time does not grow).

## Measured after the rebuild (10 Dec)

All rebuilt sets were audited with `data_prep/audit_datasets.py` (large tile sets sampled at 1,500 tiles per split;
`sard_fixed`, `heridal_v2` val and `okutama_test` scanned completely). Raw numbers: `test_runs/audit/audit.json`.

| Dataset | Split | Tiles with people + empty | Median person height (p10 / p90 px) | Leak check |
|---|---|---|---|---|
| visdrone_sized (prep summary) | train / val | 6,089 / 538 frames (382 / 10 empty frames skipped) | 44 / 46 px | - |
| visdrone_tiled_v2 | train | 39,487 + 17,860 | 46 px (22 / 94) | - |
| visdrone_tiled_v2 | val | 4,243 + 1,499 | 48 px (24 / 87) | 0 near-copies; min gap 100 frames |
| heridal_v2 | train | 2,959 + 2,513 | 59 px (38 / 93) | - |
| heridal_v2 | val | 404 + 295 | 60 px (43 / 87) | 0 shared 20-frame blocks |
| sard_fixed | train | 4,143 tiles, 587 empty | 45 px (24 / 88) | - |
| sard_fixed | val | 468 tiles, 68 empty | 61 px (25 / 96) | 0 shared 50-frame blocks |
| okutama_test | test | 578 frames (99 empty), 2,827 people | 113 px (73 / 163) | - |

The VisDrone 44 px figure in the first version of this table was a prediction; the measured tile medians are 46 / 48 px.
561 of 1,546 HERIDAL images had no label file (treated as no people). `prep_visdrone.py` greyed 2,448 tiny people and
5,145 ignored regions in train (514 and 1,377 in val). The tiler greyed 24,118 (train) and 3,308 (val) partial or tiny
VisDrone people, and 451 in HERIDAL.

Remaining issues:
- **Adjacent frames across block edges.** The group-block splits never share a block, but a val block can sit right next to
  a train block. In `heridal_v2` val, 31 of 175 source frames are within 2 frame numbers of a train frame (min gap 1); in
  `sard_fixed` val, 10 of 153 (min gap 1). These are listed in `data_prep/val_exclude.txt` (excluded when the mix is built).
- **SARD cut boxes.** 1,596 of 5,385 train boxes (30%) still touch a tile edge.
- **SARD val median** is 61 px against 45 px in train (468 tiles); a mild mismatch.
- **VisDrone box counts.** `prep_visdrone.py` reports 66,704 people in train, while the tiler reports 102,689 boxes in
  for the same frames; not reconciled (the tiler may count boxes that prep greyed out).

## Training mix (`data_prep/build_mix.py`, seed 0, `datasets/mix_v1`)

| Source | Quota | Train tiles | Share | Empty % | Median person px | Val tiles |
|---|---|---|---|---|---|---|
| VisDrone (vd_) | 8,250 | 8,250 | 56.3% | 35.0% | 42 | 2,000 (random sample of 5,742, same 26.1% empty share) |
| HERIDAL (hd_) | 4,500 | 4,142 | 28.3% | 38.0% | 58 | 601 (98 excluded) |
| SARD (sd_) | 2,250 | 2,250 | 15.4% | 26.1% | 48 | 442 (26 excluded) |
| Total | 15,000 | 14,642 | | 34.5% | | 3,043 |

HERIDAL is 358 tiles short (only 2,959 people tiles exist and at most 8 tiles come from one source image); tiles are
never repeated to reach the exact 55/30/15. `--max-per-source 12` would give HERIDAL 4,326 (29.2%) and a total of
14,826, but the default of 8 was kept. Val excludes the 124 near-copy tiles in `data_prep/val_exclude.txt` (41 source
frames). Okutama frames kept by `--size-band 40 60` (labelled heights scaled to 1920 px wide): 193 of 578; at 30-80: 394.

## Okutama label check (21 Dec)

**Summary: 4 of the 10 test videos have labels attached to the wrong video frames. This is our conversion fault, not
an Okutama labelling fault.** `data_prep/okutama_to_yolo.py` counts the frames OpenCV decodes; in some videos OpenCV
returns fewer frames than the container holds, so the count falls behind the label frame numbers. It has not been fixed
and `datasets/okutama_test` has not been rebuilt.

### Shift check on the test frames (Jaanya; 40 frames per video, labels against detections)

`best_k` is a shift in **sampled** frames (1 per second). The script is not in the repo.

| video | hit@0 | dx (box widths) | dy (box heights) | spread (widths) | best_k | hit@best_k |
|---|---|---|---|---|---|---|
| 1.1.8 | 0.68 | 0.03 | 0.03 | 0.11 | 0 | 0.68 |
| 2.2.3 | 0.88 | 0.01 | 0.02 | 0.07 | 0 | 0.88 |
| 2.1.8 | 0.01 | 0.89 | -0.09 | 2.07 | 1 | 0.02 |
| 2.2.1 | 0.05 | 0.21 | -0.27 | 0.74 | 0 | 0.05 |
| 1.2.10 | 0.22 | -0.00 | 0.06 | 0.79 | 1 | 0.36 |
| 2.2.10 | 0.25 | 0.06 | -0.01 | 0.59 | 1 | 0.36 |

Overlays for 2.1.8 and 2.2.1 showed the detections on the people and the labels beside them, including people sitting
still. A constant shift, a scale-plus-shift fit and a per-frame shift were tried on the sampled frames; none fixed it.

**Decision: 2.1.8 and 2.2.1 are invalid for scoring** (`data_prep/okutama_invalid_videos.txt`).

### Follow-up: the shift is below one second

The check above could only move labels in whole seconds. Moving them in **video** frames (29.97 fps) against the raw
annotation files fits all four bad videos. Hit = share of labelled people with a detection (score >= 0.25) centred in
the box, `res1920` saved detections, all sampled frames.

| video | frames missing from the decode | hit at 0 | best shift (video frames) | hit at best shift |
|---|---|---|---|---|
| 1.1.8 | 0 | 0.76 | 2 | 0.76 |
| 1.1.9 | 0 | 0.73 | 0 | 0.73 |
| 1.2.1 | 0 | 0.90 | 0 | 0.90 |
| 1.2.10 | 20 | 0.52 | +20 | 0.97 |
| 1.2.3 | 2 | 0.80 | +2 | 0.88 |
| 2.1.8 | 14 | 0.08 | +14 | 0.81 |
| 2.1.9 | 0 | 0.83 | 0 | 0.83 |
| 2.2.1 | 21 | 0.10 | +20 | 0.86 |
| 2.2.10 | 18 | 0.43 | +19 | 0.88 |
| 2.2.3 | 0 | 0.97 | 0 | 0.97 |

The best shift matches the missing-frame count to within one frame. Frames drawn with the shifted raw boxes (2.1.8 and
2.2.1) put the boxes on the people.

What this means:
- 2.1.8 and 2.2.1 look recoverable by fixing the frame numbering. They stay excluded until the test set is rebuilt.
- **1.2.10 and 2.2.10 have the same fault and are still counted as valid.** They hold 1,010 of the 2,446 people in the
  8-video set. Their near-zero AP50 is largely label misalignment; it must not be read as a dense-crowd result.
- The other six videos are aligned (1.2.3 is 2 frames, 0.07 s, late).

### Other label faults

- Some people carry two boxes under two track ids in Okutama's own files (2.1.9, video frame 360, ids 16 and 17). The
  converter removes repeats only within one id. 131 of 2,827 test boxes (5%) overlap another at IoU >= 0.7; some of these
  may be real overlaps between two people. A second box on one person counts as a miss.
- Visual spot check: 3 frames from each of the 8 videos counted as valid. 1.2.10 and 2.2.10 showed offset boxes, the
  other six did not. This is a spot check, not a review of every frame.

## Commands to rebuild the training data

```bash
python data_prep/fix_sard.py                                  # -> datasets/sard_fixed (resumable)
python data_prep/prep_visdrone.py --split train               # -> datasets/visdrone_sized (resumable)
python data_prep/prep_visdrone.py --split val
python data_prep/tile_dataset.py --images datasets/visdrone_sized/images/train --labels datasets/visdrone_sized/labels/train \
    --dst datasets/visdrone_tiled_v2 --force-split train --min-vis 0.7 --grey-dropped --empty-ratio 0.5
python data_prep/tile_dataset.py --images datasets/visdrone_sized/images/val --labels datasets/visdrone_sized/labels/val \
    --dst datasets/visdrone_tiled_v2 --force-split val --min-vis 0.7 --grey-dropped --empty-ratio 0.5
python data_prep/tile_dataset.py --images datasets/raw/heridal/heridal/train --labels datasets/heridal_labels/train \
    --dst datasets/heridal_v2 --val-frac 0.15 --group-regex "([A-Za-z]+)_(\d+)_JPG" --group-block 20 \
    --min-vis 0.7 --grey-dropped --empty-ratio 0.5 --empty-image-tiles 2
python data_prep/audit_datasets.py --budget 150               # then re-audit the new folders
```
