# Handoff: object detection, part 1 (10 Dec - 19 Dec 2026)

This file gives Claude Code everything decided and found so far, so it can take over the object-detection
work. Read it fully before changing anything. The team's plan doc (with a day-by-day checklist tab) is at
https://claude.ai/artifact/GRbjAdYSNqZoargg5wMMSW; this file is self-contained.

> **Update 10 Dec (read first):** a full dataset audit is in `docs/dataset_audit.md` (exact resolutions, person sizes,
> 10 flags, size-matching plan, rebuild commands). New scripts: `data_prep/audit_datasets.py`, `prep_visdrone.py`
> (per-size VisDrone scaling, ignored regions and tiny people greyed), `fix_sard.py` (un-stretch SARD to 640x360,
> re-split by frame blocks; resumable), and new `tile_dataset.py` options (`--grey-dropped`, `--group-regex`,
> `--group-block`, `--empty-image-tiles`). Where section 6b disagrees with `docs/dataset_audit.md`, the audit wins.
> C2A is not downloaded; treat it as optional (tiny pasted people, 6-column labels); the mix may run without it.

## 1. Goal

Deliver **baseline v1**: one person detector we can trust and that runs on the drone computer.

- YOLO11s, 640 input, one class (0 = person), trained once on a clean, size-matched mix.
- Two thresholds chosen on validation data: scan (recall first) and drop (precision first).
- One locked inference setting and processing resolution for the scan drone.
- Exported to the drone computer (Jetson Orin with TensorRT FP16, or Raspberry Pi 5 + Hailo-8/8L with INT8; not decided yet).
- A model card: data and shares, package versions, seeds, thresholds, every number with its 95% interval.

**Trusted** means all of these pass:
1. Leak count 0 between train and val (no near-copies across splits).
2. No test frame used to choose anything (threshold, setting, checkpoint).
3. Every number has a 95% interval; two seeds show the run-to-run spread.
4. It holds on unseen scenes: Okutama-Action and every leave-one-dataset-out run.
5. Error crops reviewed; the main error type named.
6. On-device AP50 within 0.02 of the PC.
7. One command reproduces it: pinned versions, seeds, configs committed.

Out of scope until later parts: geotagging, tracking, survivor list, drop-drone guidance, routing.

## 2. Mission facts that shape detection

- Scan drones: camera 45 deg forward at 30 m, 4K recording, shutter 1/1000 s. Only the lower 2/3 of the frame is
  geotagged (the top third is 50-80 m away). Scanning finishes before drop drones launch, so scan inference
  does not need to be real time; live video to the ground station shares the same computer.
- Drop drones: downward camera, confirm at about 15 m, plain 640 inference, high threshold.
- Field: uneven ground, trees, overhead wires; up to 10 people or dummies in 10 ha; no external network.
- **We cannot film our own footage.** No water-specific dataset is used (team decision).

## 3. Repository state

- Remote: https://github.com/shreyansdeshp/JASNIDAR.git. The supercomputer run's results commit ("results r1",
  7a96797) is only on `origin/claude/eloquent-cannon-9n567f`. `main` has a stray gitlink `JASNIDAR` (the repo
  committed inside itself) pointing at that commit.
- Trained weights live on the lab PC under `runs/detect/{s1_visdrone,s2_heridal,s3_sard}/weights/best.pt`
  (path seen: `C:\Users\Admin\Downloads\nidar-syIT\JASNIDAR\runs\detect\...`). `runs/` is git-ignored.
- Datasets (git-ignored, under `datasets/`): `visdrone_tiled`, `heridal_val15`, `sard` (Roboflow 640 crops),
  `uavsar_test` (300 frames, 1920x1080, 663 people; names like `30m45d_frame12_jpg.rf.<hash>.jpg`).
- `configs/data_test.yaml` points at a missing `datasets/test`; should be `datasets/uavsar_test`, `images/test`.
- `requirements.txt` does not pin versions. `training/train_stages.py` on the results branch has `workers=0`.

## 4. Results so far (UAV-SAR test, results r1)

| Model | Mode | AP50 | 15m45d | 15m90d | 30m45d | 30m90d |
|---|---|---|---|---|---|---|
| COCO yolo11s | SAHI | 0.639 | 0.931 | 0.693 | 0.818 | 0.201 |
| s1 VisDrone | SAHI | 0.927 | 0.988 | 0.817 | 0.986 | 0.908 |
| s2 + HERIDAL | SAHI | 0.925 | 0.995 | 0.957 | 0.921 | 0.936 |
| s3 + SARD | SAHI | 0.891 | 0.969 | 0.959 | 0.892 | 0.822 |
| s1 VisDrone | plain 640 | 0.839 | 0.991 | 0.795 | 0.786 | 0.771 |
| s2 + HERIDAL | plain 640 | 0.655 | 0.977 | 0.960 | 0.390 | 0.411 |

s1 is the model to beat (best at 30m45d, the scan view). Best thresholds: s1 0.45, s2 0.70 (s2 scores everything higher).

## 5. Verified findings (do not re-litigate)

1. **SAHI merge bug.** SAHI replaces the chosen merge with NMS + IoU whenever the confidence threshold is below
   0.1 (log line "Switching postprocess type/metric to NMS/IOU"). Ours was 0.05, so every SAHI number above is NMS.
   Fixed in `testing/sahi_eval.py` with `force_postprocess_type=True`.
2. **HERIDAL was never upscaled** (tiles end at x3360/y2360, i.e. 4000x3000 at scale 1.0), despite `docs/datasets.md`.
3. **Person heights (median, px):** VisDrone tiles 27, HERIDAL tiles 57, SARD 80 (p90 154); test 30m90d 39,
   30m45d 53, 15m90d 87, 15m45d 111. HERIDAL's 30m45d drop is a viewpoint shift (nadir data), not size.
   Plain 640 collapses at 30 m because 1920 px frames shrink people to about 13-18 px.
4. **Validation splits leak:** 147 of 151 HERIDAL val source images and 194 of 197 SARD val images have a
   training image from the same burst or video within 2 frame numbers. `best.pt` and early stopping were chosen on
   inflated val. Spot-check a few pairs. Raw numbers: `test_runs/mom_stats.json`; plots: `test_runs/mom/`.
5. **Training curves:** s1 still slowly improving at epoch 50 (no overfit). s2 overfits after about epoch 20
   (val box/dfl loss flat then rising while train loss falls; mAP50 flat at about 0.93-0.94 on leaked val).
6. **Published baseline (0.965 mAP50, P 0.921, R 0.926; https://engrxiv.org/preprint/view/7303):** YOLOv8n,
   VisDrone then HERIDAL, trained at 960x960, no SAHI, all 300 frames, threshold not stated. Frames are 1 s apart
   (1 fps from 75 s clips). The fair comparison is our plain 1280; the 15 m rows of their table do not reconcile.
7. One-class confusion matrices are uninformative; ignore them.

## 6. Decisions

- Training mix (shares of tiles): VisDrone 45%, HERIDAL 25%, SARD 15%, C2A 15%. Stage-by-stage training is retired.
- Data rules: split by source group (burst, video, site), never per image; 30-40% empty tiles including tree crowns,
  shadows, logs, poles, roofs, debris; `--min-vis 0.7` with the cut-off part of a dropped box greyed out; grey out
  VisDrone ignored regions (category 0); scale each source so median person height lands in 30-80 px.
- Augmentation: Ultralytics defaults (keep scale aug on), `fliplr=0.5`, `flipud=0`, `degrees=10` (45 deg views are upright).
- Test sets: T1 UAV-SAR (main number 30m45d; threshold from frames 1-25 of each clip, report frames 26-75);
  T2 Okutama-Action 4K test videos (test only; frames from its training videos only for INT8 calibration);
  T3 leave-one-dataset-out (hold out VisDrone, HERIDAL, SARD, C2A in turn).
- Okutama-Action: http://okutama-action.org/ - download the **4K test set (videos + labels, 4 GB)**, not the 1280x720
  frames. Licence CC BY-NC-SA 3.0. Labels: `track xmin ymin xmax ymax frame lost occluded generated "Person" actions...`;
  skip lost; occluded flag allows recall on partly hidden people; action labels allow misses by pose. Video names
  do not encode altitude/angle.
- Resolution rule: people must be about the same pixel size in training tiles and in what the drone processes.
  Never squeeze a whole frame to 640. Scan processing width (3840 / 2560 / 1920) is chosen by a resolution sweep:
  smallest width whose 30 m recall is within 0.02 of the best. Hailo input is fixed at 640 (tiles); Orin may run one
  full-width pass.
- Not in these 10 days: NWD loss, P2 head, RT-DETR, calibration curves, thermal, water data.

### 6b. Per-dataset size handling (added 10 Dec)

Measured original sizes: VisDrone mixes 1920x1080, 1360x765 and 960x540 frames (val: 408 / 121 / 19 of
1360x765 / 960x540 / 1920x1080); HERIDAL 4000x3000; SARD is only available as stretched 640x640 Roboflow 3x3 tiles (the Kaggle
copy; no originals on disk); UAV-SAR 1920x1080.

- **VisDrone:** measure median person height per original-resolution group, then re-tile each group with
  `tile_dataset.py --scale` so its median lands near 45 px (factor = 45 / group median, between 1.0 and 2.0).
  After scaling, grey out (do not just unlabel) boxes under about 8 px tall, the same way as ignored regions.
  Keep the official train/val split and mask category-0 ignored regions.
- **SARD:** the Kaggle copy is Roboflow "Sard v17 TILES_3x3" (see `datasets/raw/sard/search-and-rescue/README.roboflow.txt`):
  each original frame (most likely 1920x1080) was cut into 3x3 tiles of 640x360 and then **stretched to 640x640**
  ("Resize to 640x640 (Stretch)", no augmentation). People are 1.78x too tall (standing people about 6:1). Fix:
  resize every SARD image back to 640x360; YOLO labels are normalised, so they stay valid unchanged. Median person
  height drops from about 80 px to about 45 px, inside the 30-80 px band; no packing needed. Several files share a
  stem (`gss1750_jpg.rf.*`): they are different tiles of the same frame and must stay in the same split. Split by
  blocks of consecutive frame numbers (e.g. 50 `gss` numbers per block), never per image. The stage-3 drop is partly
  explained by training on stretched people. Originals: IEEE DataPort (subscription), not needed for these 10 days.
- **Keep or drop SARD:** decided by the leave-one-out run that holds SARD out. If the mix without SARD scores the
  same or better on T1 30m45d and T2, drop it.
- HERIDAL stays at scale 1.0 (median 57 px).

## 7. Tools already written (tested here on 16 UAV-SAR frames with COCO weights)

- `testing/sahi_eval.py`: saves raw detections once (`<out>/<tag>.dets.json`) and scores from them (`--rescore`).
  Reports AP50 with block-bootstrap 95% interval, AP30, AP50 per condition (per video for Okutama), threshold chosen
  on val frames (`--val-max-frame`, rule: highest threshold with val recall >= `--recall-target`, else best F2),
  P/R/hit rate (centre inside the person's box) on report frames, false-alarm buckets (duplicate / fragment /
  loose box / background), miss reasons (low score / loose box / not found) and sizes, median ms per frame,
  `--band-top 0.33` (lower 2/3 only), `--crops N` error grids, `--width W` (resize frames before inference, for the
  resolution sweep), `--merge`, `--match-metric`, `--match-thr`, `--no-full-pass`, plain `--imgsz`.
- `test_runs/day1_ablations.py`: models x settings with resume and `summary.md`. Default settings: sahi640,
  sahi640_nofull, sahi640_nms, sahi640_ov30, sahi512, sahi768, plain640, plain1280, plain1920. Resolution sweep
  settings: res3840, res2560, res1920, res1280, res960. Options: `--models s1 s2 s3 coco`, `--weights key=path`,
  `--data-dir`, `--val-max-frame`, `--out`, `--device`.
- `data_prep/okutama_to_yolo.py`: Okutama videos + labels to 1 fps frames named `<video>_frame<k>.jpg`, YOLO labels,
  `occluded/` side files, label scale detected automatically. Tested on a synthetic video only.
- `test_runs/mom/plots.py` + `test_runs/mom_stats.json`: mentor steps 1-3 plots.

## 8. Phase A (start here): measure honestly

1. Repo hygiene: merge `origin/claude/eloquent-cannon-9n567f` into `main`, `git rm --cached JASNIDAR`, fix
   `configs/data_test.yaml`, set `workers=8`, pin `ultralytics` and `sahi` to the installed versions
   (`pip install -U sahi` first; `force_postprocess_type` needs a recent SAHI). Commit.
2. Run the day-1 comparisons on the GPU machine that has the weights:
   `python test_runs/day1_ablations.py --models s1 s2 s3 --device cuda:0`
   Done when `test_runs/day1/summary.md` exists with all 27 rows.
3. Download and convert Okutama-Action's 4K test set:
   `python data_prep/okutama_to_yolo.py --videos datasets/raw/okutama --labels datasets/raw/okutama --dst datasets/okutama_test --fps 1`
   (first with `--max-videos 1` and look at a few frames with boxes drawn). Hand-check labels on about 100 frames.
4. Score on Okutama: `python test_runs/day1_ablations.py --models s1 s2 s3 --data-dir datasets/okutama_test --val-max-frame 12 --out test_runs/okutama --settings sahi640 sahi640_nms plain1280 plain1920 --device cuda:0`
5. Write in `docs/results.md`: (a) plain vs SAHI for scanning (plain wins if its AP50 is inside SAHI's interval),
   (b) GREEDYNMM vs NMS from duplicate+fragment counts and crop grids, (c) full-frame pass on or off,
   (d) s1's honest numbers on T1 and T2 = **baseline v0**, (e) plain1280 vs the published 0.965.
6. Look at `test_runs/day1/*_fp.png` and `*_miss.png` and name the most common error.

**Gate A:** baseline v0 recorded with intervals, and the scan inference setting chosen.

## 9. Later phases (gates in bold)

- **B. Clean data (days 2-3).** Scripts to write: group split for HERIDAL (by burst/series + number ranges) and
  SARD (by video segment); VisDrone ignored-region masking; `tile_dataset.py` option to grey out dropped partial
  boxes; C2A to one class; `data_prep/build_mix.py` writing train/val image lists + `configs/data_mix_v1.yaml`.
  **Gate: leaks 0, size histograms inside 30-80 px, 100 random tiles checked by eye.**
- **C. Train once (days 3-5).** R1a/R1b: `yolo train model=yolo11s.pt data=configs/data_mix_v1.yaml imgsz=640
  epochs=80 patience=20 batch=32 workers=8 cache=ram seed=0|1 fliplr=0.5 flipud=0 degrees=10`. R2: four
  leave-one-out runs, about 30 epochs. Score everything with `sahi_eval.py` only.
  **Gate: beats s1 on T1 30m45d and T2 by more than the R1a-R1b gap, no T3 collapse; otherwise baseline = s1.**
- **D. Fit to the drone (days 5-8).** Resolution sweep (res* settings) on Okutama and UAV-SAR, lock width and tile
  count; thresholds on val; export (`format=engine half=True` for Orin, `format=hailo name=hailo8l` for Hailo,
  INT8 calibration on about 1,000 Okutama training frames); INT8 vs PC by size bucket; 20-minute heat test.
  **Gate: within 0.02 AP50 of the PC; scan keeps up; drop view >= 5 fps.**
- **E. Freeze (days 9-10).** Model card, mentor plots (size histogram, leaks, heatmap, time vs recall, merge crops,
  P/R vs threshold, error buckets, hit rate vs AP50), crop grids, `docs/results.md`, one-page write-up naming what is
  untested (dummies, trees, uneven ground, our own camera, water).

## 10. Working rules

- Change one thing per run. Score every run with `testing/sahi_eval.py` and record it in `docs/results.md`.
- Never train on or tune against test frames. Thresholds come from val.
- If two models cannot be told apart (intervals overlap, gap smaller than the seed spread), keep the simpler one.
- Ask the team before: deleting data, force-pushing, or changing the decisions in section 6.
