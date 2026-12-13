# Dataset rebuild: what to run now (10 Dec, written for Claude Code)

Read `docs/HANDOFF_CLAUDE_CODE.md` and `docs/dataset_audit.md` first. This file is only the current to-do list.
Run everything from the repo root on the Windows PC (D:\nidar-rescueswarm\JASNIDAR1), in PowerShell.
The user does NOT want mixing (build_mix.py) yet. First: the dataset changes below.

## Why
Person height must match what the scan camera sees (30 m, 45 deg): median 45-60 px, band 30-80 px. UAV-SAR test median is 56 px.
Raw VisDrone median is 24 px (22% of boxes < 8 px, 11 image sizes, 8,813 ignored regions); HERIDAL val leaks into train
(near-copy bursts); SARD was stretched 3x and its val leaked. Details and numbers: docs/dataset_audit.md.

## Status
| Dataset | Status |
|---|---|
| SARD | DONE -> datasets/sard_fixed (4143 train tiles, 468 val tiles, 0 shared frame blocks, median ~46 px) |
| Okutama test | DONE -> datasets/okutama_test (10 videos, 578 frames at 1 fps, 2,827 people, 70 occluded; label scale x1). Frame offset checked: labels line up at offset 0. Sampled frames (every 30th) are always hand-labelled ones. |
| VisDrone | NOT RUN YET. Quick test (--limit 20) worked: 16 frames, 344 people, median 54 px, 8 tiny and 49 ignored regions greyed. |
| HERIDAL | NOT RUN YET (command below). |
| C2A | Skipped. Final mix plan is VisDrone 55 / HERIDAL 30 / SARD 15. |
| UAV-SAR test | No change. |

## 1. VisDrone (long job; prep_visdrone.py resumes, just rerun if interrupted)
```
python data_prep/prep_visdrone.py --split train
python data_prep/prep_visdrone.py --split val
python data_prep/tile_dataset.py --images datasets/visdrone_sized/images/train --labels datasets/visdrone_sized/labels/train --dst datasets/visdrone_tiled_v2 --force-split train --min-vis 0.7 --grey-dropped --empty-ratio 0.5
python data_prep/tile_dataset.py --images datasets/visdrone_sized/images/val --labels datasets/visdrone_sized/labels/val --dst datasets/visdrone_tiled_v2 --force-split val --min-vis 0.7 --grey-dropped --empty-ratio 0.5
```
Check: the prep summary prints median person height. Expect about 44 px over the whole set (the 20-frame test gave 54 px, a small unrepresentative sample). Acceptable band 40-56 px.
If many boxes are still under 30 px, do NOT raise the 2.0 upscale cap; raise the training image size for that dataset instead.

## 2. HERIDAL (independent; can run in a second window at the same time)
```
python data_prep/tile_dataset.py --images datasets/raw/heridal/heridal/train --labels datasets/heridal_labels/train --dst datasets/heridal_v2 --val-frac 0.15 --group-regex "([A-Za-z]+)_(\d+)_JPG" --group-block 20 --min-vis 0.7 --grey-dropped --empty-ratio 0.5 --empty-image-tiles 2
```
Expect about 560 of 1,546 images with no label file (treated as no people). Median person height should stay ~60 px.

## 3. Extend the audit, then run it (Claude Code to do)
`data_prep/audit_datasets.py`: add `visdrone_tiled_v2`, `heridal_v2`, `sard_fixed`, `okutama_test` (YOLO format; okutama images are 4K).
Make sure the leak check covers the new group splits. Then:
```
python data_prep/audit_datasets.py --budget 150      # resumable; rerun until complete, then add --report
```
Verify: median height per dataset in the 45-60 px target; no train/val frame-block overlap; SARD cut boxes (30% were cut at tile edges) look sane.
Update docs/dataset_audit.md with the measured numbers (the VisDrone 44 px figure is a prediction until measured).

## 4. After the datasets are verified (not now)
- Docs: update the plan doc mix shares and the C2A decision; refresh the old checklist tab; draft README.md and docs/datasets.md.
- Later: build_mix.py (55/30/15), weights to a GitHub Release, Mac (M1, --device mps) Phase A ablations on UAV-SAR and Okutama with the --width sweep.

## Rules
- No force-push (it would delete the results r1 commit). Do not commit datasets or weights. No secrets in commits.
- Do not rebuild data scripts that already work; do not change tile_dataset.py defaults.
- Okutama: group by video when bootstrapping; pick the threshold on the first 12 s of each video (--val-max-frame 12).
