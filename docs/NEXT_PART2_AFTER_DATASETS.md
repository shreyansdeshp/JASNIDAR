# Part 2: after the datasets are rebuilt and audited (for Claude Code)

Start only when docs/NEXT_DATASET_REBUILD.md is finished: the audit shows median person height 45-60 px for
visdrone_tiled_v2, heridal_v2 and sard_fixed, and 0 shared train/val groups. If not, fix that first and tell the user.
Phases and gates in full: docs/HANDOFF_CLAUDE_CODE.md (Phase A-E). This file is the order for the next few days.

## Step 1: weights and the Mac (user + Claude Code)
- Lab PC: upload runs/detect/{s1_visdrone,s2_heridal,s3_sard}/weights/best.pt to a GitHub Release (tag weights-r1). Weights are NOT committed to git.
- Jaanya's M1 MacBook Pro: clone the repo, create a venv, `pip install ultralytics sahi`, download the Release weights, copy datasets/uavsar_test and datasets/okutama_test (zip the 4K frames; or add a --width 1920 option to okutama_to_yolo.py and re-convert).
- On the Mac use `--device mps` and `export PYTORCH_ENABLE_MPS_FALLBACK=1`. If an op fails on mps, fall back to cpu for evaluation only.
- Claude Code can write the setup script and the weights-download step; the Release upload and the Mac itself are the user's.

## Step 2: Phase A baseline ablations (Claude Code runs on the Mac)
```
python test_runs/day1_ablations.py --models s1 s2 s3 coco --weights s1=... --device mps --crops 30 --data-dir datasets/uavsar_test
python test_runs/day1_ablations.py ... --data-dir datasets/okutama_test --val-max-frame 12
```
Run on UAV-SAR (T1) and Okutama (T2). Settings include SAHI 512/640/768, no-full-pass, NMS vs GREEDYNMM, plain 640/1280/1920, and the --width sweep (3840 ... 960).
Report AP50, AP30, hit rate, recall at the chosen threshold, false-alarm buckets and miss reasons, with the block-bootstrap 95% CI (Okutama: group by video).
Record the five decisions in docs/results.md: slice size, merge method, whether the full pass helps, best input width for each camera view, and the confidence threshold.
Compare the published 0.965 only against plain1280 (that run was YOLOv8n at 960, no SAHI).
STOP here and show the user the table before training anything.

## Step 3: mixed training (after the user approves step 2)
- Write data_prep/build_mix.py: VisDrone 55 / HERIDAL 30 / SARD 15 from visdrone_tiled_v2, heridal_v2, sard_fixed; 30-40% empty tiles; sample a fixed number of tiles so training time does not grow with the 2x VisDrone upscaling.
- Train YOLO11s, 640, one class, from the best step-1 weights or COCO. Mixed training, not stage by stage.
- Leave-one-dataset-out (drop one dataset at a time) to see which dataset helps or hurts; 2 seeds each.
- Evaluate with the Step 2 settings on T1 (UAV-SAR) and T2 (Okutama). Gates are in the handoff doc (Phase B-C).
- The training runs belong on the lab PC GPU, not the Mac; the Mac is for evaluation.

## Step 4: baseline v1 trust checks, then export
- Baseline v1 passes if the handoff-doc trust checks pass on both test sets (not only AP: recall at threshold, false-alarm rate per frame, results consistent across the 2 seeds).
- Export: Jetson Orin = TensorRT FP16; Pi 5 + Hailo = `format=hailo` (INT8 only; re-check accuracy after quantising).

## Not now
Geotags, then resource allocation and drop-route optimisation (OR-Tools VRP) come after detection is trusted. Do not start them.

## Rules
Same as docs/NEXT_DATASET_REBUILD.md: no force-push, no datasets or weights in git, no secrets. Stop and report at each STOP marker.
