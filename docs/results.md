# Results

One mixed model, `mix_v1` (VisDrone 55% / HERIDAL 30% / SARD 15%, trained from COCO `yolo11s.pt`). Test sets: UAV-SAR
(headline: 30m45d) and Okutama-Action. Every number here comes from the summary files in `test_runs/mac_mix_v1_uavsar/`
and `test_runs/mac_mix_v1_okutama/`. AP50 has a block-bootstrap 95% interval. The threshold is chosen on the first
frames of each clip; recall, precision and hit rate are on the later frames. ms/frame is on Jaanya's Mac.

**Okutama numbers are provisional.** Labels in 4 of the 10 videos are attached to the wrong frames, and 2 of those 4
(1.2.10, 2.2.10) are still in the 8-video set. See "Okutama label check" in [dataset_audit.md](dataset_audit.md).

## UAV-SAR (300 frames), Phase A settings, sorted by 30m45d

| setting | AP50 30m45d (95% CI) | AP50 all (95% CI) | recall | precision | threshold | ms/frame |
|---|---|---|---|---|---|---|
| plain1920 | 0.966 (0.93-1.00) | 0.954 (0.93-0.98) | 0.940 | 0.857 | 0.625 | 52 |
| sahi640_nms | 0.946 (0.89-1.00) | 0.935 (0.91-0.97) | 0.943 | 0.769 | 0.65 | 152 |
| plain1280 | 0.941 (0.88-0.99) | 0.922 (0.87-0.97) | 0.899 | 0.806 | 0.45 | 32 |
| sahi640_nofull | 0.910 (0.85-0.97) | 0.927 (0.89-0.97) | 0.938 | 0.813 | 0.6 | 127 |
| sahi768 | 0.910 (0.84-0.99) | 0.823 (0.73-0.93) | 0.841 | 0.739 | 0.65 | 148 |
| sahi640 | 0.850 (0.75-0.97) | 0.763 (0.65-0.89) | 0.789 | 0.701 | 0.65 | 152 |
| sahi640_ov30 | 0.839 (0.75-0.95) | 0.765 (0.66-0.89) | 0.798 | 0.702 | 0.65 | 151 |
| sahi512 | 0.747 (0.64-0.88) | 0.680 (0.57-0.81) | 0.740 | 0.639 | 0.625 | 207 |
| plain640 | 0.741 (0.63-0.87) | 0.651 (0.49-0.82) | 0.743 | 0.501 | 0.1 | 24 |

`plain1920` by condition, AP50 (95% CI): overall 0.954 (0.93-0.98), 15m45d 0.997 (0.98-1.00), 15m90d 0.961 (0.93-0.99), 30m45d 0.966 (0.93-1.00), 30m90d 0.924 (0.89-0.97).

## Okutama-Action

The repo holds SAHI width runs (`res2560`, `res1920`, `res1280`) for Okutama. Size bands are the median labelled person
height at 1920 px wide, at least 2 people per frame.

### 8 videos (2.1.8 and 2.2.1 excluded)

| setting | frames | AP50 (95% CI) | AP30 | recall | hit rate | precision | threshold |
|---|---|---|---|---|---|---|---|
| res2560, 40-60 px | 154 | 0.303 (0.19-0.43) | 0.492 | 0.459 | 0.636 | 0.435 | 0.125 |
| res1920, 40-60 px | 154 | 0.291 (0.18-0.41) | 0.479 | 0.453 | 0.620 | 0.421 | 0.05 |
| res1280, 40-60 px | 154 | 0.257 (0.16-0.37) | 0.424 | 0.396 | 0.530 | 0.501 | 0.2 |
| res2560, 30-80 px | 333 | 0.235 (0.15-0.35) | 0.392 | 0.396 | 0.577 | 0.392 | 0.125 |
| res1920, 30-80 px | 333 | 0.227 (0.14-0.34) | 0.388 | 0.383 | 0.549 | 0.433 | 0.15 |
| res1280, 30-80 px | 333 | 0.202 (0.13-0.31) | 0.354 | 0.338 | 0.493 | 0.430 | 0.2 |
| res2560, all frames | 458 | 0.230 (0.15-0.35) | 0.385 | 0.399 | 0.585 | 0.366 | 0.125 |
| res1920, all frames | 458 | 0.222 (0.14-0.34) | 0.380 | 0.387 | 0.558 | 0.408 | 0.15 |
| res1280, all frames | 458 | 0.198 (0.13-0.30) | 0.347 | 0.344 | 0.504 | 0.410 | 0.2 |

### all 10 videos

| setting | frames | AP50 (95% CI) | AP30 | recall | hit rate | precision | threshold |
|---|---|---|---|---|---|---|---|
| res2560, 40-60 px | 193 | 0.206 (0.12-0.33) | 0.344 | 0.364 | 0.512 | 0.359 | 0.125 |
| res1920, 40-60 px | 193 | 0.195 (0.11-0.32) | 0.330 | 0.361 | 0.498 | 0.338 | 0.05 |
| res1280, 40-60 px | 193 | 0.173 (0.10-0.28) | 0.293 | 0.315 | 0.427 | 0.419 | 0.2 |
| res2560, 30-80 px | 394 | 0.187 (0.11-0.29) | 0.314 | 0.347 | 0.508 | 0.347 | 0.125 |
| res1920, 30-80 px | 394 | 0.180 (0.11-0.27) | 0.307 | 0.336 | 0.484 | 0.381 | 0.15 |
| res1280, 30-80 px | 394 | 0.160 (0.10-0.24) | 0.280 | 0.296 | 0.434 | 0.385 | 0.2 |
| res2560, all frames | 578 | 0.181 (0.11-0.28) | 0.307 | 0.347 | 0.513 | 0.311 | 0.125 |
| res1920, all frames | 578 | 0.175 (0.11-0.26) | 0.299 | 0.337 | 0.489 | 0.351 | 0.15 |
| res1280, all frames | 578 | 0.155 (0.10-0.24) | 0.273 | 0.299 | 0.442 | 0.360 | 0.2 |

A `plain1920` Okutama run has been reported (8 valid videos, 40-60 px: AP50 0.351, 0.22-0.51; 30-80 px: 0.262; all
frames: 0.252; all 10 videos, 40-60 px: 0.239). Its files are not in the repo, so it is not verified here.

## Okutama per video (`res1920`, all frames, 8 valid videos)

| video | frames | people | AP50 (95% CI) | AP30 | label status |
|---|---|---|---|---|---|
| 1.1.8 | 51 | 168 | 0.554 (0.52-0.77) | 0.675 | aligned |
| 1.1.9 | 88 | 275 | 0.358 (0.30-0.43) | 0.612 | aligned |
| 1.2.1 | 49 | 478 | 0.507 (0.48-0.57) | 0.650 | aligned |
| 1.2.10 | 56 | 512 | 0.050 (0.03-0.08) | 0.177 | **misaligned**, 20 frames |
| 1.2.3 | 28 | 181 | 0.452 (0.35-0.52) | 0.629 | 2 frames late (small) |
| 2.1.9 | 61 | 218 | 0.511 (0.43-0.57) | 0.683 | aligned |
| 2.2.10 | 60 | 498 | 0.071 (0.02-0.15) | 0.168 | **misaligned**, 18 frames |
| 2.2.3 | 65 | 116 | 0.642 (0.54-0.77) | 0.683 | aligned |

The crowded videos 1.2.10 and 2.2.10 score near zero mostly because their labels are misaligned, so they say nothing
reliable yet about crowds.

## Provisional Phase A decisions (from UAV-SAR)

- Input: `plain1920` (whole frame at 1920).
- Operating threshold: 0.625.
- If SAHI is ever used: merge with NMS, no full-frame pass, slices of 640 or 768 px.
