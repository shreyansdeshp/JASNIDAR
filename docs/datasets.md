# Datasets

Datasets are not stored in this repo (size, licences). Run `data_prep/download_datasets.sh`, then the rebuild commands in
`docs/dataset_audit.md` (the audit there is the reference; if this file disagrees, the audit wins).
Training uses one mixed set, `datasets/mix_v1` (VisDrone 55% / HERIDAL 30% / SARD 15%), built by `data_prep/build_mix.py`
from the three size-matched folders below. Target: median person height 45-60 px, inside a 30-80 px band.

| Dataset | Source | Licence | Used for | Folder and processing |
|---|---|---|---|---|
| VisDrone | https://github.com/VisDrone/VisDrone-Dataset | Non-commercial | Train (55%): general drone-view people | `data_prep/prep_visdrone.py` scales each original frame size so people reach a median near 45 px (factor 1.33-2.0), greys out ignored regions and people under 8 px -> `datasets/visdrone_sized`. `tile_dataset.py --min-vis 0.7 --grey-dropped --empty-ratio 0.5` -> **`datasets/visdrone_tiled_v2`** (640 px tiles, official train/val split kept). Measured median 46 px train / 48 px val |
| HERIDAL (Roboflow v2 "yolo_non_412" re-export, 1,546 train images, 4000x3000, no official test split) | https://universe.roboflow.com/new-workspace-qsuag/heridal-t428z | CC BY 4.0 (as listed by Roboflow) | Train (30%): small camouflaged people, straight-down view | CSV labels via `data_prep/csv_to_yolo.py`. **Not upscaled** (scale 1.0; the earlier "upscale 1.5-2x" was never applied). `tile_dataset.py` with `--val-frac 0.15 --group-regex ... --group-block 20 --min-vis 0.7 --grey-dropped --empty-ratio 0.5 --empty-image-tiles 2` -> **`datasets/heridal_v2`**. 561 images have no label file and are treated as no people. Median 59 / 60 px |
| SARD | Kaggle: nikolasgegenava/sard-search-and-rescue (Roboflow "Sard v17 TILES_3x3") | _check_ | Train (15%): search-and-rescue poses | The download is 640x360 tiles stretched to 640x640. `data_prep/fix_sard.py` un-stretches them to 640x360, pools train + test and re-splits by blocks of 50 frames -> **`datasets/sard_fixed`**. All pose classes are class 0. Median 45 px train / 61 px val |
| UAV-SAR (UAV-SAR-Human-Detection, DJI Air 3S) | https://github.com/7amzaGH/UAV-SAR-Human-Detection-and-Geolocation | MIT | Test only. Headline: 30m45d | `datasets/uavsar_test`: 300 frames at 1920x1080, 663 people, polygons converted to boxes |
| Okutama-Action (4K test videos) | http://okutama-action.org/ | CC BY-NC-SA 3.0 | Test only (and INT8 calibration frames) | `data_prep/okutama_to_yolo.py` -> **`datasets/okutama_test`**: 10 videos, 578 frames at 1 fps, 2,827 people, median 113 px at 4K. Scored on the 40-60 px band (`--size-band 40 60`, at 1920 px wide) with 30-80 px as a second look |
| C2A | - | - | Not used | Skipped (tiny pasted people, 6-column labels) |

There is no footage of our own and no water-specific dataset.

## Rules

- One class: `0 = person`.
- Split by group (burst, video or flight, in blocks of consecutive frame numbers), never at random per image. After the
  split, `data_prep/make_val_exclude.py` lists the val tiles within 2 frame numbers of a train frame (124 tiles, 41 source
  frames); `build_mix.py` drops them from val.
- The test sets are fixed before training and never trained on; thresholds come from the validation part of each clip.
- Boxes with under 70% of their area inside a tile are not labelled and the cut-off part is greyed out (`--min-vis 0.7 --grey-dropped`).
- About 35% empty tiles per source quota, including empty frames (hard negatives).

## Current folders (all git-ignored under `datasets/`)

| Folder | Contents |
|---|---|
| `visdrone_tiled_v2` | 39,487 + 17,860 empty train tiles, 4,243 + 1,499 empty val tiles |
| `heridal_v2` | 2,959 + 2,513 empty train tiles, 404 + 295 empty val tiles |
| `sard_fixed` | 4,143 train tiles, 468 val tiles |
| `mix_v1` | 14,642 train tiles (vd_ 8,250 / hd_ 4,142 / sd_ 2,250), 3,043 val tiles; `data.yaml` has no `path:` line |
| `uavsar_test`, `okutama_test` | test sets (see above) |

Older folders (`visdrone_tiled`, `heridal_val15`, `sard`) are the staged-training era data and have the problems listed in
`docs/dataset_audit.md` (small or stretched people, leaking val splits).

## Shared converted data

The mix and the two test sets are zipped for the Mac (`mix_v1.zip`, `okutama_test.zip`, `uavsar_test.zip`; each unzips
into a `datasets/` folder). _Add a Drive link here once they are uploaded._
