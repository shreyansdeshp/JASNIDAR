# Overnight report (14 Dec 2026)

Everything below was done without asking questions. Decisions are listed so you can overrule them.
Nothing was trained. No dataset or image was deleted. `tile_dataset.py` defaults are untouched.

## What was done

| Step | Result |
|---|---|
| A. `build_mix.py --val-max-visdrone 2000` | Done, mix rebuilt with `--force` (train identical to the first build; only val changed) |
| B. `--band-ref-width` (frames chosen once) | Done and tested |
| C. Saved detections re-used when only the band changes | Done and tested |
| D. `"mix"` in MODELS | Done |
| E. mac_pipeline.py / notebook in the repo | Present (you had already put them in); not edited; names match |
| F. data.yaml, exclusion check, zips | Done, zips in `to_send/` |
| G. Commit and push | See the end of this file |

## A. Mix summary (seed 0, `--max-per-source 8`, empty cap 35%)

| Source | Quota | Train tiles | Short | Share | Empty tiles | Empty % | Source images | Median person px | Val tiles | Val excluded | Val median px |
|---|---|---|---|---|---|---|---|---|---|---|---|
| visdrone (vd_) | 8,250 | 8,250 | 0 | 56.3% | 2,887 | 35.0% | 5,522 | 42.0 | 2,000 | 0 | 49.6 |
| heridal (hd_) | 4,500 | 4,142 | 358 | 28.3% | 1,575 | 38.0% | 1,371 | 58.0 | 601 | 98 | 60.0 |
| sard (sd_) | 2,250 | 2,250 | 0 | 15.4% | 587 | 26.1% | 1,431 | 48.1 | 442 | 26 | 60.8 |
| **Total** | 15,000 | **14,642** | 358 | 100% | 5,049 | 34.5% | | | **3,043** | 124 | |

- VisDrone val: a random sample of 2,000 of the 5,742 tiles (separate seeded stream, seed+1, so the train draw did not
  change). Empty share 26.1% in the sample (522/2,000) and in the full set (1,499/5,742).
- HERIDAL and SARD val: not subsampled. Decision: "keep all" means no sampling, but the 124 near-copy tiles in
  `data_prep/val_exclude.txt` are still removed (that is the point of the exclusion list). HERIDAL 699 -> 601, SARD 468 -> 442.
- HERIDAL is 358 tiles short. Cause: 2,959 people tiles exist and at most 8 tiles come from one source image. No tile was
  repeated. Simulation without copying: `--max-per-source 12` gives HERIDAL 4,326 (29.2%), total 14,826; `16` gives 4,448
  (29.8%), total 14,948. Your later message said not to change `--max-per-source`, so it stays at 8. If you want 12, rerun
  `python data_prep/build_mix.py --dst datasets/mix_v1 --force --val-max-visdrone 2000 --max-per-source 12` (about 15 minutes).
- Train and val have matching image and label files (14,642 / 14,642 and 3,043 / 3,043, 0 unmatched).

## B. `--size-band` now picks frames once

- New option `--band-ref-width` (default 1920) in `testing/sahi_eval.py` and `test_runs/day1_ablations.py`.
- Frames are chosen from the labels only: labelled heights scaled by ref_width / original_width, median inside [MIN, MAX],
  at least 2 people. The same frame set is used for every setting. The JSON `size_band` block has `ref_width`,
  `frames_kept`, `frames_total`, `people_kept` and `kept_per_video`. The full-set table is printed and stored below the main one.
- A warning is printed only if no frame matches at the reference width; then the full set is scored and the row says
  "0 frames in band" (the run is not aborted).
- Proof (fake detections built from the labels, settings res2560 res1920 res1280, Okutama): all three report the same count.

| Band (ref width 1920) | res2560 | res1920 | res1280 |
|---|---|---|---|
| 40-60 | 193 of 578 | 193 of 578 | 193 of 578 |
| 30-80 | 394 of 578 | 394 of 578 | 394 of 578 |

- Okutama frames kept at 40-60 (>= 2 people), per video: 1.1.8 21, 1.1.9 48, 1.2.1 26, 1.2.10 6, 2.1.8 16, 2.1.9 17,
  2.2.1 23, 2.2.10 22, 2.2.3 14, **1.2.3 0**. People kept: 1,244. At 30-80: 394 frames, 2,623 people.
- UAV-SAR: the band is not applied (the default pipeline run has no band for it). For reference, 30-80 keeps 105 of 300 frames and 0 of the 15m45d frames.
- The earlier version of this option (frames chosen per setting width) was never committed; nothing to migrate.

## C. Saved detections are re-used

Test: same `--out` folder, `--size-band 40 60` then `--size-band 30 80`, with `run_and_save` and `predict_frames`
patched to raise if called. Both runs printed "re-scoring saved detections" for all three settings; the model was never called.
Files written for one setting (`mix__res1920`): `mix__res1920.dets.json` (shared), `mix__res1920_size40-60.json`,
`mix__res1920_band0.33_size40-60.json`, `mix__res1920_size30-80.json`, `mix__res1920_band0.33_size30-80.json`.
Summaries: `summary_size40-60.md`, `summary_size40-60.json`, `summary_size30-80.md`, `summary_size30-80.json`
(without `--size-band`: `summary.md`, `summary.json`). Crop grids get the same suffix. Nothing overwrites anything else.

## D. MODELS

`MODELS = {"coco": None, "s1": "s1", "s2": "s2", "s3": "s3", "mix": "mix"}`. `resolve_weights("mix", {})` returns None
(there is no stage folder), so `--models mix` without `--weights mix=PATH` prints "no weights for mix, skipping".
With `--weights mix=PATH` it uses PATH. `mix` is last in the list on purpose: `mac_pipeline.py` detects it by searching
the `--help` text for `,mix`.

## E. Mac pipeline files

`test_runs/mac_pipeline.py` and `notebooks/mac_pipeline.ipynb` are in the repo (you added them; not edited). The pack
step globs `summary*.md` and `summary*.json` in `test_runs/mac_<name>_okutama` and `_uavsar`. Names match:
Okutama gets `summary_size40-60.*` (the pipeline passes `--size-band 40 60`), UAV-SAR gets `summary.*`. Nothing to change.
Note: the pipeline's Okutama run uses the default nine settings and no `--band-ref-width`, so all nine are scored on the same 193 frames.
The pack step does not include the per-tag `*_size40-60.json` files or crop PNGs, only the summaries.

## F. data.yaml and zips

- `datasets/mix_v1/data.yaml`: `train: images/train`, `val: images/val`, `nc: 1`, `names: {0: person}`. No `path:` line (checked, 0 matches).
- Val excludes `val_exclude.txt`: 124 names checked, 0 of them present in mix val.
- Zips in `to_send/` (git-ignored). Each unzips into a `datasets/` folder: top-level folder is `mix_v1`, `okutama_test`, `uavsar_test`.

| Zip | Size | Image files | Label files | Other |
|---|---|---|---|---|
| mix_v1.zip | 2,139 MB (2,243,371,878 bytes) | 17,685 (14,642 train + 3,043 val) | 17,685 | data.yaml, mix_manifest.json |
| okutama_test.zip | 1,391 MB (1,458,335,378 bytes) | 578 | 578 | plus 578 `occluded/test` side files |
| uavsar_test.zip | 179 MB (187,994,457 bytes) | 300 | 300 | |

- Decision: `datasets/uavsar_test/_preview/` (12 sample JPGs, not part of the test set) is left out of the zip, so the counts are 300 and 300.
- Zips use no compression (JPEGs do not shrink), so they are as big as the folders.

## Decisions

1. Kept `--max-per-source 8` (your instruction), although 12 would also meet the 27-30% HERIDAL target.
2. Val exclusion list applied on top of "keep all HERIDAL and SARD val tiles".
3. Out-of-band fallback: if no frame is in the band, score the full set and label it, rather than abort.
4. `_preview/` left out of the UAV-SAR zip.
5. The old `test_runs/audit/offset_*.jpg`, `okutama_offset_check.jpg`, `visdrone_sample_*.jpg`, `Claude outputs/` and
   `test_runs/rebuild_logs/` were not committed (not asked for).

## Failed or looks wrong

- Nothing failed. The unverified items: the `--size-band` code was tested only on fake detections (AP 1.000), never on a real model run.
- VisDrone box count mismatch (prep 66,704 people vs tiler 102,689 boxes) is still not reconciled.
- Okutama video 1.2.3 has no frame in the 40-60 band at 1920 wide, so it contributes nothing to the main number.
- Adjacent frames across block edges are handled only by the exclusion list (41 source frames); a buffer between blocks would be cleaner.

## Check first

1. Send the three zips in `to_send/` to Jaanya; confirm the counts above after she unzips.
2. Decide whether to rebuild with `--max-per-source 12`.
3. Look at 20 random tiles of `datasets/mix_v1/images/train` by eye (the gate in the handoff doc asks for 100).
4. Run the first real `--size-band 40 60` Okutama evaluation and read the "frames kept per video" line.

## G. Commit and push

`git status` showed no datasets, weights, videos, zips, `to_send/`, `runs/` or `mac_results/` (all git-ignored).
Commits on `main`, pushed with a plain `git push origin main` (no force, no `--no-verify`; `git pull --rebase` found nothing to merge):

1. `c80ccec` Add mix builder with val exclusion list (`build_mix.py`, `make_val_exclude.py`, `val_exclude.txt`)
2. `fea7816` Size-band evaluation, mix model key, Mac pipeline, overnight report (`sahi_eval.py`, `day1_ablations.py`, `mac_pipeline.py`, notebook, `.gitignore`, `dataset_audit.md`, this file)
3. A small follow-up commit adding this section.
