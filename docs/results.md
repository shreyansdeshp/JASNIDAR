# Results

One mixed model (VisDrone 55% / HERIDAL 30% / SARD 15%, trained from COCO `yolo11s.pt`). Test sets: UAV-SAR
(headline: 30m45d) and Okutama-Action. Scored with `testing/sahi_eval.py` / `test_runs/day1_ablations.py`.
The threshold is chosen on the validation part of each clip, never on the reported frames. AP50 has a block-bootstrap
95% interval. Okutama rows use `--size-band` (frames whose median labelled person is in the band at 1920 px wide, at
least 2 people). Values are filled in once the runs are done.

| Test set / group | AP50 | 95% CI | Recall @ threshold | Precision @ threshold | Notes |
|---|---|---|---|---|---|
| UAV-SAR 30m45d (headline) | | | | | |
| UAV-SAR overall | | | | | |
| UAV-SAR 15m45d | | | | | |
| UAV-SAR 15m90d | | | | | |
| UAV-SAR 30m90d | | | | | |
| Okutama 40-60 (`--size-band 40 60`) | | | | | |
| Okutama 30-80 (`--size-band 30 80`) | | | | | |

Weights are not committed. Link to the released `best.pt` here.
