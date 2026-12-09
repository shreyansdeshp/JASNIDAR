"""Day 1: score the weights we already have under several inference settings. No training.

For every model x setting it runs the model once on the test set, saves the detections, and scores them
twice: on the whole frame, and on the lower 2/3 only (--band-top 0.33, the part a 45 deg camera geotags
from). Runs that already have a .dets.json are only re-scored, so the script can be stopped and restarted.

Settings
    sahi640         SAHI 640 px tiles, 20% overlap, GREEDYNMM + IOS 0.5, extra full-frame pass (the current default)
    sahi640_nofull  same, without the extra full-frame pass
    sahi640_nms     same, merging with plain NMS + IoU 0.5 instead of GREEDYNMM + IOS
    sahi640_ov30    same, 30% overlap
    sahi512         512 px tiles
    sahi768         768 px tiles
    plain640        whole frame squeezed to 640 (the old baseline)
    plain1280       whole frame at 1280
    plain1920       whole frame at 1920 (native width of the test frames)

Usage (from the repo root, on the machine that has the weights):
    python test_runs/day1_ablations.py                                  # s1 and s2, every setting
    python test_runs/day1_ablations.py --models s1 s2 s3 coco --device cuda:0
    python test_runs/day1_ablations.py --settings sahi640 plain1280 plain1920
    python test_runs/day1_ablations.py --weights s1=/path/to/best.pt   # weights somewhere else
    python test_runs/day1_ablations.py --data-dir datasets/okutama_test --val-max-frame 12 \
        --out test_runs/okutama --settings sahi640 plain1280 plain1920      # Okutama-Action test set
    python test_runs/day1_ablations.py --models s1 --settings res1920 res1280 res960   # resolution sweep

Outputs in test_runs/day1/: <model>__<setting>.dets.json, .json scores, summary.md (paste into
docs/results.md), summary.json, and error crop grids for the sahi640 runs.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent / "day1"
sys.path[:0] = [str(ROOT / "training"), str(ROOT / "testing")]

import sahi_eval  # noqa: E402
import train_stages  # noqa: E402

SETTINGS = {
    "sahi640": ["--mode", "sahi"],
    "sahi640_nofull": ["--mode", "sahi", "--no-full-pass"],
    "sahi640_nms": ["--mode", "sahi", "--merge", "NMS", "--match-metric", "IOU"],
    "sahi640_ov30": ["--mode", "sahi", "--overlap", "0.3"],
    "sahi512": ["--mode", "sahi", "--slice", "512"],
    "sahi768": ["--mode", "sahi", "--slice", "768"],
    "plain640": ["--mode", "plain", "--imgsz", "640"],
    "plain1280": ["--mode", "plain", "--imgsz", "1280"],
    "plain1920": ["--mode", "plain", "--imgsz", "1920"],
    # resolution sweep: frames resized to this width first, then SAHI 640 tiles (no full-frame pass)
    "res3840": ["--mode", "sahi", "--no-full-pass", "--width", "3840"],
    "res2560": ["--mode", "sahi", "--no-full-pass", "--width", "2560"],
    "res1920": ["--mode", "sahi", "--no-full-pass", "--width", "1920"],
    "res1280": ["--mode", "sahi", "--no-full-pass", "--width", "1280"],
    "res960": ["--mode", "sahi", "--no-full-pass", "--width", "960"],
}
DEFAULT_SETTINGS = ["sahi640", "sahi640_nofull", "sahi640_nms", "sahi640_ov30", "sahi512", "sahi768",
                    "plain640", "plain1280", "plain1920"]
MODELS = {"coco": None, "s1": "s1", "s2": "s2", "s3": "s3"}
CONDS = ["15m45d", "15m90d", "30m45d", "30m90d"]


def resolve_weights(key, overrides):
    if key in overrides:
        return Path(overrides[key])
    if key == "coco":
        return Path(train_stages.BASE_WEIGHTS)
    return train_stages.find_best(train_stages.STAGES[key][0])


def fmt(x, nd=3):
    return "-" if x is None or x != x else f"{x:.{nd}f}"


def row(model, setting, full, band, conds):
    g, o = full["groups"], full["operating"]["overall"]
    ci = g["overall"].get("AP50_CI95") or [None, None]
    fa, mi = o["false_alarms"], o["misses"]
    cells = [model, setting,
             f"{fmt(g['overall']['AP50'])} [{fmt(ci[0], 2)}-{fmt(ci[1], 2)}]",
             fmt(band["groups"]["overall"]["AP50"]), fmt(g["overall"]["AP30"]),
             fmt(full["scoring"]["threshold"], 2), fmt(o["P"]), fmt(o["R"]), fmt(o["hit_R"]),
             fmt(full.get("ms_per_frame"), 0)]
    cells += [fmt(g[c]["AP50"]) if c in g else "-" for c in conds]
    cells += ["/".join(str(fa.get(k, 0)) for k in ("duplicate", "fragment", "loose box", "background")),
              "/".join(str(mi.get(k, 0)) for k in ("low score", "loose box", "not found"))]
    return "| " + " | ".join(cells) + " |"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["s1", "s2"], choices=list(MODELS))
    ap.add_argument("--settings", nargs="+", default=DEFAULT_SETTINGS, choices=list(SETTINGS),
                    help="default: the nine day-1 settings; res3840..res960 are the resolution sweep")
    ap.add_argument("--weights", nargs="*", default=[], help="key=path overrides, e.g. s1=/scratch/s1/best.pt")
    ap.add_argument("--device", default=None, help="e.g. cuda:0 or cpu")
    ap.add_argument("--crops", type=int, default=30, help="crop grid size for the sahi640 runs (0 = none)")
    ap.add_argument("--data-dir", help="test set folder (default datasets/uavsar_test), e.g. datasets/okutama_test")
    ap.add_argument("--val-max-frame", type=int, help="frames 1..N of each clip choose the threshold "
                    "(default 25 for UAV-SAR; use 12 for Okutama at 1 frame per second)")
    ap.add_argument("--out", type=Path, help="output folder (default test_runs/day1)")
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = a.out
    common = []
    if a.data_dir:
        common += ["--data-dir", a.data_dir]
    if a.val_max_frame:
        common += ["--val-max-frame", str(a.val_max_frame)]
    if a.device:
        common += ["--device", a.device]
    overrides = dict(w.split("=", 1) for w in a.weights)
    OUT.mkdir(parents=True, exist_ok=True)

    base = sahi_eval.build_parser().parse_args(["--out", str(OUT)] + common)
    gt = sahi_eval.load_gt(base.data_dir, base.split)
    print(f"test set: {len(gt)} frames, {sum(len(v['boxes']) for v in gt.values())} people")

    summary, lines, conds = [], [], None
    for model in a.models:
        weights = resolve_weights(model, overrides)
        if weights is None or (model != "coco" and not weights.exists()):
            print(f"no weights for {model}, skipping (pass --weights {model}=<path>)")
            continue
        for setting in a.settings:
            tag = f"{model}__{setting}"
            args = sahi_eval.build_parser().parse_args(
                SETTINGS[setting] + ["--out", str(OUT), "--tag", tag] + common)
            dets_file = OUT / f"{tag}.dets.json"
            if dets_file.exists():
                saved = json.loads(dets_file.read_text())
                info = {k: saved[k] for k in ("name", "mode", "weights", "settings")}
                frames = saved["frames"]
                print(f"\n== {tag}: re-scoring saved detections")
            else:
                print(f"\n== {tag}: running {weights}", flush=True)
                info, frames, _ = sahi_eval.run_and_save(weights, model, args, gt)
            full, per, examples, thr = sahi_eval.score(gt, frames, args, info)
            args.band_top = 0.33
            band = sahi_eval.score(gt, frames, args, info)[0]
            sahi_eval.print_table(full)
            (OUT / f"{tag}.json").write_text(json.dumps(full, indent=2))
            (OUT / f"{tag}_band0.33.json").write_text(json.dumps(band, indent=2))
            if a.crops and setting == "sahi640":
                for kind in ("fp", "miss"):
                    sahi_eval.save_crops(examples[kind], per, thr, OUT / f"{tag}_{kind}.png", kind, a.crops)
            summary.append({"model": model, "setting": setting, "full": full, "lower_band": band})
            conds = conds or [c for c in full["groups"] if c != "overall"]
            lines.append(row(model, setting, full, band, conds))
            write_summary(lines, summary, conds, full["scoring"])
    print(f"\nsaved {OUT / 'summary.md'}")


def write_summary(lines, summary, conds, scoring):
    head = ("| model | setting | AP50 [95% CI] | AP50 lower 2/3 | AP30 | thr | P | R | hit R | ms/frame | "
            + " | ".join(f"AP50 {c}" for c in conds) + " | false alarms dup/frag/loose/bg | misses low/loose/none |")
    note = (f"thr: {scoring['split']} (highest threshold with recall >= {scoring['recall_target']}, else best F2). "
            "P, R, hit R, false alarms and misses are on the reported frames at that threshold. "
            "ms/frame is on the machine that ran it.\n\n")
    (OUT / "summary.md").write_text(note + "\n".join([head, "|" + "---|" * (head.count("|") - 1)] + lines) + "\n")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
