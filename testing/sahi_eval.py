"""Score a YOLO model on the fixed test set (datasets/uavsar_test), with SAHI sliced inference or plain.

Detections are saved once (<out>/<tag>.dets.json) and every number below is computed from that file,
so a setting can be re-scored (another threshold rule, the lower band only, ...) without running the
model again: --rescore <file>.

What it reports
- AP50 over all frames, with a 95% interval from a block bootstrap (blocks of 15 consecutive frames of
  one clip, because neighbouring frames are near copies), AP30, and AP50 per condition (15m45d, ...).
- An operating threshold chosen on the VAL part of each clip (frame number <= --val-max-frame), never on
  the frames it is reported on: the highest threshold whose val recall >= --recall-target, else the best
  val F2 (recall weighted). The old "best F1" columns are still printed but are chosen on the test frames.
- At that threshold, on the REPORT part (frame number > --val-max-frame):
    precision and recall (IoU 0.5), hit rate (prediction centre inside a labelled box, one prediction
    per person: what matters for a geotag), false alarms sorted into buckets
        duplicate   overlaps (IoU >= 0.5) a person another box already matched
        fragment    partly covers a person another box already matched
        loose box   partly covers a person nothing matched (counts as a false alarm AND a miss)
        background  covers no labelled person (or an unlabelled one: look at the crops)
    and misses sorted by reason (low score / loose box / not found) and by box height (small < 32 px,
    medium < 96 px, large).
- Median time per frame (first 3 frames skipped as warm-up).
- --band-top 0.33 drops labels and predictions whose box bottom lies in the top third of the frame:
  the part a 45 deg camera does not geotag from.
- --crops N writes two image grids: the N highest-scoring false alarms and N misses.

Setup (run once, in your environment):
    pip install ultralytics sahi
    (SAHI 0.11.20 or newer; with an older SAHI change model_type below to "yolov8")

Usage (from the repo root):
    python testing/sahi_eval.py --weights runs/detect/s1_visdrone/weights/best.pt
    python testing/sahi_eval.py --weights yolo11s.pt --name coco_baseline
    python testing/sahi_eval.py --weights <w> --mode plain --imgsz 1920 --tag s1_plain1920
    python testing/sahi_eval.py --rescore testing/results/s1_visdrone_sahi.dets.json --band-top 0.33
    python testing/sahi_eval.py --weights <w> --crops 30
    python testing/sahi_eval.py --weights <w> --width 1280 --tag s1_sahi_w1280     # resolution sweep
    python testing/sahi_eval.py --weights <w> --data-dir datasets/okutama_test --val-max-frame 12
    python testing/sahi_eval.py --weights <w> --data-dir datasets/okutama_test --size-band 40 60 --band-ref-width 1920
        (main result = frames whose median person height is 40-60 px when scaled to 1920 px wide, with >= 2 people,
        chosen once from the labels only, so every setting is scored on the same frames; the full set is printed
        alongside; one row per video in both tables)

Writes <out>/<tag>.dets.json (raw detections), <out>/<tag>.json (scores) and prints a table.
The class filter keeps only class 0 (person), so COCO weights, which have 80 classes, can be scored too.
"""
import argparse
import inspect
import json
import random
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
IMG_EXT = {".jpg", ".jpeg", ".png"}
REPORT_CONF = 0.25  # the old fixed reporting threshold, kept so results stay comparable
THRESHOLDS = [round(0.05 + 0.025 * i, 3) for i in range(37)]  # 0.05 .. 0.95
SIZE_EDGES = (32, 96)  # box height in px: small < 32 <= medium < 96 <= large
BLOCK = 15  # frames per bootstrap block


# ---------- geometry ----------
def area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def inter(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy


def iou(a, b):
    i = inter(a, b)
    u = area(a) + area(b) - i
    return i / u if u > 0 else 0.0


def centre_in(box, g):
    cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    return g[0] <= cx <= g[2] and g[1] <= cy <= g[3]


def f1(p, r):
    return 2 * p * r / (p + r) if p + r else 0.0


def f2(p, r):
    return 5 * p * r / (4 * p + r) if 4 * p + r else 0.0


# ---------- matching and AP ----------
def match_image(dets, gts, rule, thr=0.5):
    """Greedy one-to-one matching inside one image, highest score first.
    dets: [(score, box)] sorted by score, descending. rule: "iou" (IoU >= thr) or "hit" (centre inside).
    Returns the matched label index (or -1) for each detection. Because matching is greedy by score,
    the matches of the detections above any threshold are a prefix of this list."""
    used = [False] * len(gts)
    out = []
    for _, box in dets:
        best_j, best_v = -1, -1.0
        for j, g in enumerate(gts):
            if used[j]:
                continue
            v = iou(box, g)
            ok = v >= thr if rule == "iou" else centre_in(box, g)
            if ok and v > best_v:
                best_j, best_v = j, v
        if best_j >= 0:
            used[best_j] = True
        out.append(best_j)
    return out


def ap_from(pairs, n_gt):
    """pairs: [(score, is_true_positive)]. Area under the precision envelope (all-point interpolation)."""
    if not n_gt:
        return float("nan")
    tp = fp = 0
    prec, rec = [], []
    for _, ok in sorted(pairs, key=lambda p: -p[0]):
        tp, fp = tp + ok, fp + (not ok)
        prec.append(tp / (tp + fp))
        rec.append(tp / n_gt)
    for i in range(len(prec) - 2, -1, -1):
        prec[i] = max(prec[i], prec[i + 1])
    ap, prev = 0.0, 0.0
    for p, r in zip(prec, rec):
        ap += p * (r - prev)
        prev = r
    return ap


def pr_at(pairs, n_gt, conf):
    k = t = 0
    for s, ok in pairs:
        if s >= conf:
            k += 1
            t += ok
    return (t / k if k else 0.0), (t / n_gt if n_gt else 0.0)


# ---------- data ----------
def load_gt(data_dir: Path, split: str):
    """Returns {image path: {"size": (w, h), "boxes": [xyxy boxes in pixels]}} from YOLO label files."""
    gt = {}
    for img in sorted((data_dir / "images" / split).iterdir()):
        if img.suffix.lower() not in IMG_EXT:
            continue
        with Image.open(img) as im:
            w, h = im.size
        lbl = data_dir / "labels" / split / f"{img.stem}.txt"
        boxes = []
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                v = line.split()
                if len(v) == 5:
                    cx, cy, bw, bh = (float(x) for x in v[1:])
                    boxes.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
        gt[str(img)] = {"size": (w, h), "boxes": boxes}
    return gt


def condition(path: str) -> str:
    """'15m45d_frame29_jpg.rf...' -> '15m45d'; '1.1.7_frame12.jpg' -> '1.1.7' (one group per video);
    anything else -> 'all'."""
    name = Path(path).name
    m = re.search(r"(\d+m\d+d)", name)
    if m:
        return m.group(1)
    m = re.match(r"(.+?)_frame\d+", name)
    return m.group(1) if m else "all"


def frame_no(path: str) -> int:
    m = re.search(r"frame(\d+)", Path(path).name)
    return int(m.group(1)) if m else 0


def in_band(box, h, band_top):
    """Keep a box if its bottom edge (the feet) lies below the top band_top fraction of the frame."""
    return band_top <= 0 or box[3] >= band_top * h


# ---------- prediction ----------
def predict_frames(weights, images, a):
    """Returns {image: {"dets": [[score, x1, y1, x2, y2], ...], "sec": seconds}} for class 0 only."""
    frames = {}
    if a.mode == "sahi":
        from sahi import AutoDetectionModel
        from sahi.predict import get_sliced_prediction

        model = AutoDetectionModel.from_pretrained(
            model_type="ultralytics", model_path=str(weights), confidence_threshold=a.conf, device=a.device,
            image_size=a.slice)  # each tile is run at its own size, so people keep their native pixel size
        # SAHI silently replaces the chosen merge with NMS + IoU when the confidence threshold is below 0.1
        # (ours is 0.05, so every earlier "GREEDYNMM + IOS" run was really NMS + IoU). Force our choice.
        extra = {}
        if "force_postprocess_type" in inspect.signature(get_sliced_prediction).parameters:
            extra["force_postprocess_type"] = True
        elif a.conf < 0.1 and a.merge != "NMS":
            print("WARNING: this SAHI version cannot force the merge type; with --conf below 0.1 it will use "
                  "NMS + IoU. Upgrade SAHI (pip install -U sahi).", flush=True)
    else:
        from ultralytics import YOLO

        model = YOLO(str(weights))
    for i, img in enumerate(images, 1):
        t0 = time.perf_counter()
        dets = []
        src, k = img, 1.0  # k = original width / processed width
        if a.width:
            with Image.open(img) as im:
                im = im.convert("RGB")
                if im.width != a.width:
                    k = im.width / a.width
                    im = im.resize((a.width, round(im.height / k)), Image.BILINEAR)
                src = im.copy()
        if a.mode == "sahi":
            res = get_sliced_prediction(
                src, model, slice_height=a.slice, slice_width=a.slice,
                overlap_height_ratio=a.overlap, overlap_width_ratio=a.overlap,
                perform_standard_pred=not a.no_full_pass,
                postprocess_type=a.merge, postprocess_match_metric=a.match_metric,
                postprocess_match_threshold=a.match_thr, verbose=0, **extra)
            for p in res.object_prediction_list:
                if p.category.id == 0:
                    b = p.bbox
                    dets.append([float(p.score.value), b.minx * k, b.miny * k, b.maxx * k, b.maxy * k])
        else:
            r = model.predict(src, imgsz=a.imgsz, conf=a.conf, classes=[0], device=a.device, verbose=False)[0]
            for box, s in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist()):
                dets.append([float(s), *(v * k for v in box)])
        frames[img] = {"dets": dets, "sec": time.perf_counter() - t0}
        if i % 50 == 0:
            print(f"  {i}/{len(images)} frames", flush=True)
    return frames


def settings_of(a):
    s = {"mode": a.mode, "conf": a.conf, "width": a.width}
    if a.mode == "sahi":
        s.update(slice=a.slice, overlap=a.overlap, merge=a.merge, match_metric=a.match_metric,
                 match_thr=a.match_thr, full_pass=not a.no_full_pass)
    else:
        s.update(imgsz=a.imgsz)
    return s


# ---------- scoring ----------
def prepare(gt, frames, band_top):
    """Per image: labels and detections inside the band, and their matches under each rule."""
    per = {}
    for img, g in gt.items():
        h = g["size"][1]
        gts = [b for b in g["boxes"] if in_band(b, h, band_top)]
        dets = sorted(((d[0], tuple(d[1:])) for d in frames.get(img, {}).get("dets", []) if in_band(d[1:], h, band_top)),
                      key=lambda d: -d[0])
        per[img] = {"gts": gts, "dets": dets,
                    "m50": match_image(dets, gts, "iou", 0.5),
                    "m30": match_image(dets, gts, "iou", 0.3),
                    "mhit": match_image(dets, gts, "hit")}
    return per


def pairs_of(per, imgs, key="m50"):
    return [(s, j >= 0) for i in imgs for (s, _), j in zip(per[i]["dets"], per[i][key])]


def n_gt_of(per, imgs):
    return sum(len(per[i]["gts"]) for i in imgs)


def group_metrics(per, imgs):
    n = n_gt_of(per, imgs)
    p50 = pairs_of(per, imgs)
    p, r = pr_at(p50, n, REPORT_CONF)
    best = max(((t, *pr_at(p50, n, t)) for t in THRESHOLDS), key=lambda x: f1(x[1], x[2]))
    return {"frames": len(imgs), "n_gt": n, "AP50": ap_from(p50, n), "AP30": ap_from(pairs_of(per, imgs, "m30"), n),
            f"P@{REPORT_CONF}": p, f"R@{REPORT_CONF}": r, f"F1@{REPORT_CONF}": f1(p, r),
            "best_conf": best[0], "best_P": best[1], "best_R": best[2], "best_F1": f1(best[1], best[2])}


def ap_interval(per, imgs, n_boot, seed=0):
    """95% interval of AP50, resampling blocks of BLOCK consecutive frames of one clip."""
    blocks = defaultdict(list)
    for i in imgs:
        blocks[(condition(i), (frame_no(i) - 1) // BLOCK)].append(i)
    keys = list(blocks)
    cache = {k: (pairs_of(per, blocks[k]), n_gt_of(per, blocks[k])) for k in keys}
    rng = random.Random(seed)
    aps = []
    for _ in range(n_boot):
        pp, n = [], 0
        for k in rng.choices(keys, k=len(keys)):
            pp += cache[k][0]
            n += cache[k][1]
        if n:
            aps.append(ap_from(pp, n))
    aps.sort()
    return [aps[int(0.025 * len(aps))], aps[min(len(aps) - 1, int(0.975 * len(aps)))]] if aps else [None, None]


def choose_threshold(per, val, recall_target):
    n = n_gt_of(per, val)
    pv = pairs_of(per, val)
    cands = [(t, *pr_at(pv, n, t)) for t in THRESHOLDS]
    ok = [c for c in cands if c[2] >= recall_target]
    if ok:
        return max(ok, key=lambda c: c[0])[0], f"highest with val recall >= {recall_target}"
    return max(cands, key=lambda c: f2(c[1], c[2]))[0], f"best val F2 (recall {recall_target} not reached)"


def size_of(box):
    h = box[3] - box[1]
    return "small" if h < SIZE_EDGES[0] else "medium" if h < SIZE_EDGES[1] else "large"


def operating(per, imgs, thr):
    """Precision, recall, hit rate, false-alarm buckets and miss reasons at one threshold."""
    n = n_gt_of(per, imgs)
    p, r = pr_at(pairs_of(per, imgs), n, thr)
    hp, hr = pr_at(pairs_of(per, imgs, "mhit"), n, thr)
    fp, miss, miss_size = Counter(), Counter(), Counter()
    examples = {"fp": [], "miss": []}
    for img in imgs:
        dets, gts, m = per[img]["dets"], per[img]["gts"], per[img]["m50"]
        keep = [k for k, (s, _) in enumerate(dets) if s >= thr]
        matched = {m[k] for k in keep if m[k] >= 0}
        for k in keep:
            if m[k] >= 0:
                continue
            s, box = dets[k]
            if gts:
                ious = [iou(box, g) for g in gts]
                j = max(range(len(gts)), key=lambda x: ious[x])
                covered = max(inter(box, g) for g in gts) / area(box) if area(box) else 0.0
                best = ious[j]
            else:
                j, best, covered = -1, 0.0, 0.0
            if best >= 0.5:
                bucket = "duplicate"
            elif best >= 0.1 or covered >= 0.5:
                bucket = "fragment" if j in matched else "loose box"
            else:
                bucket = "background"
            fp[bucket] += 1
            examples["fp"].append((s, img, box, bucket))
        for j, g in enumerate(gts):
            if j in matched:
                continue
            if any(s < thr and iou(box, g) >= 0.5 for s, box in dets):
                reason = "low score"
            elif any(s >= thr and iou(box, g) >= 0.1 for s, box in dets):
                reason = "loose box"
            else:
                reason = "not found"
            miss[reason] += 1
            miss_size[size_of(g)] += 1
            examples["miss"].append((g[3] - g[1], img, g, reason))
    out = {"frames": len(imgs), "n_gt": n, "P": p, "R": r, "hit_P": hp, "hit_R": hr,
           "false_alarms": dict(fp), "misses": dict(miss), "miss_sizes": dict(miss_size)}
    return out, examples


def size_band_frames(gt, width, band, band_top=0.0):
    """Frames whose median labelled person height, in pixels of a frame resized to `width`, lies in
    [band[0], band[1]] and that hold at least 2 people. Uses labels only, never model output."""
    kept = []
    for img, g in gt.items():
        w, h = g["size"]
        k = (width / w) if width else 1.0
        hs = [(b[3] - b[1]) * k for b in g["boxes"] if in_band(b, h, band_top)]
        if len(hs) >= 2 and band[0] <= statistics.median(hs) <= band[1]:
            kept.append(img)
    return kept


def excluded_videos(a):
    """{video: reason} from --exclude-videos and --exclude-file (lines "name  # reason")."""
    out = {}
    path = getattr(a, "exclude_file", None)
    if path:
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            name, _, reason = line.partition("#")
            if name.strip():
                out[name.strip()] = reason.strip() or f"listed in {Path(path).name}"
    for name in getattr(a, "exclude_videos", None) or []:
        out.setdefault(name, "--exclude-videos")
    return out


def match_frames(gt, frames):
    """Saved detections keyed like the labels, matched by image file name: a .dets.json made on another
    machine (other path separators or folders) still scores."""
    by_name = {Path(k.replace("\\", "/")).name: v for k, v in frames.items()}
    found = {img: by_name[Path(img).name] for img in gt if Path(img).name in by_name}
    if gt and not found:
        raise SystemExit("no saved detection matches any image of the test set (wrong --data-dir?)")
    if len(found) < len(gt):
        print(f"WARNING: {len(gt) - len(found)} of {len(gt)} frames have no saved detections", flush=True)
    return found


def score(gt, frames, a, info):
    """info: name, mode, weights, settings (from the run or the saved file). Returns the result dict.
    With --size-band the main result covers only the frames inside the band; the whole set is kept under
    result["full_set"] and the band bookkeeping under result["size_band"].
    Excluded videos are removed from the labels and the detections before anything is computed."""
    excl = excluded_videos(a)
    if excl:
        present = {condition(i) for i in gt}
        for name in sorted(set(excl) - present):
            print(f"WARNING: excluded video {name} is not in this test set", flush=True)
        gt = {i: g for i, g in gt.items() if condition(i) not in excl}
        if not gt:
            raise SystemExit("every video is excluded")
    frames = match_frames(gt, frames)
    res, per, examples, thr = score_band(gt, frames, a, info)
    if excl:
        res["excluded_videos"] = {n: r for n, r in excl.items() if n in present}
    return res, per, examples, thr


def score_band(gt, frames, a, info):
    band = getattr(a, "size_band", None)
    if not band:
        return score_core(gt, frames, a, info)
    # The frames are chosen ONCE, from the labels, at the reference width (--band-ref-width), so every setting of a
    # run (plain, SAHI, any --width) is scored on the same frames.
    width = getattr(a, "band_ref_width", 1920)
    kept = size_band_frames(gt, width, band, a.band_top)
    if not kept:
        # e.g. Okutama at its native 3840 px has no frame in 40-60 px. Do not abort a multi-setting run:
        # report the full set and say so (frames_kept = 0).
        print(f"WARNING: --size-band {band[0]:g} {band[1]:g}: no frame has a median person height in that band "
              f"(with at least 2 people) at the reference width {width}; scoring the full set.",
              flush=True)
        res, per, examples, thr = score_core(gt, frames, a, info)
        res["size_band"] = {"min_px": band[0], "max_px": band[1], "ref_width": width, "frames_kept": 0,
                            "frames_total": len(gt), "people_kept": 0, "kept_per_video": {},
                            "note": "no frames in band; every number in this result is the full set"}
        res["full_set"] = {k: res[k] for k in ("frames", "scoring", "ms_per_frame", "groups", "operating")}
        return res, per, examples, thr
    res, per, examples, thr = score_core({i: gt[i] for i in kept}, frames, a, info)
    full = score_core(gt, frames, a, info)[0]
    per_video = defaultdict(lambda: [0, 0])
    for i in gt:
        per_video[condition(i)][1] += 1
    for i in kept:
        per_video[condition(i)][0] += 1
    res["size_band"] = {"min_px": band[0], "max_px": band[1], "ref_width": width, "frames_kept": len(kept),
                        "frames_total": len(gt), "people_kept": sum(len(gt[i]["boxes"]) for i in kept),
                        "kept_per_video": {c: {"kept": k, "total": t} for c, (k, t) in sorted(per_video.items())}}
    res["full_set"] = {k: full[k] for k in ("frames", "scoring", "ms_per_frame", "groups", "operating")}
    return res, per, examples, thr


def score_core(gt, frames, a, info):
    per = prepare(gt, frames, a.band_top)
    imgs = sorted(per)
    val = [i for i in imgs if frame_no(i) <= a.val_max_frame]
    rep = [i for i in imgs if frame_no(i) > a.val_max_frame]
    split_note = f"threshold from frames <= {a.val_max_frame}, reported on frames > {a.val_max_frame}"
    if not val or not rep:
        val = rep = imgs
        split_note = "no frame numbers: threshold chosen and reported on the same frames"
    thr, rule = choose_threshold(per, val, a.recall_target)

    conds = sorted({condition(i) for i in imgs})
    groups = {"overall": group_metrics(per, imgs)}
    groups["overall"]["AP50_CI95"] = ap_interval(per, imgs, a.boot)
    for c in conds:
        cim = [i for i in imgs if condition(i) == c]
        groups[c] = group_metrics(per, cim)
        groups[c]["AP50_CI95"] = ap_interval(per, cim, a.boot)  # same block bootstrap, per condition / video

    op_all, examples = operating(per, rep, thr)
    op = {"overall": op_all}
    for c in conds:
        op[c] = operating(per, [i for i in rep if condition(i) == c], thr)[0]

    secs = [f.get("sec") for i, f in sorted(frames.items()) if f.get("sec") is not None][3:]
    result = {**info, "frames": len(imgs),
              "scoring": {"band_top": a.band_top, "threshold": thr, "threshold_rule": rule, "split": split_note,
                          "recall_target": a.recall_target},
              "ms_per_frame": 1000 * statistics.median(secs) if secs else None,
              "groups": groups, "operating": op}
    return result, per, examples, thr


# ---------- error crops ----------
def save_crops(examples, per, thr, path: Path, kind: str, n: int, cols: int = 6, cell: int = 160):
    """Grid of thumbnails. Labelled people green, predictions above the threshold red,
    the false alarm (kind fp) or missed person (kind miss) drawn thick."""
    from PIL import ImageDraw

    if kind == "fp":
        items = sorted(examples, key=lambda e: -e[0])[:n]
    else:
        items = sorted(examples, key=lambda e: -e[0])[:n]  # biggest missed people first
    if not items:
        return None
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cell, rows * (cell + 16)), "white")
    draw_sheet = ImageDraw.Draw(sheet)
    for k, (val, img, box, label) in enumerate(items):
        with Image.open(img) as im:
            im = im.convert("RGB")
            bw, bh = box[2] - box[0], box[3] - box[1]
            side = max(96.0, 3 * max(bw, bh))
            cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
            x0 = int(min(max(0, cx - side / 2), max(0, im.width - side)))
            y0 = int(min(max(0, cy - side / 2), max(0, im.height - side)))
            crop = im.crop((x0, y0, x0 + int(side), y0 + int(side)))
        sc = cell / crop.width
        crop = crop.resize((cell, cell))
        d = ImageDraw.Draw(crop)

        def rect(b, colour, width):
            d.rectangle([(b[0] - x0) * sc, (b[1] - y0) * sc, (b[2] - x0) * sc, (b[3] - y0) * sc], outline=colour, width=width)

        for g in per[img]["gts"]:
            rect(g, (0, 200, 0), 1)
        for s, b in per[img]["dets"]:
            if s >= thr:
                rect(b, (230, 0, 0), 1)
        rect(box, (230, 0, 0) if kind == "fp" else (255, 200, 0), 3)
        r, c = divmod(k, cols)
        sheet.paste(crop, (c * cell, r * (cell + 16)))
        caption = f"{label} {val:.2f}" if kind == "fp" else f"{label} h={val:.0f}"
        draw_sheet.text((c * cell + 3, r * (cell + 16) + cell + 2), caption, fill="black")
    sheet.save(path)
    return path


# ---------- output ----------
def print_table(res):
    for name, reason in res.get("excluded_videos", {}).items():
        print(f"EXCLUDED video {name}: {reason}")
    sb = res.get("size_band")
    if sb and sb["frames_kept"] == 0:
        print(f"\n#### NO FRAMES in the {sb['min_px']:g}-{sb['max_px']:g} px band: the table below is the FULL set")
        print_one(res)
        return
    if sb:
        print(f"\n#### MAIN RESULT: frames with median person height {sb['min_px']:g}-{sb['max_px']:g} px"
              f" at reference width {sb['ref_width']} (>= 2 people): "
              f"{sb['frames_kept']} of {sb['frames_total']} frames, {sb['people_kept']} people")
        print("     frames kept per video: " + ", ".join(f"{c} {v['kept']}/{v['total']}" for c, v in sb["kept_per_video"].items()))
    print_one(res)
    if sb:
        print("\n#### ALONGSIDE: the full set, no size filter")
        print_one({**res, **res["full_set"], "size_band": None})


def print_one(res):
    sc = res.get("scoring", {})
    print(f"\n{res['name']} [{res['mode']}]  weights: {res['weights']}  band_top={sc.get('band_top', 0)}")
    print(f"{'group':<10}{'frames':>7}{'people':>8}{'AP50':>8}{'95% CI':>14}{'AP30':>8}{'P@.25':>8}{'R@.25':>8}{'bestF1':>8}{'@conf':>7}")
    for g, m in res["groups"].items():
        ci = m.get("AP50_CI95") or [None, None]
        cis = f"{ci[0]:.2f}-{ci[1]:.2f}" if ci[0] is not None else "-"
        print(f"{g:<10}{m['frames']:>7}{m['n_gt']:>8}{m['AP50']:>8.3f}{cis:>14}{m['AP30']:>8.3f}{m[f'P@{REPORT_CONF}']:>8.3f}"
              f"{m[f'R@{REPORT_CONF}']:>8.3f}{m['best_F1']:>8.3f}{m['best_conf']:>7.2f}")
    ci = res["groups"]["overall"].get("AP50_CI95")
    if ci and ci[0] is not None:
        print(f"AP50 95% interval (block bootstrap): {ci[0]:.3f} - {ci[1]:.3f}")
    if "operating" in res:
        o = res["operating"]["overall"]
        print(f"\nthreshold {sc['threshold']:.3f} ({sc['threshold_rule']}; {sc['split']})")
        print(f"  on report frames: P {o['P']:.3f}  R {o['R']:.3f}  hit P {o['hit_P']:.3f}  hit R {o['hit_R']:.3f}"
              f"  ({o['frames']} frames, {o['n_gt']} people)")
        print(f"  false alarms: {o['false_alarms']}")
        print(f"  misses: {o['misses']}  by size: {o['miss_sizes']}")
        for c, m in res["operating"].items():
            if c != "overall":
                print(f"  {c:<8} P {m['P']:.3f}  R {m['R']:.3f}  hit R {m['hit_R']:.3f}")
    if res.get("ms_per_frame") is not None:
        print(f"median time per frame: {res['ms_per_frame']:.0f} ms")


def save_dets(path: Path, info, frames, a):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**info, "data_dir": str(a.data_dir), "split": a.split, "frames": frames}))


def run_and_save(weights, name, a, gt=None):
    """Predict, save detections, return (info, frames, gt)."""
    gt = gt or load_gt(a.data_dir, a.split)
    frames = predict_frames(weights, list(gt), a)
    info = {"name": name, "mode": a.mode, "weights": str(weights), "settings": settings_of(a)}
    save_dets(a.out / f"{tag_of(a, name)}.dets.json", info, frames, a)
    return info, frames, gt


def tag_of(a, name):
    return a.tag or f"{name}_{a.mode}"


def evaluate(weights, name, a):
    """Run the model and score it (used by test_runs/model1.py)."""
    info, frames, gt = run_and_save(weights, name, a)
    return score(gt, frames, a, info)[0]


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", help="model weights (not needed with --rescore)")
    ap.add_argument("--rescore", type=Path, help="score a saved .dets.json instead of running the model")
    ap.add_argument("--name", help="label for the results (default: weights folder name)")
    ap.add_argument("--tag", help="file name stem for the outputs (default: <name>_<mode>)")
    ap.add_argument("--mode", choices=["sahi", "plain"], default="sahi")
    ap.add_argument("--data-dir", type=Path, default=ROOT / "datasets" / "uavsar_test")
    ap.add_argument("--split", default="test")
    ap.add_argument("--slice", type=int, default=640)
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--merge", default="GREEDYNMM", choices=["GREEDYNMM", "NMM", "NMS", "LSNMS"])
    ap.add_argument("--match-metric", default="IOS", choices=["IOS", "IOU"], help="SAHI merge overlap measure")
    ap.add_argument("--match-thr", type=float, default=0.5, help="SAHI merge overlap threshold")
    ap.add_argument("--no-full-pass", action="store_true", help="skip the extra whole-frame prediction")
    ap.add_argument("--conf", type=float, default=0.05, help="lowest confidence kept; the sweep needs it low")
    ap.add_argument("--imgsz", type=int, default=640, help="plain mode only; multiple of 32 (640, 1280, 1920)")
    ap.add_argument("--width", type=int, default=None,
                    help="resize every frame to this width before inference (resolution sweep); boxes are mapped back")
    ap.add_argument("--device", default=None, help="e.g. cuda:0 or cpu")
    ap.add_argument("--val-max-frame", type=int, default=25, help="frames 1..N of each clip choose the threshold")
    ap.add_argument("--recall-target", type=float, default=0.95)
    ap.add_argument("--band-top", type=float, default=0.0, help="ignore boxes whose bottom is in this top fraction")
    ap.add_argument("--band-ref-width", type=int, default=1920,
                    help="with --size-band: labelled person heights are scaled to this frame width (orig width -> "
                         "this width) before the band test; the frame set is the same for every setting")
    ap.add_argument("--size-band", type=float, nargs=2, metavar=("MIN", "MAX"), default=None,
                    help="score only frames whose median labelled person height (px, scaled to --band-ref-width) is "
                         "in [MIN, MAX] with at least 2 people; the full set is reported alongside. Labels only, "
                         "never model output")
    ap.add_argument("--exclude-videos", nargs="+", metavar="V", default=None,
                    help="video names (as in the group column) to leave out of labels and detections")
    ap.add_argument("--exclude-file", type=Path, default=None,
                    help='list of videos to leave out, one per line, "name  # reason"; outputs get an _excl suffix')
    ap.add_argument("--boot", type=int, default=500, help="bootstrap resamples for the AP50 interval")
    ap.add_argument("--crops", type=int, default=0, help="write grids of the N worst false alarms and misses")
    ap.add_argument("--out", type=Path, default=ROOT / "testing" / "results")
    return ap


def main():
    a = build_parser().parse_args()
    if a.rescore:
        saved = json.loads(a.rescore.read_text())
        gt = load_gt(Path(saved.get("data_dir", a.data_dir)), saved.get("split", a.split))
        info = {k: saved[k] for k in ("name", "mode", "weights", "settings")}
        frames = saved["frames"]
        stem = a.tag or a.rescore.name.replace(".dets.json", "")
    else:
        if not a.weights:
            raise SystemExit("--weights or --rescore is required")
        weights = Path(a.weights)
        name = a.name or (weights.parent.parent.name if weights.name == "best.pt" else weights.stem)
        info, frames, gt = run_and_save(weights, name, a)
        stem = tag_of(a, name)
    if a.band_top > 0:
        stem += f"_band{a.band_top:g}"
    if a.size_band:
        stem += f"_size{a.size_band[0]:g}-{a.size_band[1]:g}"
    if a.exclude_videos or a.exclude_file:
        stem += "_excl"
    res, per, examples, thr = score(gt, frames, a, info)
    print_table(res)
    a.out.mkdir(parents=True, exist_ok=True)
    out = a.out / f"{stem}.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"\nsaved {out}")
    if a.crops:
        for kind in ("fp", "miss"):
            p = save_crops(examples[kind], per, thr, a.out / f"{stem}_{kind}.png", kind, a.crops)
            if p:
                print(f"saved {p}")


if __name__ == "__main__":
    main()
