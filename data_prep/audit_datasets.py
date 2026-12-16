"""Audit every dataset: real image resolutions, label sanity and person sizes. Resumable.

For every image it reads the true pixel size from the file header (no decoding), reads its labels in the
dataset's own format, and records each person's box size in pixels. Results are cached per image in
<out>/cache/<dataset>.jsonl, so the scan can run in short chunks (--budget seconds) and resume where it stopped.
When every dataset is complete, --report writes <out>/audit.md and <out>/audit.json.

Datasets and formats (paths relative to datasets/):
    visdrone_raw     raw/visdrone/VisDrone2019-DET-{train,val}/...   VisDrone csv (x,y,w,h,score,cat,trunc,occ)
    heridal_raw      raw/heridal/heridal/train + _annotations.csv     Roboflow csv (filename,w,h,class,x1,y1,x2,y2)
    sard_raw         raw/sard/search-and-rescue/{train,valid,test}    YOLO
    visdrone         visdrone/{images,labels}/{train,val}             YOLO (converted full frames)
    visdrone_tiled   visdrone_tiled/...                               YOLO tiles
    heridal          heridal/...                                      YOLO tiles (older 10% val)
    heridal_val15    heridal_val15/...                                YOLO tiles (15% val, used in s2)
    sard             sard/...                                         YOLO (used in s3)
    uavsar_test      uavsar_test/{images,labels}/test                 YOLO (test set)
    visdrone_tiled_v2 visdrone_tiled_v2/...                           YOLO tiles (size-matched, official split)
    heridal_v2       heridal_v2/...                                   YOLO tiles (group-block split, 20 frames/block)
    sard_fixed       sard_fixed/...                                   YOLO 640x360 (un-stretched, 50-frame block split)
    okutama_test     okutama_test/{images,labels}/test                YOLO (4K frames, test set only)

Usage (from the repo root; repeat the first line until it prints "all datasets complete"):
    python data_prep/audit_datasets.py --budget 150
    python data_prep/audit_datasets.py --report
"""
import argparse
import csv
import json
import os
import random
import re
import struct
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DS = ROOT / "datasets"
IMG_EXT = (".jpg", ".jpeg", ".png")
TINY = 8  # px: a box narrower or shorter than this is flagged as tiny
# large derived tile sets: person sizes from a fixed random sample per split; the leak check still uses every name
SAMPLE = {"visdrone_tiled": 1500, "heridal": 1000, "heridal_val15": 1500, "visdrone": 1000, "sard": 1500,
          "visdrone_tiled_v2": 1500, "heridal_v2": 1500}
# datasets split by blocks of consecutive frame numbers: (group, number // block) must never appear in both splits
BLOCK = {"heridal_v2": 20, "sard_fixed": 50}


# ---------- image size from the header ----------
def image_size(path):
    with open(path, "rb") as f:
        head = f.read(26)
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            w, h = struct.unpack(">II", head[16:24])
            return w, h
        if head[:2] != b"\xff\xd8":
            return None
        f.seek(2)
        while True:
            m = f.read(2)
            if len(m) < 2 or m[0] != 0xFF:
                return None
            if m[1] in (0xD8, 0x01) or 0xD0 <= m[1] <= 0xD7:
                continue
            seg = f.read(2)
            if len(seg) < 2:
                return None
            ln = struct.unpack(">H", seg)[0]
            if m[1] in (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF):
                f.read(1)
                h, w = struct.unpack(">HH", f.read(4))
                return w, h
            f.seek(ln - 2, 1)


# ---------- dataset definitions ----------
def yolo_split(root, split, img_sub="images", lbl_sub="labels"):
    return {"split": split, "images": root / img_sub / split, "labels": root / lbl_sub / split}


def datasets():
    vd = DS / "raw" / "visdrone"
    out = {
        "visdrone_raw": {"kind": "visdrone", "splits": [
            {"split": s, "images": vd / f"VisDrone2019-DET-{s}" / f"VisDrone2019-DET-{s}" / "images",
             "labels": vd / f"VisDrone2019-DET-{s}" / f"VisDrone2019-DET-{s}" / "annotations"} for s in ("train", "val")]},
        "heridal_raw": {"kind": "heridal_csv", "splits": [
            {"split": "train", "images": DS / "raw" / "heridal" / "heridal" / "train",
             "labels": DS / "raw" / "heridal" / "heridal" / "train" / "_annotations.csv"}]},
        "sard_raw": {"kind": "yolo", "splits": [
            {"split": s, "images": DS / "raw" / "sard" / "search-and-rescue" / s / "images",
             "labels": DS / "raw" / "sard" / "search-and-rescue" / s / "labels"} for s in ("train", "valid", "test")]},
        "uavsar_test": {"kind": "yolo", "splits": [yolo_split(DS / "uavsar_test", "test")]},
        "okutama_test": {"kind": "yolo", "splits": [yolo_split(DS / "okutama_test", "test")]},
    }
    for name in ("visdrone", "visdrone_tiled", "heridal", "heridal_val15", "sard",
                 "visdrone_tiled_v2", "heridal_v2", "sard_fixed"):
        out[name] = {"kind": "yolo", "splits": [yolo_split(DS / name, s) for s in ("train", "val")]}
    return out


def list_images(d):
    if not d.is_dir():
        return []
    return sorted(e.name for e in os.scandir(d) if e.name.lower().endswith(IMG_EXT))


# ---------- label readers: return (boxes, info) with boxes as [w_px, h_px, x1, y1, x2, y2] ----------
def read_yolo(lbl_path, W, H):
    info = Counter()
    boxes = []
    if not lbl_path.exists():
        info["no_label_file"] += 1
        return boxes, info
    for line in lbl_path.read_text().splitlines():
        v = line.split()
        if not v:
            continue
        if len(v) != 5:
            info["bad_line"] += 1
            continue
        c, cx, cy, bw, bh = v[0], *map(float, v[1:])
        if c != "0":
            info["class_not_0"] += 1
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < bw <= 1.001 and 0 < bh <= 1.001):
            info["out_of_range"] += 1
            continue
        x1, y1, x2, y2 = (cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H
        boxes.append([round(bw * W, 1), round(bh * H, 1), round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)])
    return boxes, info


def read_visdrone(ann_path, W, H):
    info = Counter()
    boxes = []
    if not ann_path.exists():
        info["no_label_file"] += 1
        return boxes, info
    for line in ann_path.read_text().splitlines():
        v = line.strip().split(",")
        if len(v) < 8:
            continue
        x, y, w, h, score, cat, trunc, occ = (int(float(t)) for t in v[:8])
        if cat == 0:
            info["ignored_region"] += 1
            continue
        if score == 0 or cat not in (1, 2):
            continue
        info[f"occlusion_{occ}"] += 1
        info[f"truncation_{trunc}"] += 1
        if w <= 0 or h <= 0:
            info["out_of_range"] += 1
            continue
        boxes.append([w, h, x, y, x + w, y + h])
    return boxes, info


def load_heridal_csv(csv_path):
    table = defaultdict(list)
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            table[row["filename"]].append(row)
    return table


# ---------- scanning ----------
def scan(budget):
    out_dir = ROOT / "test_runs" / "audit" / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    all_done = True
    for name, spec in datasets().items():
        cache = out_dir / f"{name}.jsonl"
        done = set()
        if cache.exists():
            for line in cache.read_text().splitlines():
                try:
                    r = json.loads(line)
                    done.add((r["split"], r["img"]))
                except json.JSONDecodeError:
                    pass
        marker = out_dir / f"{name}.complete"
        if marker.exists():
            continue
        csv_table = None
        with open(cache, "a") as fout:
            for sp in spec["splits"]:
                imgs = list_images(sp["images"])
                if name in SAMPLE:
                    (out_dir / f"{name}_{sp['split']}.names").write_text("\n".join(imgs))
                    if len(imgs) > SAMPLE[name]:
                        imgs = sorted(random.Random(0).sample(imgs, SAMPLE[name]))
                if spec["kind"] == "heridal_csv" and csv_table is None and imgs:
                    csv_table = load_heridal_csv(sp["labels"])
                for img in imgs:
                    if (sp["split"], img) in done:
                        continue
                    if time.time() - t0 > budget:
                        print(f"budget reached in {name}/{sp['split']}; run again to continue", flush=True)
                        return False
                    size = image_size(sp["images"] / img)
                    if size is None:
                        rec = {"split": sp["split"], "img": img, "size": None, "boxes": [], "info": {"unreadable": 1}}
                    else:
                        W, H = size
                        if spec["kind"] == "yolo":
                            boxes, info = read_yolo(sp["labels"] / (Path(img).stem + ".txt"), W, H)
                        elif spec["kind"] == "visdrone":
                            boxes, info = read_visdrone(sp["labels"] / (Path(img).stem + ".txt"), W, H)
                        else:
                            info = Counter()
                            boxes = []
                            rows = csv_table.get(img, [])
                            for r in rows:
                                if (int(r["width"]), int(r["height"])) != (W, H):
                                    info["csv_size_mismatch"] += 1
                                x1, y1, x2, y2 = (float(r[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
                                boxes.append([x2 - x1, y2 - y1, x1, y1, x2, y2])
                        rec = {"split": sp["split"], "img": img, "size": [W, H], "boxes": boxes, "info": dict(info)}
                    fout.write(json.dumps(rec) + "\n")
            # orphan labels (label files with no image)
        marker.write_text("done")
        print(f"{name}: complete", flush=True)
    print("all datasets complete" if all_done else "", flush=True)
    return True


# ---------- report ----------
def pct(v, p):
    if not v:
        return None
    v = sorted(v)
    return v[min(len(v) - 1, int(p * (len(v) - 1)))]


def source_key(name, img):
    """(group, number) used for the near-copy leak check, or None."""
    stem = Path(img).stem
    if name.startswith("heridal"):
        m = re.search(r"([A-Za-z]+)_(\d+)_JPG", stem)
        return (m.group(1), int(m.group(2))) if m else None
    if name.startswith("sard"):
        m = re.match(r"([a-z]+)(\d+)_jpg", stem)
        return (m.group(1), int(m.group(2))) if m else None
    if name.startswith("visdrone"):
        m = re.match(r"(\d{7})_(\d{5})", stem)
        return (m.group(1), int(m.group(2))) if m else None
    return None


def summarise(name, recs, names=None):
    """names: {split: [all image names]} for sampled datasets (leak check uses every name)."""
    out = {"splits": {}}
    by_split = defaultdict(list)
    for r in recs:
        by_split[r["split"]].append(r)
    for split, rs in by_split.items():
        sizes = Counter(tuple(r["size"]) if r["size"] else None for r in rs)
        info = Counter()
        hs, ws, ar = [], [], []
        tiny = edge = 0
        per_size = defaultdict(list)
        empty = 0
        for r in rs:
            info.update(r["info"])
            if not r["boxes"]:
                empty += 1
            for bw, bh, x1, y1, x2, y2 in r["boxes"]:
                hs.append(bh)
                ws.append(bw)
                ar.append(bh / bw if bw else 0)
                per_size[tuple(r["size"])].append(bh)
                if bw < TINY or bh < TINY:
                    tiny += 1
                W, H = r["size"]
                if x1 <= 1 or y1 <= 1 or x2 >= W - 1 or y2 >= H - 1:
                    edge += 1
        stems = Counter(Path(r["img"]).stem.split(".rf.")[0] for r in rs)
        n = len(hs)
        out["splits"][split] = {
            "images": len(rs), "image_sizes": {f"{k[0]}x{k[1]}" if k else "unreadable": v for k, v in sizes.most_common()},
            "people": n, "empty_images": empty, "people_per_image": round(n / max(1, len(rs)), 2),
            "height_px": {"mean": round(sum(hs) / n, 1) if n else None, "p10": pct(hs, .1), "p50": pct(hs, .5), "p90": pct(hs, .9)},
            "width_px": {"mean": round(sum(ws) / n, 1) if n else None, "p50": pct(ws, .5)},
            "height_to_width_p50": round(pct(ar, .5), 2) if ar else None,
            "tiny_boxes": tiny, "boxes_touching_edge": edge,
            "files_per_source_frame": dict(Counter(stems.values())),
            "label_issues": {k: v for k, v in info.items() if not k.startswith(("occlusion", "truncation"))},
            "visdrone_occlusion": {k: v for k, v in info.items() if k.startswith("occlusion")},
            "height_p50_by_image_size": {f"{k[0]}x{k[1]}": {"people": len(v), "p50": pct(v, .5), "p10": pct(v, .1), "p90": pct(v, .9)}
                                         for k, v in sorted(per_size.items(), key=lambda kv: -len(kv[1]))},
        }
    # near-copy leak check between train and the held-out split
    splits = list(by_split)
    held = [s for s in splits if s != "train"]
    if "train" in splits and held:
        train_keys = defaultdict(set)
        train_src = set()
        blk = BLOCK.get(name)
        all_names = {sp: (names or {}).get(sp) or [r["img"] for r in by_split[sp]] for sp in splits}
        for img in all_names["train"]:
            k = source_key(name, img)
            src = Path(img).stem.split(".rf.")[0].rsplit("_x", 1)[0]
            train_src.add(src)
            if k:
                train_keys[k[0]].add(k[1])
        for s in held:
            srcs = {Path(img).stem.split(".rf.")[0].rsplit("_x", 1)[0] for img in all_names[s]}
            near = 0
            shared_blocks = set()
            min_gap = None
            for src in srcs:
                k = source_key(name, src + ".jpg")
                if k and any(abs(k[1] - t) <= 2 for t in train_keys[k[0]]):
                    near += 1
                if k and train_keys[k[0]]:
                    g = min(abs(k[1] - t) for t in train_keys[k[0]])
                    min_gap = g if min_gap is None else min(min_gap, g)
                    if blk and any(t // blk == k[1] // blk for t in train_keys[k[0]]):
                        shared_blocks.add((k[0], k[1] // blk))
            out["splits"][s]["source_frames"] = len(srcs)
            out["splits"][s]["same_source_in_train"] = len(srcs & train_src)
            out["splits"][s]["near_copy_in_train"] = near
            out["splits"][s]["min_frame_gap_to_train"] = min_gap
            if blk:
                out["splits"][s]["frame_block_size"] = blk
                out["splits"][s]["shared_frame_blocks_with_train"] = len(shared_blocks)
            if name.startswith("visdrone"):
                seq = lambda src: src.split("_")[0]
                out["splits"][s]["sequences_shared_with_train"] = len({seq(x) for x in srcs} & {seq(x) for x in train_src})
    return out


def report():
    cache_dir = ROOT / "test_runs" / "audit" / "cache"
    result = {}
    for name in datasets():
        f = cache_dir / f"{name}.jsonl"
        if not f.exists():
            continue
        recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        names = {}
        for nf in cache_dir.glob(f"{name}_*.names"):
            names[nf.stem[len(name) + 1:]] = [x for x in nf.read_text().splitlines() if x]
        result[name] = summarise(name, recs, names)
        if name in SAMPLE:
            result[name]["sampled_per_split"] = SAMPLE[name]
            for sp, lst in names.items():
                if sp in result[name]["splits"]:
                    result[name]["splits"][sp]["images_total"] = len(lst)
        result[name]["complete"] = (cache_dir / f"{name}.complete").exists()
    out = ROOT / "test_runs" / "audit"
    (out / "audit.json").write_text(json.dumps(result, indent=1))
    lines = ["| dataset | split | images | image sizes | people | empty | height mean / p10 / p50 / p90 px | width p50 | h:w p50 | tiny | issues |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, r in result.items():
        for split, s in r["splits"].items():
            total = f" of {s['images_total']} (sample)" if "images_total" in s else ""
            sizes = ", ".join(f"{k} ({v})" for k, v in list(s["image_sizes"].items())[:4])
            h = s["height_px"]
            issues = ", ".join(f"{k} {v}" for k, v in s["label_issues"].items()) or "-"
            leak = f"; near-copy in train {s['near_copy_in_train']}/{s['source_frames']}" if "near_copy_in_train" in s else ""
            if "shared_frame_blocks_with_train" in s:
                leak += f"; shared {s['frame_block_size']}-frame blocks {s['shared_frame_blocks_with_train']}, min gap {s['min_frame_gap_to_train']}"
            lines.append(f"| {name}{'' if r['complete'] else ' (partial)'} | {split} | {s['images']}{total} | {sizes} | {s['people']} | {s['empty_images']} | "
                         f"{h['mean']} / {h['p10']} / {h['p50']} / {h['p90']} | {s['width_px']['p50']} | {s['height_to_width_p50']} | "
                         f"{s['tiny_boxes']} | {issues}{leak} |")
    (out / "audit.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--budget", type=float, default=150, help="seconds to scan before stopping (resume by rerunning)")
    ap.add_argument("--report", action="store_true", help="write audit.md / audit.json from the cache")
    a = ap.parse_args()
    if a.report:
        report()
    else:
        scan(a.budget)


if __name__ == "__main__":
    main()
