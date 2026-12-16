"""Fix the Kaggle SARD copy: un-stretch the tiles and split by blocks of frames.

The Kaggle copy is Roboflow "Sard v17 TILES_3x3" (see datasets/raw/sard/search-and-rescue/README.roboflow.txt):
each frame was cut into 3x3 tiles of 640x360 and every tile was stretched to 640x640 ("Resize to 640x640
(Stretch)"). People are 1.78x too tall: median height 82 px, height:width 2.39, against 1.46 on the UAV-SAR test
set. Resizing each tile back to 640x360 gives median 46 px and height:width 1.35. YOLO labels are normalised, so
they stay valid unchanged.

Splits: only Roboflow's train (4041) and test (570) folders have labels; its "valid" folder (1115 images) has none
and is skipped. Roboflow split per tile, and 194 of 197 test frames have a training frame within 2 numbers, so the
two labelled folders are pooled and re-split by blocks of --block consecutive frame numbers (gss<number>): all
tiles of a frame, and its neighbouring frames, land in the same split.

Output: <dst>/images/{train,val}/*.jpg and <dst>/labels/{train,val}/*.txt

Usage:
    python data_prep/fix_sard.py
    python data_prep/fix_sard.py --limit 40     # quick look
"""
import argparse
import os
import hashlib
import re
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "datasets" / "raw" / "sard" / "search-and-rescue"


def frame_key(stem, block):
    m = re.match(r"([a-z]+)(\d+)_jpg", stem)
    return f"{m.group(1)}_{int(m.group(2)) // block}" if m else stem.split(".rf.")[0]


def split_of(key, val_frac, seed):
    h = int(hashlib.md5(f"{seed}-{key}".encode()).hexdigest(), 16) % 10000
    return "val" if h < val_frac * 10000 else "train"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=RAW)
    ap.add_argument("--dst", type=Path, default=ROOT / "datasets" / "sard_fixed")
    ap.add_argument("--block", type=int, default=50, help="consecutive frame numbers kept together")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--size", default="640x360", help="true tile size to restore")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    W, H = (int(v) for v in a.size.split("x"))

    items = []
    for sub in ("train", "test"):
        img_dir, lbl_dir = a.src / sub / "images", a.src / sub / "labels"
        if not lbl_dir.is_dir():
            continue
        items += [(p, lbl_dir / f"{p.stem}.txt") for p in sorted(img_dir.glob("*.jpg"))]
    if a.limit:
        items = items[: a.limit]
    done = set()  # already written (one directory listing per split; much faster than a check per file)
    for split in ("train", "val"):
        d = a.dst / "images" / split
        if d.is_dir():
            done |= {e.name for e in os.scandir(d) if not e.name.startswith(".")}
    counts = {"train": [0, 0], "val": [0, 0]}
    groups = {"train": set(), "val": set()}
    for img, lbl in items:
        key = frame_key(img.stem, a.block)
        split = split_of(key, a.val_frac, a.seed)
        out_img, out_lbl = a.dst / "images" / split, a.dst / "labels" / split
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)
        if img.name not in done:  # resumable: rerun to continue after an interruption
            with Image.open(img) as im:
                tmp = out_img / f".{img.name}.part"
                im.convert("RGB").resize((W, H), Image.LANCZOS).save(tmp, format="JPEG", quality=95)
                os.replace(tmp, out_img / img.name)  # whole file or nothing, if the run is cut off
        text = lbl.read_text() if lbl.exists() else ""
        (out_lbl / f"{img.stem}.txt").write_text(text)
        counts[split][0] += 1
        counts[split][1] += sum(1 for line in text.splitlines() if len(line.split()) == 5)
        groups[split].add(key)
    shared = groups["train"] & groups["val"]
    for s, (n, p) in counts.items():
        print(f"{s}: {n} tiles, {p} people, {len(groups[s])} frame blocks")
    print(f"frame blocks in both splits: {len(shared)} (must be 0) -> {a.dst}")


if __name__ == "__main__":
    main()
