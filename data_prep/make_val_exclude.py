"""Write data_prep/val_exclude.txt: val tiles whose source frame is within 2 frame numbers of a train frame.

The group-block splits (heridal_v2, sard_fixed) never share a block, but a val block can sit next to a train block.
Frames on the two sides of that edge are near-copies, so build_mix.py drops them from the val set. Nothing is deleted or moved.
One val image file name per line (every tile of an affected source frame), in the same naming as the dataset folders.

Usage (repo root): python data_prep/make_val_exclude.py [--gap 2]
"""
import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_datasets import DS, IMG_EXT, source_key  # noqa: E402


def names(d):
    return sorted(e.name for e in os.scandir(d) if e.name.lower().endswith(IMG_EXT))


def source(img):
    return Path(img).stem.split(".rf.")[0].rsplit("_x", 1)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gap", type=int, default=2, help="frame-number distance that counts as a near-copy")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "val_exclude.txt"))
    a = ap.parse_args()
    lines = []
    for ds in ("heridal_v2", "sard_fixed"):
        train = defaultdict(set)
        for img in names(DS / ds / "images" / "train"):
            k = source_key(ds, source(img) + ".jpg")
            if k:
                train[k[0]].add(k[1])
        val = names(DS / ds / "images" / "val")
        bad_src, bad_files = set(), []
        all_src = set()
        for img in val:
            s = source(img)
            all_src.add(s)
            k = source_key(ds, s + ".jpg")
            if k and any(abs(k[1] - t) <= a.gap for t in train[k[0]]):
                bad_src.add(s)
                bad_files.append(img)
        print(f"{ds}: {len(bad_src)} of {len(all_src)} val source frames excluded = {len(bad_files)} of {len(val)} val tiles")
        lines += bad_files
    Path(a.out).write_text("\n".join(lines) + "\n")
    print(f"wrote {len(lines)} names to {a.out}")


if __name__ == "__main__":
    main()
