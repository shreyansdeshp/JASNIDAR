"""Build the mixed training set: VisDrone 55% / HERIDAL 30% / SARD 15% from the size-matched tile folders.

Reads   datasets/visdrone_tiled_v2, datasets/heridal_v2, datasets/sard_fixed   (YOLO tiles, one class)
Writes  <dst>/images/{train,val}, <dst>/labels/{train,val}, <dst>/data.yaml, <dst>/mix_manifest.json
Files are COPIED (no symlinks) so the folder can be zipped and moved to another computer. data.yaml has no absolute
path: Ultralytics then uses the folder that holds data.yaml.

Train: about --total tiles, split by --shares. Per source:
  - quota = total * share; no tile is used twice;
  - empty tiles (no label lines) are capped at --empty-cap (default 35%) of the quota;
  - at most --max-per-source tiles come from one source image (a frame, or a SARD frame's 3x3 tiles). Tiles are drawn
    round-robin over source images in a shuffled order, so the cap is met and the draw is spread over many images;
  - fixed --seed. File names get the prefix vd_ / hd_ / sd_.
Val: every val tile of each source except the names in data_prep/val_exclude.txt (near-copies of train frames).
--val-max-visdrone N keeps a random sample of N VisDrone val tiles (fixed seed, same people/empty ratio) so the val
set is not dominated by VisDrone; it does not touch the train draw.
A source that cannot fill its quota under these rules is reported as a shortfall; nothing is silently re-balanced.

Usage (repo root):
    python data_prep/make_val_exclude.py            # once, writes data_prep/val_exclude.txt
    python data_prep/build_mix.py --dst datasets/mix_v1 [--total 15000] [--seed 0]
"""
import argparse
import json
import os
import random
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_datasets import DS, IMG_EXT, image_size  # noqa: E402

SOURCES = {  # key: (folder, prefix, share)
    "visdrone": ("visdrone_tiled_v2", "vd_", 0.55),
    "heridal": ("heridal_v2", "hd_", 0.30),
    "sard": ("sard_fixed", "sd_", 0.15),
}


def source_of(img):
    return Path(img).stem.split(".rf.")[0].rsplit("_x", 1)[0]


def has_people(lbl):
    return lbl.exists() and any(l.strip() for l in lbl.read_text().splitlines())


def list_tiles(folder, split):
    imgs = sorted(e.name for e in os.scandir(DS / folder / "images" / split) if e.name.lower().endswith(IMG_EXT))
    lbl_dir = DS / folder / "labels" / split
    return [(n, has_people(lbl_dir / (Path(n).stem + ".txt"))) for n in imgs]


def draw(tiles, n, cap, rng):
    """Pick up to n tiles, at most cap per source image, round-robin over shuffled sources."""
    by_src = defaultdict(list)
    for t in tiles:
        by_src[source_of(t)].append(t)
    srcs = sorted(by_src)
    rng.shuffle(srcs)
    for s in srcs:
        rng.shuffle(by_src[s])
    picked = []
    for rnd in range(cap):
        for s in srcs:
            if len(picked) >= n:
                return picked
            if rnd < len(by_src[s]):
                picked.append(by_src[s][rnd])
    return picked


def heights(folder, split, names):
    """Person heights in px for the given tile names (label height x image height from the header)."""
    out = []
    for n in names:
        size = image_size(DS / folder / "images" / split / n)
        lbl = DS / folder / "labels" / split / (Path(n).stem + ".txt")
        if not size or not lbl.exists():
            continue
        for line in lbl.read_text().splitlines():
            v = line.split()
            if len(v) == 5:
                out.append(float(v[4]) * size[1])
    return out


def median(v):
    v = sorted(v)
    return round(v[len(v) // 2], 1) if v else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dst", default=str(DS / "mix_v1"))
    ap.add_argument("--total", type=int, default=15000, help="train tiles in the mix")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--empty-cap", type=float, default=0.35, help="max share of empty tiles per source quota")
    ap.add_argument("--max-per-source", type=int, default=8, help="max tiles from one source image")
    ap.add_argument("--exclude", default=str(Path(__file__).resolve().parent / "val_exclude.txt"))
    ap.add_argument("--val-max-visdrone", type=int, default=None,
                    help="keep at most N VisDrone val tiles (random, seeded, people/empty ratio kept); default: all")
    ap.add_argument("--force", action="store_true", help="overwrite a non-empty --dst")
    a = ap.parse_args()

    dst = Path(a.dst)
    if dst.exists() and any(dst.iterdir()):
        if not a.force:
            sys.exit(f"{dst} is not empty; choose another --dst or pass --force")
        shutil.rmtree(dst)
    exclude = set()
    if Path(a.exclude).exists():
        exclude = {l.strip() for l in Path(a.exclude).read_text().splitlines() if l.strip()}
    else:
        print(f"warning: {a.exclude} not found; no val tiles excluded")
    for sp in ("train", "val"):
        (dst / "images" / sp).mkdir(parents=True)
        (dst / "labels" / sp).mkdir(parents=True)

    rng = random.Random(a.seed)
    manifest = {"seed": a.seed, "total": a.total, "empty_cap": a.empty_cap, "max_per_source": a.max_per_source, "sources": {}}
    rows = []
    for key, (folder, prefix, share) in SOURCES.items():
        quota = round(a.total * share)
        tiles = list_tiles(folder, "train")
        people = [n for n, p in tiles if p]
        empty = [n for n, p in tiles if not p]
        n_empty = min(len(empty), int(a.empty_cap * quota))
        pick_e = draw(empty, n_empty, a.max_per_source, rng)
        pick_p = draw(people, quota - len(pick_e), a.max_per_source, rng)
        chosen = pick_p + pick_e
        if len(chosen) < quota:
            print(f"shortfall: {key} gets {len(chosen)} of {quota} tiles "
                  f"({len(people)} people tiles and {len(empty)} empty tiles available, cap {a.max_per_source}/source image)")
        # val: all tiles of this source minus the exclusion list
        val_all = list_tiles(folder, "val")
        val = [(n, p) for n, p in val_all if n not in exclude]
        val_before = len(val)
        if key == "visdrone" and a.val_max_visdrone and len(val) > a.val_max_visdrone:
            vrng = random.Random(a.seed + 1)  # separate stream: the train draw is unchanged
            v_people = [t for t in val if t[1]]
            v_empty = [t for t in val if not t[1]]
            n_p = round(a.val_max_visdrone * len(v_people) / len(val))
            val = sorted(vrng.sample(v_people, n_p) + vrng.sample(v_empty, a.val_max_visdrone - n_p))
        for split, items in (("train", [(n, True) for n in chosen]), ("val", val)):
            for n, _ in items:
                stem = Path(n).stem
                shutil.copyfile(DS / folder / "images" / split / n, dst / "images" / split / (prefix + n))
                lbl = DS / folder / "labels" / split / (stem + ".txt")
                out_lbl = dst / "labels" / split / (prefix + stem + ".txt")
                if lbl.exists():
                    shutil.copyfile(lbl, out_lbl)
                else:
                    out_lbl.write_text("")
        h_tr, h_va = heights(folder, "train", chosen), heights(folder, "val", [n for n, _ in val])
        n_src = len({source_of(n) for n in chosen})
        e_tr = len(pick_e)
        rows.append((key, quota, len(chosen), e_tr, n_src, median(h_tr), len(val), len(val_all) - val_before, median(h_va)))
        manifest["sources"][key] = {
            "folder": folder, "prefix": prefix, "share": share, "quota": quota, "train_tiles": len(chosen),
            "train_empty": e_tr, "train_source_images": n_src, "train_median_person_px": median(h_tr),
            "val_tiles": len(val), "val_excluded": len(val_all) - val_before, "val_sampled_from": val_before,
            "val_empty": sum(1 for n, p in val if not p), "val_median_person_px": median(h_va)}

    (dst / "data.yaml").write_text("train: images/train\nval: images/val\nnc: 1\nnames:\n  0: person\n")
    (dst / "mix_manifest.json").write_text(json.dumps(manifest, indent=1))

    tot = sum(r[2] for r in rows)
    print(f"\nmix written to {dst}  (seed {a.seed})")
    print(f"{'source':9}{'quota':>7}{'train':>7}{'share':>7}{'empty':>7}{'empty%':>8}{'src imgs':>9}{'med px':>8}"
          f"{'val':>7}{'val excl':>9}{'val med px':>11}")
    for key, quota, n, e, ns, mh, nv, nx, mv in rows:
        print(f"{key:9}{quota:>7}{n:>7}{100 * n / max(1, tot):>6.1f}%{e:>7}{100 * e / max(1, n):>7.1f}%{ns:>9}{str(mh):>8}"
              f"{nv:>7}{nx:>9}{str(mv):>11}")
    te = sum(r[3] for r in rows)
    print(f"{'total':9}{'':>7}{tot:>7}{'':>7}{te:>7}{100 * te / max(1, tot):>7.1f}%{'':>9}{'':>8}{sum(r[6] for r in rows):>7}{sum(r[7] for r in rows):>9}")


if __name__ == "__main__":
    main()
