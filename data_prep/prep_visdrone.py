"""VisDrone-DET (raw) to size-matched YOLO full frames, ready for tile_dataset.py.

Why: VisDrone mixes 11 frame sizes, and its median person height ranges from 17 px (1400x788) to 36 px (2000x1500),
well below the 30-80 px people we expect from our scan camera. Each frame is resized by a factor chosen for its
original size, so every size group lands near the same median person height (--target, default 48 px).
The factors were computed from the full audit of VisDrone train (test_runs/audit, 10 Dec):

    size        people   median h   factor   median after
    1400x1050    34100     23 px     2.00        46 px
    1360x765     17976     28 px     1.71        48 px
    1400x788     15665     17 px     2.00        34 px
    2000x1500    14629     36 px     1.33        48 px
    1920x1080     9197     27 px     1.78        48 px
    960x540       7863     20 px     2.00        40 px
    1916x1078     5603     23 px     2.00        46 px
    1398x1048     1064     34 px     1.41        48 px
    1389x1042      289     32 px     1.50        48 px
    (other sizes: 2.0)

Factors are capped at 2.0: beyond that the upscaled frames get too soft to resemble real camera frames.

Also, on every frame:
- people = pedestrian (1) + people (2); score-0 boxes and other classes are ignored;
- ignored regions (category 0) are filled grey, because they contain unlabelled people;
- people still smaller than --grey-below px (width or height) after scaling are filled grey and not labelled:
  too small to learn from, and left visible they would teach "a person is background";
- frames with no people are kept with probability --empty-keep (negatives).

Output: <dst>/images/<split>/*.jpg and <dst>/labels/<split>/*.txt (YOLO, class 0). Then tile, e.g.
    python data_prep/tile_dataset.py --images datasets/visdrone_sized/images/train \
        --labels datasets/visdrone_sized/labels/train --dst datasets/visdrone_tiled_v2 --force-split train \
        --min-vis 0.7 --grey-dropped --empty-ratio 0.5

Usage:
    python data_prep/prep_visdrone.py --split train
    python data_prep/prep_visdrone.py --split val
    python data_prep/prep_visdrone.py --split train --limit 20      # quick look
"""
import argparse
import os
import random
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "datasets" / "raw" / "visdrone"
GREY = (114, 114, 114)
MEDIAN_BY_SIZE = {  # median person height in px at native size, VisDrone train (full audit)
    (1400, 1050): 23, (1360, 765): 28, (1400, 788): 17, (2000, 1500): 36, (1920, 1080): 27,
    (960, 540): 20, (1916, 1078): 23, (1398, 1048): 34, (1389, 1042): 32,
}
MAX_FACTOR = 2.0


def factor_for(size, target):
    m = MEDIAN_BY_SIZE.get(size)
    if m is None:
        return MAX_FACTOR
    return round(min(MAX_FACTOR, max(1.0, target / m)), 2)


def raw_dirs(split):
    base = RAW / f"VisDrone2019-DET-{split}"
    nested = base / f"VisDrone2019-DET-{split}"
    base = nested if nested.is_dir() else base
    return base / "images", base / "annotations"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["train", "val"], required=True)
    ap.add_argument("--dst", type=Path, default=ROOT / "datasets" / "visdrone_sized")
    ap.add_argument("--target", type=float, default=48, help="median person height to aim for, px")
    ap.add_argument("--grey-below", type=float, default=8, help="grey out people narrower or shorter than this after scaling")
    ap.add_argument("--empty-keep", type=float, default=0.5, help="fraction of frames without people to keep")
    ap.add_argument("--limit", type=int, help="only the first N frames (quick check)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    img_dir, ann_dir = raw_dirs(a.split)
    out_img, out_lbl = a.dst / "images" / a.split, a.dst / "labels" / a.split
    out_img.mkdir(parents=True, exist_ok=True)
    out_lbl.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a.seed)

    anns = sorted(ann_dir.glob("*.txt"))
    if a.limit:
        anns = anns[: a.limit]
    kept = empty_dropped = people = greyed_small = greyed_regions = 0
    heights = []
    for ann in anns:
        img_path = img_dir / f"{ann.stem}.jpg"
        if not img_path.exists():
            continue
        persons, ignore = [], []
        for line in ann.read_text().splitlines():
            v = line.strip().split(",")
            if len(v) < 6:
                continue
            x, y, w, h, score, cat = (int(float(t)) for t in v[:6])
            if w <= 0 or h <= 0:
                continue
            if cat == 0:
                ignore.append((x, y, x + w, y + h))
            elif score != 0 and cat in (1, 2):
                persons.append((x, y, x + w, y + h))
        if not persons and rng.random() > a.empty_keep:
            empty_dropped += 1
            continue
        if (out_img / f"{ann.stem}.jpg").exists() and (out_lbl / f"{ann.stem}.txt").exists():
            kept += 1  # resumable: already written by an earlier run
            continue
        with Image.open(img_path) as im:
            im = im.convert("RGB")
            W0, H0 = im.size
            f = factor_for((W0, H0), a.target)
            if f != 1.0:
                im = im.resize((round(W0 * f), round(H0 * f)), Image.LANCZOS)
            W, H = im.size
            sx, sy = W / W0, H / H0
            draw = ImageDraw.Draw(im)
            for x1, y1, x2, y2 in ignore:
                draw.rectangle((x1 * sx, y1 * sy, x2 * sx, y2 * sy), fill=GREY)
                greyed_regions += 1
            lines = []
            for x1, y1, x2, y2 in persons:
                X1, Y1 = max(0.0, x1 * sx), max(0.0, y1 * sy)
                X2, Y2 = min(W, x2 * sx), min(H, y2 * sy)
                bw, bh = X2 - X1, Y2 - Y1
                if bw < a.grey_below or bh < a.grey_below:
                    draw.rectangle((X1, Y1, X2, Y2), fill=GREY)
                    greyed_small += 1
                    continue
                lines.append(f"0 {(X1 + X2) / 2 / W:.6f} {(Y1 + Y2) / 2 / H:.6f} {bw / W:.6f} {bh / H:.6f}")
                heights.append(bh)
            (out_lbl / f"{ann.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
            tmp = out_img / f".{ann.stem}.jpg.part"
            im.save(tmp, format="JPEG", quality=95)
            os.replace(tmp, out_img / f"{ann.stem}.jpg")  # image last: its presence marks the frame as done
        kept += 1
        people += len(lines)
    heights.sort()
    med = heights[len(heights) // 2] if heights else 0
    print(f"{a.split}: {kept} frames written ({empty_dropped} empty frames skipped), {people} people, "
          f"median height {med:.0f} px; greyed {greyed_small} tiny people and {greyed_regions} ignored regions -> {a.dst}")


if __name__ == "__main__":
    main()
