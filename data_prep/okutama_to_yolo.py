"""Okutama-Action (http://okutama-action.org/) to a YOLO test set: frames at a fixed rate, one class (person).

Okutama label lines are space separated:
    track_id xmin ymin xmax ymax frame lost occluded generated "Person" action...
Boxes marked lost are skipped. A box that appears more than once in a frame (one line per action in the
single-action files) is kept once. The occluded flag is written to a side file, one 0/1 per label line, so
recall on partly hidden people can be reported separately.

Output (the layout testing/sahi_eval.py reads):
    <dst>/images/test/<video>_frame<k>.jpg      k = 1, 2, ... (one per sampled frame)
    <dst>/labels/test/<video>_frame<k>.txt      0 cx cy w h (normalised)
    <dst>/occluded/test/<video>_frame<k>.txt    one 0/1 per label line
The frame number k counts sampled frames, so with --fps 1, k is seconds into the video and
`sahi_eval.py --val-max-frame 12` uses the first 12 seconds of every video to choose the threshold.

Label coordinates are matched to the video size automatically: if the largest coordinate in a label file
fits 1280x720 (or 1920x1080), boxes are scaled up to the video's size.

Usage (4K test set: videos and labels unzipped somewhere under datasets/raw/okutama):
    python data_prep/okutama_to_yolo.py --videos datasets/raw/okutama --labels datasets/raw/okutama \
        --dst datasets/okutama_test --fps 1
    python data_prep/okutama_to_yolo.py ... --max-videos 1     # quick check on one video

Needs opencv-python (installed with ultralytics).
"""
import argparse
from collections import defaultdict
from pathlib import Path

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
# label folders in order of preference when several files share a video's name
LABEL_PREFERENCE = ("MultiActionLabels", "SingleActionTrackingLabels", "SingleActionLabels")


def find_label(video: Path, label_root: Path):
    cands = [p for p in label_root.rglob(f"{video.stem}.txt")]
    if not cands:
        return None
    for pref in LABEL_PREFERENCE:
        for p in cands:
            if pref.lower() in str(p).lower():
                return p
    return cands[0]


def read_labels(path: Path):
    """Returns {frame: [(xmin, ymin, xmax, ymax, occluded)]}, lost boxes skipped, duplicates removed."""
    boxes = defaultdict(dict)
    for line in path.read_text().splitlines():
        v = line.split()
        if len(v) < 9:
            continue
        tid, x1, y1, x2, y2, frame, lost, occ = (int(float(x)) for x in v[:8])
        if lost:
            continue
        prev = boxes[frame].get(tid)
        boxes[frame][tid] = (x1, y1, x2, y2, max(occ, prev[4]) if prev else occ)
    return {f: list(d.values()) for f, d in boxes.items()}


def label_scale(boxes, width, height):
    """Factor that maps label coordinates to the video's pixel size."""
    mx = max((b[2] for bs in boxes.values() for b in bs), default=0)
    my = max((b[3] for bs in boxes.values() for b in bs), default=0)
    for ref_w, ref_h in ((1280, 720), (1920, 1080), (3840, 2160)):
        if mx <= ref_w + 2 and my <= ref_h + 2:
            return width / ref_w if width >= ref_w else 1.0
    return 1.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", type=Path, required=True, help="folder with the test videos (searched recursively)")
    ap.add_argument("--labels", type=Path, required=True, help="folder with the label .txt files (searched recursively)")
    ap.add_argument("--dst", type=Path, default=Path("datasets/okutama_test"))
    ap.add_argument("--fps", type=float, default=1.0, help="frames kept per second of video")
    ap.add_argument("--min-px", type=float, default=4.0, help="drop boxes smaller than this (after scaling)")
    ap.add_argument("--max-videos", type=int, help="convert only the first N videos (a quick check)")
    a = ap.parse_args()

    import cv2

    videos = sorted(p for p in a.videos.rglob("*") if p.suffix.lower() in VIDEO_EXT)
    if a.max_videos:
        videos = videos[: a.max_videos]
    if not videos:
        raise SystemExit(f"no videos found under {a.videos}")
    dirs = {k: a.dst / k / "test" for k in ("images", "labels", "occluded")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    total_frames = total_boxes = total_occ = 0
    for video in videos:
        lbl = find_label(video, a.labels)
        if lbl is None:
            print(f"skip {video.name}: no label file named {video.stem}.txt")
            continue
        boxes = read_labels(lbl)
        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        scale = label_scale(boxes, width, height)
        step = max(1, round(fps / a.fps))
        n_frames = n_boxes = 0
        idx, k = 0, 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % step == 0:
                k += 1
                name = f"{video.stem}_frame{k}"
                cv2.imwrite(str(dirs["images"] / f"{name}.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                lines, occ = [], []
                for x1, y1, x2, y2, o in boxes.get(idx, []):
                    x1, y1, x2, y2 = (max(0.0, x1 * scale), max(0.0, y1 * scale),
                                      min(width, x2 * scale), min(height, y2 * scale))
                    if x2 - x1 < a.min_px or y2 - y1 < a.min_px:
                        continue
                    lines.append(f"0 {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
                                 f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}")
                    occ.append(str(o))
                (dirs["labels"] / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                (dirs["occluded"] / f"{name}.txt").write_text("\n".join(occ) + ("\n" if occ else ""))
                n_frames += 1
                n_boxes += len(lines)
                total_occ += sum(o == "1" for o in occ)
            idx += 1
        cap.release()
        print(f"{video.name}: {width}x{height} @ {fps:.0f} fps, labels x{scale:g}, "
              f"{n_frames} frames kept, {n_boxes} people")
        total_frames += n_frames
        total_boxes += n_boxes
    print(f"\n{total_frames} frames, {total_boxes} people ({total_occ} marked occluded) -> {a.dst}")


if __name__ == "__main__":
    main()
