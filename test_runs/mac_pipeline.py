#!/usr/bin/env python3
"""One script for Jaanya's Mac: check -> timing -> train -> eval -> pack.

Put it in test_runs/ of the repo and run it from the repo root:

    python test_runs/mac_pipeline.py check      # is everything in place? (2 minutes)
    python test_runs/mac_pipeline.py timing     # 1 short epoch, then an estimate of the full run
    python test_runs/mac_pipeline.py train      # the real training (resumes by itself if it was stopped)
    python test_runs/mac_pipeline.py eval       # score best.pt on UAV-SAR and Okutama
    python test_runs/mac_pipeline.py pack       # one zip with everything to send back
    python test_runs/mac_pipeline.py all        # check, timing, train, eval, pack in one go

Safe to stop and run again: a finished stage is skipped (use --force STAGE to redo it), and training continues
from the last saved epoch. The script keeps the Mac awake (caffeinate) while it runs. Keep it plugged in.
Everything it prints is also written to runs/mac_pipeline.log.
"""
import argparse
import csv
import datetime as dt
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # let unsupported Mac GPU ops fall back to the CPU

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
STATE_FILE = RUNS / "mac_pipeline_state.json"
LOG_FILE = RUNS / "mac_pipeline.log"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
STAGES = ["check", "timing", "train", "eval", "pack"]


# ---------------------------------------------------------------- helpers
def log(*parts):
    msg = " ".join(str(p) for p in parts)
    print(msg, flush=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    with open(LOG_FILE, "a") as f:
        f.write(f"{dt.datetime.now():%Y-%m-%d %H:%M:%S}  {msg}\n")


def load_state():
    try:
        return json.loads(STATE_FILE.read_text())
    except Exception:
        return {}


def save_state(state):
    RUNS.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2))


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def count_images(folder: Path) -> int:
    n = 0
    if not folder.exists():
        return 0
    stack = [folder]
    while stack:
        with os.scandir(stack.pop()) as it:
            for e in it:
                if e.is_dir(follow_symlinks=False):
                    stack.append(Path(e.path))
                elif Path(e.name).suffix.lower() in IMG_EXT:
                    n += 1
    return n


def hours(s):
    return f"{s / 3600:.1f} h" if s >= 3600 else f"{s / 60:.0f} min"


def read_yaml(path: Path) -> dict:
    import yaml
    return yaml.safe_load(path.read_text())


def split_size(data_yaml: Path, key: str):
    """Number of images in the 'train' or 'val' entry of a YOLO data.yaml. None if it cannot be worked out."""
    d = read_yaml(data_yaml)
    entries = d.get(key)
    if entries is None:
        return None
    entries = entries if isinstance(entries, list) else [entries]
    base = d.get("path")
    bases = [Path(base)] if base else []
    bases += [data_yaml.parent, ROOT]
    total = 0
    for e in entries:
        found = False
        for b in bases:
            p = (Path(e) if Path(e).is_absolute() else b / e)
            if p.exists():
                total += sum(1 for _ in open(p)) if p.suffix == ".txt" else count_images(p)
                found = True
                break
        if not found:
            return None
    return total


def best_pt(a) -> Path:
    return RUNS / "detect" / a.name / "weights" / "best.pt"


def epochs_done(a) -> int:
    f = RUNS / "detect" / a.name / "results.csv"
    if not f.exists():
        return 0
    with open(f) as fh:
        return max(0, sum(1 for _ in csv.reader(fh)) - 1)


# ---------------------------------------------------------------- stage: check
def stage_check(a):
    log("== CHECK ==")
    ok = True
    problems = []

    def line(name, value, status="ok"):
        mark = {"ok": "OK  ", "warn": "WARN", "fail": "FAIL"}[status]
        log(f"  [{mark}] {name}: {value}")
        if status == "fail":
            problems.append(name)

    chip = sh("sysctl -n machdep.cpu.brand_string") or platform.processor()
    mem = sh("sysctl -n hw.memsize")
    ram_gb = int(mem) / 2**30 if mem.isdigit() else 0
    line("machine", f"{platform.platform()} | {chip} | {ram_gb:.0f} GB RAM")
    free_gb = shutil.disk_usage(ROOT).free / 2**30
    line("free disk", f"{free_gb:.0f} GB", "ok" if free_gb > 30 else "warn")
    line("python", platform.python_version(), "ok" if sys.version_info >= (3, 9) else "fail")

    for mod in ("torch", "ultralytics", "sahi", "cv2", "PIL", "yaml"):
        try:
            m = __import__(mod)
            line(mod, getattr(m, "__version__", "installed"))
        except Exception as e:
            line(mod, f"not installed ({e.__class__.__name__}); pip install ultralytics sahi opencv-python pillow", "fail")

    try:
        import torch
        mps = torch.backends.mps.is_available()
        line("Mac GPU (mps)", "available" if mps else "NOT available (training would use the CPU and be very slow)",
             "ok" if mps else "fail")
    except Exception:
        pass

    data = ROOT / a.data
    if data.exists():
        try:
            nt, nv = split_size(data, "train"), split_size(data, "val")
            line("training data", f"{data.relative_to(ROOT)}: train {nt} images, val {nv} images",
                 "ok" if nt and nv else "fail")
        except Exception as e:
            line("training data", f"cannot read {a.data}: {e}", "fail")
    else:
        line("training data", f"{a.data} not found (unzip the mix into datasets/mix_v1)", "fail")

    for label, p in (("UAV-SAR test set", a.uavsar), ("Okutama test set", a.okutama)):
        n = count_images(ROOT / p / "images")
        line(label, f"{p}: {n} images" if n else f"{p}: no images found", "ok" if n else "warn")

    for need in ("testing/sahi_eval.py", "test_runs/day1_ablations.py"):
        line(need, "found" if (ROOT / need).exists() else "missing (git pull origin main)",
             "ok" if (ROOT / need).exists() else "fail")

    if problems:
        log(f"\nCHECK FAILED: {', '.join(problems)}. Fix these and run `check` again.")
        return False
    log("\nCHECK PASSED (warnings are not blockers, but read them).")
    return True


# ---------------------------------------------------------------- stage: timing
def pick_device(a):
    if a.device:
        return a.device
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def stage_timing(a):
    log("== TIMING (1 epoch on a small share of the training data) ==")
    from ultralytics import YOLO
    data = ROOT / a.data
    n_train, n_val = split_size(data, "train"), split_size(data, "val")
    n_used = max(1, int(n_train * a.fraction))
    device = pick_device(a)
    t = {}
    m = YOLO(a.model)
    m.add_callback("on_train_epoch_start", lambda tr: t.__setitem__("ts", time.time()))
    m.add_callback("on_train_epoch_end", lambda tr: t.__setitem__("train", time.time() - t["ts"]))
    m.add_callback("on_val_start", lambda v: t.__setitem__("vs", time.time()))
    m.add_callback("on_val_end", lambda v: t.__setitem__("val", time.time() - t["vs"]))
    log(f"  training on about {n_used} of {n_train} tiles for 1 epoch, device={device}, batch={a.batch}")
    m.train(data=str(data), epochs=1, fraction=a.fraction, imgsz=a.imgsz, batch=a.batch, workers=a.workers,
            cache=a.cache, device=device, project=str(RUNS / "timing"), name="t", exist_ok=True,
            plots=False, seed=a.seed)
    if "train" not in t:
        log("  could not measure the training time")
        return False
    per_img = t["train"] / n_used
    val_s = t.get("val")
    if val_s is None:
        val_s = per_img * n_val / 3
        log("  (validation time could not be measured; using a rough guess)")
    epoch_s = per_img * n_train + val_s
    state = load_state()
    state["timing"] = dict(per_image_s=per_img, epoch_s=epoch_s, val_s=val_s, n_train=n_train, n_val=n_val,
                           device=device, batch=a.batch, measured=dt.datetime.now().isoformat(timespec="seconds"))
    save_state(state)
    log(f"\n  training speed: {1 / per_img:.1f} tiles/second")
    log(f"  one full epoch: about {hours(epoch_s)}  (training {hours(per_img * n_train)} + validation {hours(val_s)})")
    for ep in sorted({30, 60, 100, a.epochs}):
        log(f"  {ep:>3} epochs: about {hours(epoch_s * ep)}")
    est = epoch_s * a.epochs / 3600
    log(f"\n  planned run: {a.epochs} epochs = about {est:.0f} hours")
    if est > a.max_hours:
        log(f"  That is longer than --max-hours {a.max_hours}. Send this output to Shreyans before starting: "
            f"we can use fewer epochs, a smaller mix, or a cloud GPU. Add --yes to go ahead anyway.")
        state["timing"]["too_long"] = True
        save_state(state)
        return a.yes
    return True


# ---------------------------------------------------------------- stage: train
def stage_train(a):
    log("== TRAIN ==")
    from ultralytics import YOLO
    done = epochs_done(a)
    if done >= a.epochs:
        log(f"  already finished ({done} epochs in runs/detect/{a.name}/results.csv). Use --force train to redo it.")
        return True
    data = ROOT / a.data
    device = pick_device(a)
    last = RUNS / "detect" / a.name / "weights" / "last.pt"
    if last.exists() and done > 0:
        log(f"  resuming from epoch {done} of {a.epochs}")
        YOLO(str(last)).train(resume=True)
    else:
        log(f"  starting: {a.model}, {a.epochs} epochs, batch {a.batch}, cache={a.cache}, device={device}")
        YOLO(a.model).train(data=str(data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, workers=a.workers,
                            cache=a.cache, device=device, save_period=1, seed=a.seed,
                            project=str(RUNS / "detect"), name=a.name, exist_ok=True)
    done = epochs_done(a)
    log(f"  epochs finished: {done} of {a.epochs}")
    return best_pt(a).exists()


# ---------------------------------------------------------------- stage: eval
def run_cmd(cmd):
    log("  $", " ".join(str(c) for c in cmd))
    env = dict(os.environ, PYTORCH_ENABLE_MPS_FALLBACK="1")
    return subprocess.run([str(c) for c in cmd], cwd=ROOT, env=env).returncode == 0


def stage_eval(a):
    log("== EVAL (UAV-SAR and Okutama) ==")
    w = best_pt(a)
    if not w.exists():
        log(f"  {w} not found: train first")
        return False
    device = pick_device(a)
    script = ROOT / "test_runs" / "day1_ablations.py"
    help_text = sh([sys.executable, str(script), "--help"])
    has_band = "--size-band" in help_text
    # day1_ablations.py only knows the model keys listed in its MODELS dict; "mix" has to be added there.
    key = "mix" if ",mix" in help_text.replace(" ", "") else "s1"
    if key == "s1":
        log("  NOTE: day1_ablations.py has no 'mix' model key yet, so the new model is scored under the label 's1'. "
            "Ask Shreyans to add 'mix' to MODELS in test_runs/day1_ablations.py.")
    ok = True
    # Okutama is 4K (people 80-200 px): it is only meaningful after shrinking, so it runs the --width settings.
    # Headline = person-size band 40-60 px (the size the model was trained on and our drone should see);
    # 30-80 px is run next to it as a robustness check. Both write into the SAME folder, so the second run
    # re-uses the saved detections and only re-scores (the band picks frames from labels, never from detections).
    oku_base = ["--settings", "plain1920", "res2560", "res1920", "res1280", "--val-max-frame", "12"]
    # Headline = valid videos only; the all-videos run next to it re-uses the same saved detections.
    valid = ["--exclude-file", "data_prep/okutama_invalid_videos.txt"]
    out_uav = f"test_runs/mac_{a.name}_uavsar"
    out_oku = f"test_runs/mac_{a.name}_okutama"
    jobs = [("uavsar", a.uavsar, [], out_uav)]
    if has_band:
        jobs += [("okutama band 40-60, valid videos (headline)", a.okutama,
                  oku_base + ["--size-band", "40", "60"] + valid, out_oku),
                 ("okutama band 40-60, all videos", a.okutama, oku_base + ["--size-band", "40", "60"], out_oku),
                 ("okutama band 30-80, valid videos (robustness)", a.okutama,
                  oku_base + ["--size-band", "30", "80"] + valid, out_oku),
                 ("okutama band 30-80, all videos", a.okutama, oku_base + ["--size-band", "30", "80"], out_oku)]
    else:
        jobs += [("okutama (no size band yet)", a.okutama, oku_base, out_oku)]
    for tag, folder, extra, out in jobs:
        if count_images(ROOT / folder / "images") == 0:
            log(f"  skipping {tag}: no images in {folder}/images")
            continue
        log(f"  -- {tag}")
        cmd = [sys.executable, "test_runs/day1_ablations.py", "--models", key, "--weights", f"{key}={w}",
               "--device", device, "--crops", "30", "--data-dir", folder, "--out", out] + extra
        ok &= run_cmd(cmd)
    if not has_band:
        log("  (this version of day1_ablations.py has no --size-band yet, so Okutama is scored on all frames)")
    return ok


# ---------------------------------------------------------------- stage: pack
def stage_pack(a):
    log("== PACK ==")
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M")
    out_dir = ROOT / "mac_results"
    out_dir.mkdir(exist_ok=True)
    zpath = out_dir / f"mac_results_{a.name}_{stamp}.zip"
    run_dir = RUNS / "detect" / a.name
    files = [run_dir / "weights" / "best.pt", run_dir / "results.csv", run_dir / "args.yaml", run_dir / "results.png",
             run_dir / "confusion_matrix.png", run_dir / "PR_curve.png", STATE_FILE, LOG_FILE]
    for tag in ("uavsar", "okutama"):
        d = ROOT / f"test_runs/mac_{a.name}_{tag}"
        # with --size-band the summary files carry a suffix (summary_size40-60.md), so match by pattern
        files += sorted(d.glob("summary*.md")) + sorted(d.glob("summary*.json"))
    env = {"machine": platform.platform(), "chip": sh("sysctl -n machdep.cpu.brand_string"),
           "python": platform.python_version(), "epochs_done": epochs_done(a)}
    for mod in ("torch", "ultralytics", "sahi"):
        try:
            env[mod] = __import__(mod).__version__
        except Exception:
            pass
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            if f.exists():
                z.write(f, f.relative_to(ROOT) if f.is_relative_to(ROOT) else f.name)
            else:
                log(f"  (missing, skipped: {f.relative_to(ROOT)})")
        z.writestr("environment.json", json.dumps(env, indent=2))
    log(f"  wrote {zpath.relative_to(ROOT)} ({zpath.stat().st_size / 2**20:.0f} MB). Send this file to Shreyans.")
    return True


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=STAGES + ["all"])
    ap.add_argument("--data", default="datasets/mix_v1/data.yaml", help="training data.yaml (relative to the repo)")
    ap.add_argument("--uavsar", default="datasets/uavsar_test")
    ap.add_argument("--okutama", default="datasets/okutama_test")
    ap.add_argument("--model", default="yolo11s.pt", help="starting weights (COCO-pretrained, downloads itself)")
    ap.add_argument("--name", default="mix_v1", help="run name")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache", default="ram", help="ram, disk or False")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--fraction", type=float, default=0.07, help="share of training data for the timing test")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", help="default: mps if available, else cpu")
    ap.add_argument("--max-hours", type=float, default=72, help="timing gate: stop if the planned run is longer")
    ap.add_argument("--yes", action="store_true", help="go ahead even if the timing gate says the run is too long")
    ap.add_argument("--force", nargs="*", default=[], choices=STAGES, help="run these stages again even if done")
    ap.add_argument("--no-caffeinate", action="store_true")
    a = ap.parse_args()
    if a.cache in ("False", "false", "0", "none"):
        a.cache = False

    if sys.platform == "darwin" and not a.no_caffeinate and not os.environ.get("MAC_PIPELINE_CAFFEINATED") \
            and shutil.which("caffeinate"):
        os.environ["MAC_PIPELINE_CAFFEINATED"] = "1"
        os.execvp("caffeinate", ["caffeinate", "-i", sys.executable] + sys.argv)  # keep the Mac awake

    fns = {"check": stage_check, "timing": stage_timing, "train": stage_train, "eval": stage_eval, "pack": stage_pack}
    todo = STAGES if a.stage == "all" else [a.stage]
    state = load_state()
    log(f"mac_pipeline: stages {todo}, run name {a.name}, repo {ROOT}")
    for s in todo:
        if a.stage == "all" and s in state.get("done", []) and s not in a.force and s != "check":
            log(f"== {s.upper()} == already done, skipping (use --force {s} to redo)")
            continue
        t0 = time.time()
        try:
            ok = fns[s](a)
        except KeyboardInterrupt:
            log(f"stopped by you during {s}. Run the same command again to continue.")
            sys.exit(130)
        except Exception as e:
            log(f"{s} crashed: {e.__class__.__name__}: {e}")
            log("Send runs/mac_pipeline.log to Shreyans. Run the same command again to retry.")
            sys.exit(1)
        log(f"-- {s}: {'done' if ok else 'STOPPED'} in {hours(time.time() - t0)}\n")
        if not ok:
            sys.exit(2)
        state = load_state()
        if s != "check":
            state.setdefault("done", [])
            if s not in state["done"]:
                state["done"].append(s)
            save_state(state)
    log("finished.")


if __name__ == "__main__":
    main()
