# Mentor steps 1-3 plots. Run from the repo root: python test_runs/mom/plots.py (reads test_runs/mom_stats.json).
import json, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
d = json.load(open("test_runs/mom_stats.json"))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK, "font.family": "DejaVu Sans"})

def q(v, p):
    v = sorted(v); return v[int(p * (len(v) - 1))]

# 1. person heights
fig, ax = plt.subplots(figsize=(8, 3.6), dpi=160)
order = ["VisDrone tiles", "HERIDAL tiles", "SARD", "test 30m90d", "test 30m45d", "test 15m90d", "test 15m45d"]
for i, k in enumerate(order):
    v = d["heights"][k]; c = ORANGE if k.startswith("test") else BLUE
    y = len(order) - 1 - i
    ax.plot([q(v, .1), q(v, .9)], [y, y], color=c, lw=2, solid_capstyle="round")
    ax.plot(q(v, .5), y, "o", color=c, ms=8, mec="white", mew=2)
    ax.text(q(v, .9) + 3, y, f"median {q(v, .5):.0f} px", va="center", fontsize=9, color=INK2)
ax.axvspan(30, 80, color="#257de0", alpha=0.06, lw=0)
ax.set_yticks(range(len(order))); ax.set_yticklabels(order[::-1])
ax.set_xlabel("Person box height (px), dot = median, line = 10th-90th percentile")
ax.set_xlim(0, 190); ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
for s in ["top", "right", "left"]: ax.spines[s].set_visible(False)
ax.set_title("Step 1: HERIDAL is close to test 30 m; SARD is larger, VisDrone smaller", loc="left", fontsize=12, color=INK, pad=12)
ax.text(0, -0.24, "Blue = training data, orange = UAV-SAR test groups. Shaded band = the 30-80 px target from the plan.",
        transform=ax.transAxes, fontsize=8.5, color=INK2)
fig.tight_layout(); fig.savefig("test_runs/mom/step1_person_sizes.png"); plt.close(fig)

# 2. splits and leaks
fig, ax = plt.subplots(figsize=(8, 2.6), dpi=160)
names = ["SARD", "HERIDAL"]
for y, n in enumerate(names):
    s = d["splits"][n]; leak = s["val sources with a near-copy in train"]; clean = s["val"] - leak
    ax.barh(y, leak, color=ORANGE, height=0.5, edgecolor="white", linewidth=2)
    ax.barh(y, clean, left=leak, color="#b5b5b5", height=0.5, edgecolor="white", linewidth=2)
    ax.text(s["val"] + 4, y, f"{leak} of {s['val']} val images leaked  ·  train {s['train']} source images", va="center", fontsize=9, color=INK)
ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
ax.set_xlim(0, 400); ax.set_xlabel("Validation source images", labelpad=4)
for s in ["top", "right", "left"]: ax.spines[s].set_visible(False)
ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
ax.set_title("Step 2: almost every validation image has a near-copy in training", loc="left", fontsize=12, color=INK, pad=12)
ax.text(0, -0.62, "Orange = leaked: a training image from the same burst or video within 2 frame numbers. Grey = clean.",
        transform=ax.transAxes, fontsize=8.5, color=INK2)
fig.tight_layout(); fig.subplots_adjust(bottom=0.36); fig.savefig("test_runs/mom/step2_split_leaks.png"); plt.close(fig)

# 3. heatmap
rows = ["COCO  SAHI", "s1 VisDrone  SAHI", "s2 +HERIDAL  SAHI", "s3 +SARD  SAHI",
        "COCO  plain 640", "s1 VisDrone  plain 640", "s2 +HERIDAL  plain 640", "s3 +SARD  plain 640"]
cols = ["15m45d", "15m90d", "30m45d", "30m90d"]
vals = [[.931, .693, .818, .201], [.988, .817, .986, .908], [.995, .957, .921, .936], [.969, .959, .892, .822],
        [.667, .226, .467, .087], [.991, .795, .786, .771], [.977, .960, .390, .411], [.849, .941, .207, .265]]
cmap = LinearSegmentedColormap.from_list("blues", ["#f2f7fd", "#a9cbf2", "#257de0", "#0b3d7a"])
fig, ax = plt.subplots(figsize=(8, 4.2), dpi=160)
ax.imshow(vals, cmap=cmap, vmin=0, vmax=1, aspect="auto")
for i, r in enumerate(vals):
    for j, v in enumerate(r):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=10, color="white" if v > 0.6 else INK)
ax.set_xticks(range(4)); ax.set_xticklabels(cols); ax.xaxis.tick_top()
ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows)
ax.set_xticks([x - .5 for x in range(1, 4)], minor=True); ax.set_yticks([y - .5 for y in range(1, 8)], minor=True)
ax.grid(which="minor", color="white", lw=2); ax.tick_params(which="both", length=0)
ax.axhline(3.5, color="white", lw=6)
for s in ax.spines.values(): s.set_visible(False)
fig.suptitle("Step 3: HERIDAL lifts nadir (90d) but lowers 30 m at 45 deg; SARD lowers most", x=0.02, ha="left", fontsize=12, color=INK)
ax.text(0, -0.08, "AP50 on UAV-SAR (results r1). The SAHI rows actually used NMS + IoU (SAHI's silent switch).",
        transform=ax.transAxes, fontsize=8.5, color=INK2)
fig.tight_layout(); fig.savefig("test_runs/mom/step3_heatmap.png"); plt.close(fig)
print("ok")
