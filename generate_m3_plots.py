import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from synthdata.inputs import source_photo

plt.style.use(
    "seaborn-v0_8-whitegrid"
    if "seaborn-v0_8-whitegrid" in plt.style.available
    else "default"
)
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "figure.titlesize": 14,
        "figure.dpi": 300,
    }
)

EVIDENCE_DIR = Path("evidence")
EVIDENCE_DIR.mkdir(exist_ok=True)


def load_run(name: str, split: str = "val") -> dict:
    filename = "results.json" if split == "val" else "test-results.json"
    return json.loads(Path(f"runs/{name}/{filename}").read_text())


def metric_stats(run_data: dict, key: str, scale: float = 100.0):
    vals = [s[key] * scale for s in run_data["seeds"]]
    return float(np.mean(vals)), float(np.std(vals, ddof=1)), vals


# ---------------------------------------------------------------------------
# 1. Both Sweeps vs Baselines & Meeting 2 (Validation)
# ---------------------------------------------------------------------------
m1_aug_mau, _, _ = metric_stats(load_run("m1-augment", "val"), "egyptian_mau_recall")
m1_over_mau, _, _ = metric_stats(
    load_run("m1-oversample", "val"), "egyptian_mau_recall"
)
m2_mau, _, _ = metric_stats(load_run("m2-scheduler-ddim", "val"), "egyptian_mau_recall")
m2_f1, _, _ = metric_stats(load_run("m2-scheduler-ddim", "val"), "macro_f1")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), sharey=True)

# Panel A: img2img strength sweep
img_runs = [
    ("m3-strength-0.3", 0.3),
    ("m3-strength-0.5", 0.5),
    ("m3-strength-0.7", 0.7),
    ("m3-strength-0.9", 0.9),
]
sx = [val for _, val in img_runs]
s_mau_m, s_mau_s, s_f1_m, s_f1_s = [], [], [], []
for r_name, _ in img_runs:
    d = load_run(r_name, "val")
    mm, ms, _ = metric_stats(d, "egyptian_mau_recall")
    fm, fs, _ = metric_stats(d, "macro_f1")
    s_mau_m.append(mm)
    s_mau_s.append(ms)
    s_f1_m.append(fm)
    s_f1_s.append(fs)

ax1.errorbar(
    sx,
    s_mau_m,
    yerr=s_mau_s,
    marker="o",
    linewidth=2.3,
    capsize=5,
    color="#2980B9",
    label="img2img Mau Recall",
)
ax1.errorbar(
    sx,
    s_f1_m,
    yerr=s_f1_s,
    marker="^",
    linewidth=2.1,
    capsize=5,
    color="#2ECC71",
    label="img2img Macro-F1",
)
ax1.axhline(
    m2_mau,
    color="#8E44AD",
    linestyle="--",
    linewidth=1.3,
    label=f"M2 T2I Mau Recall ({m2_mau:.1f}%)",
)
ax1.axhline(
    m1_aug_mau,
    color="#5D6D7E",
    linestyle=":",
    linewidth=1.3,
    label=f"M1 Augment Mau Recall ({m1_aug_mau:.1f}%)",
)
for xv, ym, yf in zip(sx, s_mau_m, s_f1_m, strict=True):
    ax1.annotate(
        f"{ym:.1f}%",
        (xv, ym),
        textcoords="offset points",
        xytext=(0, 8),
        ha="center",
        fontsize=8.8,
        fontweight="bold",
        color="#1B4F72",
    )
    ax1.annotate(
        f"{yf:.1f}%",
        (xv, yf),
        textcoords="offset points",
        xytext=(0, 7),
        ha="center",
        fontsize=8.5,
        fontweight="bold",
        color="#1E8449",
    )

ax1.set_xticks(sx)
ax1.set_xlabel("img2img Denoising Strength (--strength)", fontweight="bold")
ax1.set_ylabel("Validation Score (%)", fontweight="bold")
ax1.set_title("(A) img2img Strength Sweep (0.3 to 0.9)", fontweight="bold")
ax1.set_xlim(0.22, 0.98)
ax1.set_ylim(60, 96)
ax1.legend(loc="lower right", frameon=True)
ax1.grid(True, linestyle="--", alpha=0.55)

# Panel B: IP-Adapter scale sweep
ip_runs = [
    ("m3-ip-0.3", 0.3),
    ("m3-ip-0.5", 0.5),
    ("m3-ip-0.7", 0.7),
    ("m3-ip-1.0", 1.0),
]
ix = [val for _, val in ip_runs]
i_mau_m, i_mau_s, i_f1_m, i_f1_s = [], [], [], []
for r_name, _ in ip_runs:
    d = load_run(r_name, "val")
    mm, ms, _ = metric_stats(d, "egyptian_mau_recall")
    fm, fs, _ = metric_stats(d, "macro_f1")
    i_mau_m.append(mm)
    i_mau_s.append(ms)
    i_f1_m.append(fm)
    i_f1_s.append(fs)

ax2.errorbar(
    ix,
    i_mau_m,
    yerr=i_mau_s,
    marker="o",
    linewidth=2.3,
    capsize=5,
    color="#D35400",
    label="IP-Adapter Mau Recall",
)
ax2.errorbar(
    ix,
    i_f1_m,
    yerr=i_f1_s,
    marker="^",
    linewidth=2.1,
    capsize=5,
    color="#2ECC71",
    label="IP-Adapter Macro-F1",
)
ax2.axhline(
    m2_mau,
    color="#8E44AD",
    linestyle="--",
    linewidth=1.3,
    label=f"M2 T2I Mau Recall ({m2_mau:.1f}%)",
)
ax2.axhline(
    m1_aug_mau,
    color="#5D6D7E",
    linestyle=":",
    linewidth=1.3,
    label=f"M1 Augment Mau Recall ({m1_aug_mau:.1f}%)",
)
for xv, ym, yf in zip(ix, i_mau_m, i_f1_m, strict=True):
    ax2.annotate(
        f"{ym:.1f}%",
        (xv, ym),
        textcoords="offset points",
        xytext=(0, 8),
        ha="center",
        fontsize=8.8,
        fontweight="bold",
        color="#873600",
    )
    ax2.annotate(
        f"{yf:.1f}%",
        (xv, yf),
        textcoords="offset points",
        xytext=(0, 7),
        ha="center",
        fontsize=8.5,
        fontweight="bold",
        color="#1E8449",
    )

ax2.set_xticks(ix)
ax2.set_xlabel("IP-Adapter Scale (--ip-adapter-scale)", fontweight="bold")
ax2.set_title("(B) IP-Adapter Scale Sweep (0.3 to 1.0)", fontweight="bold")
ax2.set_xlim(0.20, 1.10)
ax2.legend(loc="lower right", frameon=True)
ax2.grid(True, linestyle="--", alpha=0.55)

fig.suptitle(
    "Meeting 3: Photo-Conditioned Generation Sweeps vs M1 & M2 (Validation, 5 Seeds)",
    fontweight="bold",
    y=0.98,
)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(EVIDENCE_DIR / "m3_sweeps.png")
plt.close()


# ---------------------------------------------------------------------------
# 2. Proximity Comparison Grid (Source vs img2img vs IP-Adapter)
# ---------------------------------------------------------------------------
indices = [5, 7, 16, 19]  # seeds 1005, 1007, 1016, 1019
cols = [
    ("source", "Training Source"),
    ("m3-strength-0.3", "img2img\nstrength=0.3"),
    ("m3-strength-0.7", "img2img\nstrength=0.7"),
    ("m3-strength-0.9", "img2img\nstrength=0.9"),
    ("m3-ip-0.3", "IP-Adapter\nscale=0.3"),
    ("m3-ip-1.0", "IP-Adapter\nscale=1.0"),
]

# Read source mapping from m3-strength-0.5 manifest
manifest_map = {}
for line in Path("pools/m3-strength-0.5/manifest.jsonl").read_text().splitlines():
    if line:
        rec = json.loads(line)
        manifest_map[rec["sample_id"].rsplit("-", 1)[-1]] = rec["source"]

fig, axes = plt.subplots(len(indices), len(cols), figsize=(13.0, 9.2))
for r_i, idx in enumerate(indices):
    src_name = manifest_map[f"{idx:04d}"]
    for c_i, (pool_name, col_lbl) in enumerate(cols):
        ax = axes[r_i, c_i]
        if pool_name == "source":
            img = source_photo(src_name)
        else:
            img = Image.open(f"pools/{pool_name}/images/{pool_name}-{idx:04d}.png")
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        if r_i == 0:
            ax.set_title(col_lbl, fontsize=9.8, fontweight="bold", pad=6)
        if c_i == 0:
            ax.set_ylabel(
                f"#{idx} (seed {1000 + idx})\n{src_name}",
                fontsize=8.8,
                fontweight="bold",
                labelpad=6,
            )

fig.suptitle(
    "Closeness to Training Photos: Source vs img2img vs IP-Adapter",
    fontweight="bold",
    y=0.985,
)
plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig(EVIDENCE_DIR / "m3_proximity_grid.png", dpi=220)
plt.close()


# ---------------------------------------------------------------------------
# 3. Test Results: Best img2img & Best IP-Adapter vs Meetings 1 & 2
# ---------------------------------------------------------------------------
test_runs = [
    ("m1-real", "m1-real", "#7F8C8D"),
    ("m1-oversample", "m1-oversample", "#95A5A6"),
    ("m1-augment", "m1-augment", "#5D6D7E"),
    ("m2-scheduler-ddim", "M2: T2I\n(ddim)", "#8E44AD"),
    ("m3-strength-0.9", "M3: img2img\n(strength=0.9)", "#2980B9"),
    ("m3-ip-0.3", "M3: IP-Adapter\n(scale=0.3)", "#D35400"),
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.6))

x = np.arange(len(test_runs))
w = 0.35
for i, (r_name, _lbl, color) in enumerate(test_runs):
    d = load_run(r_name, "test")
    rm, rs, r_pts = metric_stats(d, "egyptian_mau_recall", 100.0)
    fm, fs, f_pts = metric_stats(d, "macro_f1", 100.0)

    ax1.bar(
        i - w / 2,
        rm,
        w,
        yerr=rs,
        capsize=3.5,
        color=color,
        alpha=0.90,
        edgecolor="black",
        label="Test Mau Recall" if i == 0 else "",
    )
    ax1.bar(
        i + w / 2,
        fm,
        w,
        yerr=fs,
        capsize=3.5,
        color=color,
        alpha=0.45,
        hatch="//",
        edgecolor="black",
        label="Test Macro-F1" if i == 0 else "",
    )
    jit = np.linspace(-0.05, 0.05, len(r_pts))
    ax1.scatter(i - w / 2 + jit, r_pts, color="black", s=16, zorder=5)
    ax1.scatter(i + w / 2 + jit, f_pts, color="black", s=16, zorder=5)
    ax1.text(
        i - w / 2,
        max(rm + rs, max(r_pts)) + 1.4,
        f"{rm:.1f}%\n(±{rs:.1f})",
        ha="center",
        va="bottom",
        fontsize=7.8,
        fontweight="bold",
    )
    ax1.text(
        i + w / 2,
        max(fm + fs, max(f_pts)) + 1.4,
        f"{fm:.2f}%\n(±{fs:.2f})",
        ha="center",
        va="bottom",
        fontsize=7.8,
        fontweight="bold",
    )

ax1.set_xticks(x)
ax1.set_xticklabels([lbl for _, lbl, _ in test_runs], fontsize=8.8, fontweight="bold")
ax1.set_ylim(35, 105)
ax1.set_ylabel("Test Score (%)", fontweight="bold")
ax1.set_title("(A) Test Egyptian Mau Recall & Macro-F1 (5 Seeds)", fontweight="bold")
ax1.legend(loc="upper left", frameon=True)
ax1.grid(axis="y", linestyle="--", alpha=0.55)

err_breeds = ["Bengal", "Russian Blue", "Abyssinian", "Siamese"]
err_counts = {}
for r_name, _, _ in test_runs:
    c = Counter()
    for s in range(5):
        with open(f"runs/{r_name}/seed-{s}/test-predictions.csv") as stream:
            for row in csv.DictReader(stream):
                if (
                    row["breed"] == "Egyptian Mau"
                    and row["predicted"] != "Egyptian Mau"
                ):
                    c[row["predicted"]] += 1
    err_counts[r_name] = c

ex = np.arange(len(err_breeds))
bw = 0.13
for i, (r_name, lbl, color) in enumerate(test_runs):
    vals = [err_counts[r_name][b] for b in err_breeds]
    pos = ex + (i - 2.5) * bw
    bars = ax2.bar(
        pos, vals, bw, color=color, edgecolor="black", label=lbl.replace("\n", " ")
    )
    for bar in bars:
        h = bar.get_height()
        if h > 0:
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.6,
                f"{int(h)}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                fontweight="bold",
            )

ax2.set_xticks(ex)
ax2.set_xticklabels(
    [f"Predicted as\n{b}" for b in err_breeds], fontweight="bold"
)
ax2.set_ylim(0, 52)
ax2.set_ylabel("Errors across 5 Seeds (150 Test Mau Evals)", fontweight="bold")
ax2.set_title("(B) Egyptian Mau Test Errors by Predicted Breed", fontweight="bold")
ax2.legend(loc="upper right", frameon=True, fontsize=8.2)
ax2.grid(axis="y", linestyle="--", alpha=0.55)

fig.suptitle(
    "Meeting 3 Test Evaluation: Best img2img & IP-Adapter vs Meetings 1 & 2",
    fontweight="bold",
    y=0.98,
)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(EVIDENCE_DIR / "m3_test_vs_m1_m2.png")
plt.close()

print("Generated all 3 Meeting 3 evidence plots.")
