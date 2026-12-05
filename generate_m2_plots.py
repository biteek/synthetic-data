import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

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
        "legend.fontsize": 9.5,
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


def breed_stats(run_data: dict, breed: str, scale: float = 100.0):
    vals = [s["recall"][breed] * scale for s in run_data["seeds"]]
    return float(np.mean(vals)), float(np.std(vals, ddof=1)), vals


# ---------------------------------------------------------------------------
# 1. All Meeting 1 + Meeting 2 Validation Comparison
# ---------------------------------------------------------------------------
all_runs = [
    ("m1-real", "m1-real (Imbalanced)", "#7F8C8D"),
    ("m1-oversample", "m1-oversample", "#95A5A6"),
    ("m1-augment", "m1-augment", "#5D6D7E"),
    ("exp-synthetic-basic", "pool-mau-basic (simple prompt)", "#3498DB"),
    ("m2-base", "m2-base (4 prompts, CFG 7.5, 30s, dpm)", "#2980B9"),
    ("m2-steps-5", "m2-steps-5 (steps=5)", "#E67E22"),
    ("m2-steps-10", "m2-steps-10 (steps=10)", "#F39C12"),
    ("m2-guidance-2", "m2-guidance-2 (guidance=2)", "#9B59B6"),
    ("m2-guidance-15", "m2-guidance-15 (guidance=15)", "#8E44AD"),
    ("m2-scheduler-euler", "m2-scheduler-euler (euler)", "#16A085"),
    ("m2-scheduler-ddim", "m2-scheduler-ddim (ddim) [CHOSEN]", "#27AE60"),
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
y = np.arange(len(all_runs))

for idx, (r_name, _label, color) in enumerate(all_runs):
    data = load_run(r_name, "val")
    m_rec, s_rec, pts_rec = metric_stats(data, "egyptian_mau_recall", 100.0)
    m_f1, s_f1, pts_f1 = metric_stats(data, "macro_f1", 100.0)

    edge_lw = 1.8 if r_name == "m2-scheduler-ddim" else 0.9
    ax1.barh(
        idx,
        m_rec,
        xerr=s_rec,
        height=0.68,
        color=color,
        alpha=0.88,
        edgecolor="black",
        linewidth=edge_lw,
        capsize=3.5,
    )
    jitter = np.linspace(-0.14, 0.14, len(pts_rec))
    ax1.scatter(pts_rec, idx + jitter, color="black", s=16, zorder=5, alpha=0.75)
    ax1.text(
        max(m_rec + s_rec, max(pts_rec)) + 1.2,
        idx,
        f"{m_rec:.1f}% ± {s_rec:.1f}%",
        va="center",
        fontsize=8.8,
        fontweight="bold" if r_name == "m2-scheduler-ddim" else "normal",
    )

    ax2.barh(
        idx,
        m_f1,
        xerr=s_f1,
        height=0.68,
        color=color,
        alpha=0.88,
        edgecolor="black",
        linewidth=edge_lw,
        capsize=3.5,
    )
    ax2.scatter(pts_f1, idx + jitter, color="black", s=16, zorder=5, alpha=0.75)
    ax2.text(
        max(m_f1 + s_f1, max(pts_f1)) + 0.35,
        idx,
        f"{m_f1:.2f}% ± {s_f1:.2f}%",
        va="center",
        fontsize=8.8,
        fontweight="bold" if r_name == "m2-scheduler-ddim" else "normal",
    )

ax1.set_yticks(y)
ax1.set_yticklabels([label for _, label, _ in all_runs], fontsize=9.5)
ax1.invert_yaxis()
ax1.set_xlim(30, 106)
ax1.set_xlabel("Validation Egyptian Mau Recall (%)", fontweight="bold")
ax1.set_title("Egyptian Mau Validation Recall (5 Seeds)", fontweight="bold")
ax1.axvline(
    69.0, color="#5D6D7E", linestyle="--", linewidth=1.1, label="m1-augment (69.0%)"
)
ax1.legend(loc="upper right", frameon=True)
ax1.grid(axis="x", linestyle="--", alpha=0.55)

ax2.set_xlim(82, 97)
ax2.set_xlabel("Validation Macro-F1 across 8 Breeds (%)", fontweight="bold")
ax2.set_title("Overall 8-Breed Macro-F1 (5 Seeds)", fontweight="bold")
ax2.axvline(
    89.19, color="#5D6D7E", linestyle="--", linewidth=1.1, label="m1-augment (89.19%)"
)
ax2.legend(loc="upper right", frameon=True)
ax2.grid(axis="x", linestyle="--", alpha=0.55)

fig.suptitle(
    "Meeting 2: Validation Performance Across Real Baselines and Text-to-Image Pools",
    fontweight="bold",
    y=0.98,
)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(EVIDENCE_DIR / "m2_all_pools_val.png")
plt.close()


# ---------------------------------------------------------------------------
# 2. Four Single-Setting Sweep Plots (from results.json)
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(13, 9.2))

# Panel A: Prompt Comparison
ax = axes[0, 0]
prompt_runs = [
    ("exp-synthetic-basic", "Simple prompt\n(pool-mau-basic)"),
    ("m2-base", "4 varied prompts\n(m2-base)"),
]
x = np.arange(len(prompt_runs))
w = 0.28
mau_m, mau_s, f1_m, f1_s = [], [], [], []
for r, _ in prompt_runs:
    d = load_run(r, "val")
    m1, s1, _ = metric_stats(d, "egyptian_mau_recall")
    m2, s2, _ = metric_stats(d, "macro_f1")
    mau_m.append(m1)
    mau_s.append(s1)
    f1_m.append(m2)
    f1_s.append(s2)
b1 = ax.bar(
    x - w / 2,
    mau_m,
    w,
    yerr=mau_s,
    capsize=4,
    label="Egyptian Mau Recall",
    color="#2980B9",
    edgecolor="black",
)
b2 = ax.bar(
    x + w / 2,
    f1_m,
    w,
    yerr=f1_s,
    capsize=4,
    label="Macro-F1 (8 breeds)",
    color="#2ECC71",
    edgecolor="black",
)
for rect, m, s in zip(list(b1) + list(b2), mau_m + f1_m, mau_s + f1_s, strict=False):
    ax.text(
        rect.get_x() + rect.get_width() / 2,
        m + s + 1.1,
        f"{m:.1f}%",
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold",
    )
ax.set_xticks(x)
ax.set_xticklabels([lbl for _, lbl in prompt_runs], fontweight="bold")
ax.set_ylim(60, 102)
ax.set_ylabel("Validation Score (%)", fontweight="bold")
ax.set_title("(A) Prompt Complexity (1 Simple vs 4 Varied)", fontweight="bold")
ax.legend(loc="lower right", frameon=True)
ax.grid(axis="y", linestyle="--", alpha=0.55)

# Panel B: Guidance Sweep (showing Bengal trade-off!)
ax = axes[0, 1]
guid_runs = [("m2-guidance-2", 2.0), ("m2-base", 7.5), ("m2-guidance-15", 15.0)]
gx = np.arange(len(guid_runs))
g_labels = [f"CFG {g:g}" for _, g in guid_runs]
g_mau_m, g_mau_s, g_ben_m, g_ben_s, g_f1_m, g_f1_s = [], [], [], [], [], []
for r, _ in guid_runs:
    d = load_run(r, "val")
    mm, ms, _ = metric_stats(d, "egyptian_mau_recall")
    bm, bs, _ = breed_stats(d, "Bengal")
    fm, fs, _ = metric_stats(d, "macro_f1")
    g_mau_m.append(mm)
    g_mau_s.append(ms)
    g_ben_m.append(bm)
    g_ben_s.append(bs)
    g_f1_m.append(fm)
    g_f1_s.append(fs)
ax.errorbar(
    gx,
    g_mau_m,
    yerr=g_mau_s,
    marker="o",
    linewidth=2.2,
    capsize=5,
    label="Egyptian Mau Recall",
    color="#2980B9",
)
ax.errorbar(
    gx,
    g_ben_m,
    yerr=g_ben_s,
    marker="s",
    linewidth=2.2,
    capsize=5,
    linestyle="--",
    label="Bengal Recall (confuser)",
    color="#E74C3C",
)
ax.errorbar(
    gx,
    g_f1_m,
    yerr=g_f1_s,
    marker="^",
    linewidth=2.2,
    capsize=5,
    label="Macro-F1 (8 breeds)",
    color="#2ECC71",
)
for i in range(len(gx)):
    ax.annotate(
        f"{g_mau_m[i]:.1f}%",
        (gx[i], g_mau_m[i]),
        textcoords="offset points",
        xytext=(10, 5),
        ha="left",
        fontsize=8.8,
        fontweight="bold",
        color="#1B4F72",
    )
    ax.annotate(
        f"{g_ben_m[i]:.1f}%",
        (gx[i], g_ben_m[i]),
        textcoords="offset points",
        xytext=(-10, -14),
        ha="right" if i > 0 else "center",
        fontsize=8.8,
        fontweight="bold",
        color="#922B21",
    )
    ax.annotate(
        f"{g_f1_m[i]:.1f}%",
        (gx[i], g_f1_m[i]),
        textcoords="offset points",
        xytext=(0, 9),
        ha="center",
        fontsize=8.5,
        fontweight="bold",
        color="#1E8449",
    )
ax.set_xticks(gx)
ax.set_xticklabels(g_labels, fontweight="bold")
ax.set_ylim(68, 98)
ax.set_ylabel("Validation Score (%)", fontweight="bold")
ax.set_title("(B) Guidance Scale Sweep (2 vs 7.5 vs 15)", fontweight="bold")
ax.legend(loc="lower left", frameon=True)
ax.grid(True, linestyle="--", alpha=0.55)

# Panel C: Steps Sweep
ax = axes[1, 0]
step_runs = [("m2-steps-5", 5), ("m2-steps-10", 10), ("m2-base", 30)]
sx = np.arange(len(step_runs))
s_mau_m, s_mau_s, s_f1_m, s_f1_s = [], [], [], []
for r, _ in step_runs:
    d = load_run(r, "val")
    mm, ms, _ = metric_stats(d, "egyptian_mau_recall")
    fm, fs, _ = metric_stats(d, "macro_f1")
    s_mau_m.append(mm)
    s_mau_s.append(ms)
    s_f1_m.append(fm)
    s_f1_s.append(fs)
ax.errorbar(
    sx,
    s_mau_m,
    yerr=s_mau_s,
    marker="o",
    linewidth=2.2,
    capsize=5,
    label="Egyptian Mau Recall",
    color="#E67E22",
)
ax.errorbar(
    sx,
    s_f1_m,
    yerr=s_f1_s,
    marker="^",
    linewidth=2.2,
    capsize=5,
    label="Macro-F1 (8 breeds)",
    color="#2ECC71",
)
for i in range(len(sx)):
    ax.annotate(
        f"{s_mau_m[i]:.1f}%",
        (sx[i], s_mau_m[i]),
        textcoords="offset points",
        xytext=(0, 8),
        ha="center",
        fontsize=9,
        fontweight="bold",
        color="#A04000",
    )
    ax.annotate(
        f"{s_f1_m[i]:.1f}%",
        (sx[i], s_f1_m[i]),
        textcoords="offset points",
        xytext=(0, 8),
        ha="center",
        fontsize=9,
        fontweight="bold",
        color="#1E8449",
    )
ax.set_xticks(sx)
ax.set_xticklabels([f"{st} steps" for _, st in step_runs], fontweight="bold")
ax.set_ylim(68, 98)
ax.set_ylabel("Validation Score (%)", fontweight="bold")
ax.set_title("(C) Denoising Steps Sweep (5 vs 10 vs 30)", fontweight="bold")
ax.legend(loc="lower right", frameon=True)
ax.grid(True, linestyle="--", alpha=0.55)

# Panel D: Scheduler Comparison
ax = axes[1, 1]
sch_runs = [
    ("m2-base", "dpm"),
    ("m2-scheduler-euler", "euler"),
    ("m2-scheduler-ddim", "ddim"),
]
cx = np.arange(len(sch_runs))
c_mau_m, c_mau_s, c_f1_m, c_f1_s = [], [], [], []
for r, _ in sch_runs:
    d = load_run(r, "val")
    mm, ms, _ = metric_stats(d, "egyptian_mau_recall")
    fm, fs, _ = metric_stats(d, "macro_f1")
    c_mau_m.append(mm)
    c_mau_s.append(ms)
    c_f1_m.append(fm)
    c_f1_s.append(fs)
b1 = ax.bar(
    cx - w / 2,
    c_mau_m,
    w,
    yerr=c_mau_s,
    capsize=4,
    label="Egyptian Mau Recall",
    color="#16A085",
    edgecolor="black",
)
b2 = ax.bar(
    cx + w / 2,
    c_f1_m,
    w,
    yerr=c_f1_s,
    capsize=4,
    label="Macro-F1 (8 breeds)",
    color="#2ECC71",
    edgecolor="black",
)
for rect, m, s in zip(
    list(b1) + list(b2), c_mau_m + c_f1_m, c_mau_s + c_f1_s, strict=False
):
    ax.text(
        rect.get_x() + rect.get_width() / 2,
        m + s + 1.1,
        f"{m:.1f}%",
        ha="center",
        va="bottom",
        fontsize=9,
        fontweight="bold",
    )
ax.set_xticks(cx)
ax.set_xticklabels([lbl.upper() for _, lbl in sch_runs], fontweight="bold")
ax.set_ylim(60, 102)
ax.set_ylabel("Validation Score (%)", fontweight="bold")
ax.set_title("(D) Scheduler Comparison (DPM vs Euler vs DDIM)", fontweight="bold")
ax.legend(loc="lower right", frameon=True)
ax.grid(axis="y", linestyle="--", alpha=0.55)

fig.suptitle(
    "Meeting 2: Single-Setting Ablation Sweeps (Validation Set, 5 Seeds Each)",
    fontweight="bold",
    y=0.98,
)
plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(EVIDENCE_DIR / "m2_sweeps.png")
plt.close()


# ---------------------------------------------------------------------------
# 3. Seed-Aligned Comparison Grid
# ---------------------------------------------------------------------------
grid_pools = [
    ("pool-mau-basic", "Simple prompt\n(pool-mau-basic)"),
    ("m2-base", "m2-base\n(CFG 7.5, 30s, dpm)"),
    ("m2-steps-5", "steps=5"),
    ("m2-guidance-2", "guidance=2"),
    ("m2-guidance-15", "guidance=15"),
    ("m2-scheduler-ddim", "scheduler=ddim"),
]
indices = [1, 3, 15, 17, 18]  # seeds 1001, 1003, 1015, 1017, 1018

fig, axes = plt.subplots(len(grid_pools), len(indices), figsize=(11.5, 13.5))
for r_i, (p_name, row_lbl) in enumerate(grid_pools):
    for c_i, img_idx in enumerate(indices):
        ax = axes[r_i, c_i]
        img_path = Path(f"pools/{p_name}/images/{p_name}-{img_idx:04d}.png")
        ax.imshow(Image.open(img_path))
        ax.set_xticks([])
        ax.set_yticks([])
        if r_i == 0:
            ax.set_title(
                f"Seed {1000 + img_idx} (#{img_idx})",
                fontsize=10.5,
                fontweight="bold",
                pad=6,
            )
        if c_i == 0:
            ax.set_ylabel(row_lbl, fontsize=9.5, fontweight="bold", labelpad=8)

fig.suptitle(
    "Same Starting Noise (Seed) Across Single-Setting Changes",
    fontweight="bold",
    y=0.99,
)
plt.tight_layout(rect=[0, 0, 1, 0.975])
plt.savefig(EVIDENCE_DIR / "m2_seed_comparison_grid.png", dpi=220)
plt.close()


# ---------------------------------------------------------------------------
# 4. Annotated Failure Examples Gallery
# ---------------------------------------------------------------------------
failures = [
    (
        "pools/m2-base/images/m2-base-0001.png",
        "Wrong breed / rosettes\n(m2-base-0001, seed 1001)",
    ),
    (
        "pools/m2-base/images/m2-base-0018.png",
        "Wrong coat (zebra stripes)\n(m2-base-0018, seed 1018)",
    ),
    (
        "pools/m2-steps-5/images/m2-steps-5-0015.png",
        "Headless / fused anatomy\n(m2-steps-5-0015, seed 1015)",
    ),
    (
        "pools/m2-steps-5/images/m2-steps-5-0017.png",
        "Color noise + extra tail\n(m2-steps-5-0017, seed 1017)",
    ),
    (
        "pools/m2-guidance-2/images/m2-guidance-2-0016.png",
        "Breed drift + face collapse\n(m2-guidance-2-0016, seed 1016)",
    ),
    (
        "pools/m2-guidance-15/images/m2-guidance-15-0003.png",
        "Prompt literalism (pyramid)\n(m2-guidance-15-0003, seed 1003)",
    ),
    (
        "pools/m2-scheduler-ddim/images/m2-scheduler-ddim-0017.png",
        "Merged hindquarters / extra tail\n(m2-scheduler-ddim-0017, seed 1017)",
    ),
    (
        "pools/m2-scheduler-ddim/images/m2-scheduler-ddim-0072.png",
        "Safety-checker blocked\n(m2-scheduler-ddim-0072, seed 1072)",
    ),
]

fig, axes = plt.subplots(2, 4, figsize=(13.5, 8.2))
for ax, (path_str, title) in zip(axes.flat, failures, strict=True):
    ax.imshow(Image.open(path_str))
    ax.set_title(title, fontsize=9.5, fontweight="bold", pad=6)
    ax.set_xticks([])
    ax.set_yticks([])

fig.suptitle(
    "Observed Synthetic Generation Failure Modes Across Meeting 2 Pools",
    fontweight="bold",
    y=0.97,
)
fig.subplots_adjust(
    hspace=0.28, wspace=0.08, top=0.88, bottom=0.03, left=0.02, right=0.98
)
plt.savefig(EVIDENCE_DIR / "m2_failure_examples.png", dpi=240)
plt.close()


# ---------------------------------------------------------------------------
# 5. Chosen Pool (m2-scheduler-ddim) Test Results vs Meeting 1 Baselines
# ---------------------------------------------------------------------------
test_runs = [
    ("m1-real", "m1-real", "#4A7BB0"),
    ("m1-oversample", "m1-oversample", "#E67E22"),
    ("m1-augment", "m1-augment", "#2E8B57"),
    ("m2-scheduler-ddim", "m2-scheduler-ddim\n(Selected M2)", "#8E44AD"),
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4))

# Panel A: Test Recall & Macro-F1
x = np.arange(len(test_runs))
w = 0.34
for i, (r_name, _lbl, color) in enumerate(test_runs):
    d = load_run(r_name, "test")
    rm, rs, r_pts = metric_stats(d, "egyptian_mau_recall", 100.0)
    fm, fs, f_pts = metric_stats(d, "macro_f1", 100.0)

    r1 = ax1.bar(
        i - w / 2,
        rm,
        w,
        yerr=rs,
        capsize=4,
        color=color,
        alpha=0.90,
        edgecolor="black",
        label="Test Mau Recall" if i == 0 else "",
    )
    r2 = ax1.bar(
        i + w / 2,
        fm,
        w,
        yerr=fs,
        capsize=4,
        color=color,
        alpha=0.45,
        hatch="//",
        edgecolor="black",
        label="Test Macro-F1" if i == 0 else "",
    )
    jit = np.linspace(-0.05, 0.05, len(r_pts))
    ax1.scatter(i - w / 2 + jit, r_pts, color="black", s=20, zorder=5)
    ax1.scatter(i + w / 2 + jit, f_pts, color="black", s=20, zorder=5)
    ax1.text(
        i - w / 2,
        max(rm + rs, max(r_pts)) + 1.5,
        f"{rm:.1f}%\n(±{rs:.1f}%)",
        ha="center",
        va="bottom",
        fontsize=8.3,
        fontweight="bold",
    )
    ax1.text(
        i + w / 2,
        max(fm + fs, max(f_pts)) + 1.5,
        f"{fm:.2f}%\n(±{fs:.2f}%)",
        ha="center",
        va="bottom",
        fontsize=8.3,
        fontweight="bold",
    )

ax1.set_xticks(x)
ax1.set_xticklabels([lbl for _, lbl, _ in test_runs], fontweight="bold")
ax1.set_ylim(35, 105)
ax1.set_ylabel("Test Score (%)", fontweight="bold")
ax1.set_title("(A) Test Egyptian Mau Recall & Macro-F1 (5 Seeds)", fontweight="bold")
ax1.legend(loc="upper left", frameon=True)
ax1.grid(axis="y", linestyle="--", alpha=0.55)

# Panel B: Misclassification error breakdown on test set (N=150 evals)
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
bw = 0.19
for i, (r_name, lbl, color) in enumerate(test_runs):
    vals = [err_counts[r_name][b] for b in err_breeds]
    pos = ex + (i - 1.5) * bw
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
                fontsize=8.2,
                fontweight="bold",
            )

ax2.set_xticks(ex)
ax2.set_xticklabels([f"Predicted as\n{b}" for b in err_breeds], fontweight="bold")
ax2.set_ylim(0, 52)
ax2.set_ylabel("Errors across 5 Seeds (150 Test Mau Evals)", fontweight="bold")
ax2.set_title("(B) Egyptian Mau Test Errors by Predicted Breed", fontweight="bold")
ax2.legend(loc="upper right", frameon=True, fontsize=8.5)
ax2.grid(axis="y", linestyle="--", alpha=0.55)

fig.suptitle(
    "Meeting 2 Test Evaluation: m2-scheduler-ddim vs Meeting 1 Baselines",
    fontweight="bold",
    y=0.98,
)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(EVIDENCE_DIR / "m2_test_vs_baselines.png")
plt.close()

print("Generated all 5 Meeting 2 evidence plots.")
