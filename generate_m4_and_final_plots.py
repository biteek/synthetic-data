import json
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
        "axes.titlesize": 12.2,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
        "legend.fontsize": 8.8,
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
# 1. Meeting 4 Validation Comparison (Inpaint vs Outpaint vs Earlier)
# ---------------------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.4), sharey=True)

inpaint_runs = [
    ("m1-real", "m1-real", "#7F8C8D"),
    ("m1-oversample", "m1-oversample", "#95A5A6"),
    ("m1-augment", "m1-augment", "#5D6D7E"),
    ("m4-background-one", "inpaint\n(1 scene)", "#E67E22"),
    ("m4-backgrounds", "inpaint\n(6 scenes)", "#27AE60"),
    ("m2-scheduler-ddim", "M2 T2I\n(ddim)", "#8E44AD"),
]

x1 = np.arange(len(inpaint_runs))
w = 0.34
for i, (r_name, _lbl, color) in enumerate(inpaint_runs):
    d = load_run(r_name, "val")
    rm, rs, r_pts = metric_stats(d, "egyptian_mau_recall")
    fm, fs, _ = metric_stats(d, "macro_f1")
    ax1.bar(
        i - w / 2,
        rm,
        w,
        yerr=rs,
        capsize=3.5,
        color=color,
        alpha=0.90,
        edgecolor="black",
        label="Val Mau Recall" if i == 0 else "",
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
        label="Val Macro-F1" if i == 0 else "",
    )
    jit = np.linspace(-0.04, 0.04, len(r_pts))
    ax1.scatter(i - w / 2 + jit, r_pts, color="black", s=16, zorder=5)
    ax1.text(
        i - w / 2,
        max(rm + rs, max(r_pts)) + 1.4,
        f"{rm:.1f}%",
        ha="center",
        va="bottom",
        fontsize=8.2,
        fontweight="bold",
    )
    ax1.text(
        i + w / 2,
        fm + fs + 1.4,
        f"{fm:.1f}%",
        ha="center",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
    )

ax1.set_xticks(x1)
ax1.set_xticklabels([lbl for _, lbl, _ in inpaint_runs], fontweight="bold")
ax1.set_ylim(35, 102)
ax1.set_ylabel("Validation Score (%)", fontweight="bold")
ax1.set_title("(A) Inpainting: 1 Scene Shortcut vs 6 Varied Scenes", fontweight="bold")
ax1.legend(loc="upper left", frameon=True)
ax1.grid(axis="y", linestyle="--", alpha=0.55)

# Panel B: Outpainting Scale Sweep
out_runs = [
    ("m4-outpaint-1.25", 1.25),
    ("m4-outpaint-1.5", 1.5),
    ("m4-outpaint-2.0", 2.0),
]
ox = [s for _, s in out_runs]
om_mau, os_mau, om_f1, os_f1 = [], [], [], []
for r_name, _ in out_runs:
    d = load_run(r_name, "val")
    rm, rs, _ = metric_stats(d, "egyptian_mau_recall")
    fm, fs, _ = metric_stats(d, "macro_f1")
    om_mau.append(rm)
    os_mau.append(rs)
    om_f1.append(fm)
    os_f1.append(fs)

m1_aug_mau, _, _ = metric_stats(load_run("m1-augment", "val"), "egyptian_mau_recall")
m2_mau, _, _ = metric_stats(load_run("m2-scheduler-ddim", "val"), "egyptian_mau_recall")

ax2.errorbar(
    ox,
    om_mau,
    yerr=os_mau,
    marker="o",
    linewidth=2.3,
    capsize=5,
    color="#C0392B",
    label="Outpaint Mau Recall",
)
ax2.errorbar(
    ox,
    om_f1,
    yerr=os_f1,
    marker="^",
    linewidth=2.1,
    capsize=5,
    color="#2ECC71",
    label="Outpaint Macro-F1",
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
for xv, ym, yf in zip(ox, om_mau, om_f1, strict=True):
    ax2.annotate(
        f"{ym:.1f}%",
        (xv, ym),
        textcoords="offset points",
        xytext=(0, 9),
        ha="center",
        fontsize=8.8,
        fontweight="bold",
        color="#922B21",
    )
    ax2.annotate(
        f"{yf:.1f}%",
        (xv, yf),
        textcoords="offset points",
        xytext=(0, 8),
        ha="center",
        fontsize=8.5,
        fontweight="bold",
        color="#1E8449",
    )

ax2.set_xticks(ox)
ax2.set_xlabel("Outpaint Zoom-Out Scale (--outpaint-scale)", fontweight="bold")
ax2.set_title("(B) Outpainting Scale Sweep (1.25x to 2.0x)", fontweight="bold")
ax2.set_xlim(1.12, 2.15)
ax2.legend(loc="lower left", frameon=True)
ax2.grid(True, linestyle="--", alpha=0.55)

fig.suptitle(
    "Meeting 4: Editing Training Photos (Inpainting & Outpainting, 5 Seeds)",
    fontweight="bold",
    y=0.98,
)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(EVIDENCE_DIR / "m4_val_comparison.png")
plt.close()


# ---------------------------------------------------------------------------
# 2. Meeting 4 Editing Failure Examples
# ---------------------------------------------------------------------------
failures = [
    (
        "pools/m4-background-one/images/m4-background-one-0001.png",
        "Background shortcut + leg merge\n(m4-background-one-0001)",
    ),
    (
        "pools/m4-backgrounds/images/m4-backgrounds-0007.png",
        "Hallucinated second cat body\n(m4-backgrounds-0007)",
    ),
    (
        "pools/m4-backgrounds/images/m4-backgrounds-0018.png",
        "Monochrome background bleed\n(m4-backgrounds-0018)",
    ),
    (
        "pools/m4-outpaint-1.25/images/m4-outpaint-1.25-0004.png",
        "Picture-frame border artifact\n(m4-outpaint-1.25-0004)",
    ),
    (
        "pools/m4-outpaint-2.0/images/m4-outpaint-2.0-0007.png",
        "Framed canvas on grass\n(m4-outpaint-2.0-0007)",
    ),
    (
        "pools/m4-outpaint-1.25/images/m4-outpaint-1.25-0022.png",
        "Safety-checker blocked\n(m4-outpaint-1.25-0022)",
    ),
]

fig, axes = plt.subplots(2, 3, figsize=(11.2, 7.9))
for ax, (path_str, title) in zip(axes.flat, failures, strict=True):
    ax.imshow(Image.open(path_str))
    ax.set_title(title, fontsize=9.5, fontweight="bold", pad=6)
    ax.set_xticks([])
    ax.set_yticks([])

fig.suptitle(
    "Observed Inpainting & Outpainting Failure Modes (Meeting 4)",
    fontweight="bold",
    y=0.97,
)
fig.subplots_adjust(
    hspace=0.28, wspace=0.08, top=0.88, bottom=0.03, left=0.02, right=0.98
)
plt.savefig(EVIDENCE_DIR / "m4_failure_examples.png", dpi=240)
plt.close()


# ---------------------------------------------------------------------------
# 3. Final Comparison Across Meetings 1-4 (Test Results + Seed Deltas)
# ---------------------------------------------------------------------------
final_runs = [
    ("m1-real", "M1: Real\n(imbalanced)", "#7F8C8D"),
    ("m1-oversample", "M1: Oversample", "#95A5A6"),
    ("m1-augment", "M1: Augment", "#5D6D7E"),
    ("m2-scheduler-ddim", "M2: T2I\n(ddim)", "#8E44AD"),
    ("m3-strength-0.9", "M3: img2img\n(strength=0.9)", "#2980B9"),
    ("m3-ip-0.3", "M3: IP-Adapter\n(scale=0.3)", "#D35400"),
    ("m4-backgrounds", "M4: Inpaint\n(6 scenes)", "#27AE60"),
    ("m4-outpaint-1.25", "M4: Outpaint\n(scale=1.25)", "#C0392B"),
]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.0))

x = np.arange(len(final_runs))
w = 0.36
for i, (r_name, _lbl, color) in enumerate(final_runs):
    d = load_run(r_name, "test")
    rm, rs, r_pts = metric_stats(d, "egyptian_mau_recall")
    fm, fs, f_pts = metric_stats(d, "macro_f1")

    ax1.bar(
        i - w / 2,
        rm,
        w,
        yerr=rs,
        capsize=3.0,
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
        capsize=3.0,
        color=color,
        alpha=0.45,
        hatch="//",
        edgecolor="black",
        label="Test Macro-F1" if i == 0 else "",
    )
    jit = np.linspace(-0.05, 0.05, len(r_pts))
    ax1.scatter(i - w / 2 + jit, r_pts, color="black", s=13, zorder=5)
    ax1.scatter(i + w / 2 + jit, f_pts, color="black", s=13, zorder=5)
    ax1.text(
        i - w / 2,
        max(rm + rs, max(r_pts)) + 1.3,
        f"{rm:.1f}%",
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
    )
    ax1.text(
        i + w / 2,
        max(fm + fs, max(f_pts)) + 1.3,
        f"{fm:.1f}%",
        ha="center",
        va="bottom",
        fontsize=7.6,
        fontweight="bold",
    )

ax1.set_xticks(x)
ax1.set_xticklabels(
    [lbl for _, lbl, _ in final_runs], fontsize=8.2, fontweight="bold", rotation=18
)
ax1.set_ylim(35, 102)
ax1.set_ylabel("Test Score (%)", fontweight="bold")
ax1.set_title("(A) Held-Out Test Performance Across All Chosen Runs", fontweight="bold")
ax1.legend(loc="upper left", frameon=True)
ax1.grid(axis="y", linestyle="--", alpha=0.55)

# Panel B: Paired seed-by-seed differences vs m1-oversample and m1-augment
over_pts = [
    s["egyptian_mau_recall"] * 100.0 for s in load_run("m1-oversample", "test")["seeds"]
]
aug_pts = [
    s["egyptian_mau_recall"] * 100.0 for s in load_run("m1-augment", "test")["seeds"]
]

synth_runs = final_runs[3:]
y_pos = np.arange(len(synth_runs))
for idx, (r_name, _lbl, color) in enumerate(synth_runs):
    pts = [s["egyptian_mau_recall"] * 100.0 for s in load_run(r_name, "test")["seeds"]]
    d_over = [p - o for p, o in zip(pts, over_pts, strict=True)]
    d_aug = [p - a for p, a in zip(pts, aug_pts, strict=True)]

    m_o, min_o, max_o = float(np.mean(d_over)), min(d_over), max(d_over)
    m_a, min_a, max_a = float(np.mean(d_aug)), min(d_aug), max(d_aug)

    ax2.plot(
        [min_o, max_o],
        [idx - 0.14, idx - 0.14],
        color=color,
        linewidth=2.6,
        alpha=0.85,
    )
    ax2.scatter(
        d_over,
        [idx - 0.14] * 5,
        color=color,
        edgecolor="black",
        s=36,
        zorder=5,
        label="vs m1-oversample" if idx == 0 else "",
    )
    ax2.scatter([m_o], [idx - 0.14], color="black", marker="D", s=45, zorder=6)

    ax2.plot(
        [min_a, max_a],
        [idx + 0.14, idx + 0.14],
        color=color,
        linewidth=2.0,
        linestyle="--",
        alpha=0.75,
    )
    ax2.scatter(
        d_aug,
        [idx + 0.14] * 5,
        color="white",
        edgecolor=color,
        linewidth=1.6,
        s=36,
        zorder=5,
        label="vs m1-augment" if idx == 0 else "",
    )
    ax2.scatter([m_a], [idx + 0.14], color="black", marker="D", s=45, zorder=6)

    ax2.text(
        max(max_o, max_a) + 0.6,
        idx - 0.14,
        f"Δover: {m_o:+.1f} pp",
        va="center",
        fontsize=8.1,
        fontweight="bold",
    )
    ax2.text(
        max(max_o, max_a) + 0.6,
        idx + 0.14,
        f"Δaug: {m_a:+.1f} pp",
        va="center",
        fontsize=8.1,
    )

ax2.axvline(0.0, color="black", linestyle="-", linewidth=1.2)
ax2.set_yticks(y_pos)
ax2.set_yticklabels(
    [lbl.replace("\n", " ") for _, lbl, _ in synth_runs], fontweight="bold"
)
ax2.invert_yaxis()
ax2.set_xlim(-9.5, 22.5)
ax2.set_xlabel("Paired Test Mau Recall Gain (pp, 5 Seeds)", fontweight="bold")
ax2.set_title("(B) Seed-by-Seed Gain Over Baselines (Mean & Range)", fontweight="bold")
ax2.legend(loc="lower right", frameon=True)
ax2.grid(axis="x", linestyle="--", alpha=0.55)

fig.suptitle(
    "Final Comparison (Meetings 1–4): Held-Out Test Results and Paired Uncertainty",
    fontweight="bold",
    y=0.98,
)
plt.tight_layout(rect=[0, 0, 1, 0.94])
plt.savefig(EVIDENCE_DIR / "final_test_comparison.png")
plt.close()

print("Generated all Meeting 4 and Final Comparison plots.")
