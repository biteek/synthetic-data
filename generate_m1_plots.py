import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

style = (
    "seaborn-v0_8-whitegrid"
    if "seaborn-v0_8-whitegrid" in plt.style.available
    else "default"
)
plt.style.use(style)
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.size": 11,
        "axes.titlesize": 13,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9.5,
        "figure.titlesize": 14,
        "figure.dpi": 300,
    }
)

evidence_dir = Path("evidence")
evidence_dir.mkdir(exist_ok=True)

val_runs = {
    "m1-real": ("m1-real (Imbalanced)", "#4A7BB0"),
    "m1-oversample": ("m1-oversample", "#E67E22"),
    "m1-augment": ("m1-augment (v1)", "#2E8B57"),
    "m1-augment-v2": ("m1-augment-v2 (val only)", "#16A085"),
}
test_runs = ["m1-real", "m1-oversample", "m1-augment"]

val_data = {
    r: json.loads(Path(f"runs/{r}/results.json").read_text()) for r in val_runs
}
test_data = {
    r: json.loads(Path(f"runs/{r}/test-results.json").read_text()) for r in test_runs
}

for r, data in val_data.items():
    rec = [s["egyptian_mau_recall"] for s in data["seeds"]]
    f1 = [s["macro_f1"] for s in data["seeds"]]
    acc = [s["accuracy"] for s in data["seeds"]]
    print(
        f"{r} val: recall={np.mean(rec):.4f}±{np.std(rec, ddof=1):.4f} | "
        f"f1={np.mean(f1):.4f}±{np.std(f1, ddof=1):.4f} | "
        f"acc={np.mean(acc):.4f}±{np.std(acc, ddof=1):.4f}"
    )


def plot_val_test_bars(
    metric_key: str,
    ylabel: str,
    title: str,
    ylim: tuple[float, float],
    fmt: str,
    label_pad: float,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    width = 0.19
    val_offsets = [-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width]
    test_offsets = [-width, 0.0, width]

    for i, (r_key, (r_label, color)) in enumerate(val_runs.items()):
        vals = [s[metric_key] * 100 for s in val_data[r_key]["seeds"]]
        xs = [0.0 + val_offsets[i]]
        means = [float(np.mean(vals))]
        stds = [float(np.std(vals, ddof=1))]
        raw_groups = [vals]

        if r_key in test_data:
            t_idx = test_runs.index(r_key)
            t_vals = [s[metric_key] * 100 for s in test_data[r_key]["seeds"]]
            xs.append(1.0 + test_offsets[t_idx])
            means.append(float(np.mean(t_vals)))
            stds.append(float(np.std(t_vals, ddof=1)))
            raw_groups.append(t_vals)

        rects = ax.bar(
            xs,
            means,
            width,
            yerr=stds,
            capsize=4.5,
            label=r_label,
            color=color,
            alpha=0.88,
            edgecolor="black",
            linewidth=1.0,
        )
        for x_pos, raw_pts in zip(xs, raw_groups, strict=True):
            jitter = np.linspace(-0.035, 0.035, len(raw_pts))
            ax.scatter(
                [x_pos + j for j in jitter],
                raw_pts,
                color="black",
                s=24,
                zorder=5,
                alpha=0.75,
            )
        for rect, mean, std, raw_pts in zip(
            rects, means, stds, raw_groups, strict=True
        ):
            top = max(mean + std, max(raw_pts)) + label_pad
            ax.annotate(
                f"{mean:{fmt}}%\n(±{std:{fmt}}%)",
                xy=(rect.get_x() + rect.get_width() / 2, top),
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
            )

    ax.set_ylabel(ylabel, fontweight="bold")
    ax.set_title(title, fontweight="bold", pad=14)
    ax.set_xticks([0.0, 1.0])
    ax.set_xticklabels(["Validation Set", "Test Set"], fontweight="bold", fontsize=11)
    ax.set_ylim(*ylim)
    ax.legend(loc="upper left", frameon=True, ncol=2)
    ax.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close(fig)
    print(f"Saved {out_path}")


plot_val_test_bars(
    metric_key="egyptian_mau_recall",
    ylabel="Egyptian Mau Recall (%)",
    title="Meeting 1: Egyptian Mau Recall Across Baselines (Mean ± 1 SD, 5 Seeds)",
    ylim=(0, 112),
    fmt=".1f",
    label_pad=3.0,
    out_path=evidence_dir / "m1_mau_recall.png",
)

plot_val_test_bars(
    metric_key="macro_f1",
    ylabel="Macro-F1 Score (%) across All 8 Breeds",
    title="Meeting 1: Macro-F1 Across Baselines (Mean ± 1 SD, 5 Seeds)",
    ylim=(75, 102),
    fmt=".2f",
    label_pad=1.0,
    out_path=evidence_dir / "m1_macro_f1.png",
)

# -------------------------------------------------------------
# Plot 3: Per-Breed Recall Breakdown on Test Set
# -------------------------------------------------------------
breeds = sorted(test_data["m1-real"]["seeds"][0]["recall"].keys())
fig, ax = plt.subplots(figsize=(12, 5.8))

x_breeds = np.arange(len(breeds))
width_b = 0.26

for i, r_key in enumerate(test_runs):
    r_label, color = val_runs[r_key]
    b_means = [
        np.mean([s["recall"][b] * 100 for s in test_data[r_key]["seeds"]])
        for b in breeds
    ]
    b_stds = [
        np.std([s["recall"][b] * 100 for s in test_data[r_key]["seeds"]], ddof=1)
        for b in breeds
    ]
    pos = x_breeds + (i - 1) * width_b
    ax.bar(
        pos,
        b_means,
        width_b,
        yerr=b_stds,
        capsize=3.5,
        label=r_label,
        color=color,
        alpha=0.88,
        edgecolor="black",
    )

ax.set_ylabel("Test Recall (%)", fontweight="bold")
ax.set_title(
    "Meeting 1: Test Recall by Cat Breed across Baselines (Mean ± 1 SD over 5 Seeds)",
    fontweight="bold",
    pad=15,
)
ax.set_xticks(x_breeds)
ax.set_xticklabels(breeds, rotation=25, ha="right", fontsize=10.5)
mau_idx = breeds.index("Egyptian Mau")
ax.get_xticklabels()[mau_idx].set_fontweight("bold")
ax.get_xticklabels()[mau_idx].set_color("#C0392B")
ax.set_ylim(0, 115)
ax.legend(loc="upper right", frameon=True)
ax.grid(axis="y", linestyle="--", alpha=0.6)

plt.tight_layout()
p3 = evidence_dir / "m1_per_breed_test_recall.png"
plt.savefig(p3)
plt.close(fig)
print(f"Saved {p3}")

# -------------------------------------------------------------
# Plot 4: Egyptian Mau Test Errors / Misclassifications Breakdown
# -------------------------------------------------------------
fig, ax = plt.subplots(figsize=(8.5, 5))

error_data = {
    "Bengal": [45, 20, 20],
    "Russian Blue": [25, 20, 16],
    "Abyssinian": [4, 6, 7],
    "Siamese": [0, 1, 1],
}
err_cats = list(error_data.keys())
x_err = np.arange(len(err_cats))
w_err = 0.25

for i, r_key in enumerate(test_runs):
    r_label, color = val_runs[r_key]
    counts = [error_data[k][i] for k in err_cats]
    pos = x_err + (i - 1) * w_err
    rects = ax.bar(pos, counts, w_err, label=r_label, color=color, edgecolor="black")
    for bar in rects:
        h = bar.get_height()
        if h > 0:
            ax.annotate(
                f"{h}",
                xy=(bar.get_x() + bar.get_width() / 2, h + 0.6),
                ha="center",
                va="bottom",
                fontweight="bold",
                fontsize=9.5,
            )

ax.set_ylabel("Misclassifications Count (N=150 total over 5 seeds)", fontweight="bold")
ax.set_title(
    "Meeting 1: Egyptian Mau Test Errors Breakdown by Predicted Breed",
    fontweight="bold",
    pad=15,
)
ax.set_xticks(x_err)
ax.set_xticklabels(
    [f"Confused as\n{c}" for c in err_cats], fontweight="bold", fontsize=10.5
)
ax.set_ylim(0, 52)
ax.legend(loc="upper right", frameon=True)
ax.grid(axis="y", linestyle="--", alpha=0.6)

plt.tight_layout()
p4 = evidence_dir / "m1_mau_misclassifications.png"
plt.savefig(p4)
plt.close(fig)
print(f"Saved {p4}")
