import textwrap
from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.0})
OUT_PDF = Path("report.pdf")


def new_a4_figure():
    fig = plt.figure(figsize=(8.27, 11.69), dpi=200)
    fig.patch.set_facecolor("white")
    return fig


def draw_heading(fig, y: float, text: str, size: float = 11.5) -> float:
    fig.text(
        0.06,
        y,
        text,
        fontsize=size,
        fontweight="bold",
        color="#1B365D",
        va="top",
    )
    return y - 0.022


def draw_para(
    fig, y: float, text: str, size: float = 8.6, lh: float = 0.0155, width: int = 96
) -> float:
    for paragraph in text.strip().split("\n"):
        wrapped = textwrap.wrap(paragraph, width=width) or [""]
        for line in wrapped:
            fig.text(0.06, y, line, fontsize=size, color="#222222", va="top")
            y -= lh
    return y - 0.008


def draw_table(
    fig,
    rect: list[float],
    col_labels: list[str],
    rows: list[list[str]],
    col_widths: list[float] | None = None,
    highlight_row: int | None = None,
    font_size: float = 7.6,
):
    ax = fig.add_axes(rect)
    ax.axis("off")
    tbl = ax.table(
        cellText=rows,
        colLabels=col_labels,
        colWidths=col_widths,
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(font_size)
    tbl.scale(1.0, 1.32)
    for (r, _c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#CCCCCC")
        cell.set_linewidth(0.6)
        if r == 0:
            cell.set_facecolor("#1B365D")
            cell.set_text_props(color="white", fontweight="bold")
        elif highlight_row is not None and r == highlight_row + 1:
            cell.set_facecolor("#EAF4FB")
            cell.set_text_props(fontweight="bold")
        elif r % 2 == 0:
            cell.set_facecolor("#F7F9FB")


def draw_image(fig, rect: list[float], img_path: str, caption: str | None = None):
    ax = fig.add_axes(rect)
    ax.imshow(mpimg.imread(img_path))
    ax.axis("off")
    if caption:
        fig.text(
            rect[0] + rect[2] / 2,
            rect[1] - 0.012,
            caption,
            ha="center",
            va="top",
            fontsize=7.5,
            style="italic",
            color="#444444",
        )


def footer(fig, page_num: int):
    fig.text(
        0.06,
        0.025,
        "Synthetic Data Generation with Diffusion Models — Bartlomiej Cichy",
        fontsize=7.5,
        color="#666666",
    )
    fig.text(
        0.94,
        0.025,
        f"Page {page_num} / 4",
        fontsize=7.5,
        color="#666666",
        ha="right",
    )


def build_report() -> None:
    with PdfPages(OUT_PDF) as pdf:
        # PAGE 1: Title, Protocol, Meeting 1
        fig = new_a4_figure()
        fig.text(
            0.06,
            0.955,
            "Synthetic Data Generation for Egyptian Mau Classification",
            fontsize=14.2,
            fontweight="bold",
            color="#1B365D",
            va="top",
        )
        fig.text(
            0.06,
            0.928,
            "Bartlomiej Cichy  |  Oxford-IIIT Pet (8 Breeds, 15 Minority Photos)  "
            "|  5-Seed Evaluation",
            fontsize=9.2,
            color="#4A607A",
            va="top",
        )

        y = 0.892
        y = draw_heading(fig, y, "1. Problem & Fixed Experimental Protocol")
        y = draw_para(
            fig,
            y,
            "In the fixed course split of Oxford-IIIT Pet (8 cat breeds), seven "
            "majority breeds have 70 training photos each while Egyptian Mau has "
            "only 15 (validation: 20/breed = 160; test: 30/breed = 240). Every "
            "method adds a fixed budget of +55 Egyptian Mau examples (reaching "
            "70/breed) and fine-tunes EfficientNet-B0 for 8 epochs across 5 seeds "
            "(0-4). Synthetic pools hold 110 attempts generated on an RTX 4060 "
            "Laptop GPU; each seed draws a random 55 usable images. Runs are "
            "selected strictly on validation metrics and contact sheets before "
            "running synth-test once per chosen run.",
        )

        y = draw_heading(
            fig, y - 0.004, "2. Meeting 1 — Real-Data Baselines (Oversampling vs Aug)"
        )
        y = draw_para(
            fig,
            y,
            "oversample() repeats the 15 photos evenly (3-4 extra copies + shuffle; "
            "all runs also receive RandomResizedCrop, HorizontalFlip, and ColorJitter "
            "in train.py). Initial m1-augment added Rotation(15), Perspective(0.2), "
            "and a second ColorJitter(hue=0.05), adding just +2.0 pp over oversampling "
            "(69.0% val; 70.7% test). Replacing stacked hue jitter and black corners "
            "with neutral-filled RandomAffine + autocontrast/sharpness/blur "
            "(m1-augment-v2, current balance.py) lifted val recall to 72.0% ± 2.7% SD "
            "(val F1 0.8953), yet remained capped by recycling the same 15 cats.",
        )

        draw_table(
            fig,
            [0.06, 0.492, 0.88, 0.13],
            [
                "Baseline Run",
                "Val Mau (±SD)",
                "Test Mau (±SD)",
                "Test Macro-F1",
                "Test Acc",
                "Test Mau Errors / 150",
            ],
            [
                [
                    "m1-real",
                    "48.0% ± 7.6%",
                    "50.7% ± 8.0%",
                    "0.8576 ± 0.0094",
                    "86.33%",
                    "74 (Bengal 45, R.Blue 25)",
                ],
                [
                    "m1-oversample",
                    "67.0% ± 5.7%",
                    "68.7% ± 1.8%",
                    "0.8798 ± 0.0099",
                    "88.08%",
                    "47 (Bengal 20, R.Blue 20)",
                ],
                [
                    "m1-augment (v1)",
                    "69.0% ± 6.5%",
                    "70.7% ± 5.5%",
                    "0.8789 ± 0.0122",
                    "88.00%",
                    "44 (Bengal 20, R.Blue 16)",
                ],
                [
                    "m1-augment-v2",
                    "72.0% ± 2.7%",
                    "val-only",
                    "val F1: 0.8953",
                    "val: 89.62%",
                    "not tested (v1 already tested)",
                ],
            ],
            col_widths=[0.16, 0.14, 0.14, 0.17, 0.12, 0.27],
            font_size=7.3,
        )

        draw_image(
            fig,
            [0.07, 0.058, 0.86, 0.405],
            "evidence/m1_mau_recall.png",
            "Figure 1: Meeting 1 Egyptian Mau validation and test recall "
            "(Mean ± 1 SD across 5 seeds).",
        )
        footer(fig, 1)
        pdf.savefig(fig)
        plt.close(fig)

        # PAGE 2: Meeting 2 & Meeting 3
        fig = new_a4_figure()
        y = 0.955
        y = draw_heading(
            fig, y, "3. Meeting 2 — Text-to-Image Generation (Stable Diffusion 1.5)"
        )
        y = draw_para(
            fig,
            y,
            "Starting from m2-base (4 varied prompts, guidance=7.5, steps=30, "
            "scheduler=dpm; 78.0% val recall), we varied one setting at a time "
            "across prompt complexity (pool-mau-basic, 79.0%), guidance "
            "(2, 7.5, 15), steps (5, 10, 30), and scheduler (dpm, euler, ddim). "
            "Contact sheets revealed Bengal rosettes from 'bronze spotted' "
            "prompts (m2-base-0001), zebra stripes from 'silver tabby' (0018), "
            "headless/neon artifacts at 5 steps (0015/0017), and literal pyramids "
            "at CFG 15 (0003). Visual sharpness diverged from classifier utility: "
            "Mau recall fell monotonically with guidance (82.0% -> 78.0% -> "
            "75.0%). While m2-guidance-2 tied m2-scheduler-ddim at 82.0% Mau "
            "recall, its breed drift cut Bengal val recall to 77.0% (Macro-F1 "
            "0.9007). m2-scheduler-ddim preserved all 8 breeds (Macro-F1 0.9083, "
            "Bengal 82.0%, 1/110 blocked) and reached 77.3% ± 2.8% test recall.",
        )
        draw_image(
            fig,
            [0.06, 0.49, 0.88, 0.285],
            "evidence/m2_sweeps.png",
            "Figure 2: Meeting 2 single-setting ablations (A: prompt, B: "
            "guidance & Bengal trade-off, C: steps, D: scheduler).",
        )

        y = 0.445
        y = draw_heading(
            fig, y, "4. Meeting 3 — Generation from Training Photos (img2img & IP)"
        )
        y = draw_para(
            fig,
            y,
            "Conditioning on the 15 training photos (ddim, same 4 prompts) showed "
            "opposite sweep directions confirming the same lesson: images near "
            "the training photos help least. Low img2img strength (0.3-0.5) "
            "copies source framing, studio backdrops, and signatures (©Chanan in "
            "m3-strength-0.5-0005), yielding 72.0%-76.0% val recall. Raising "
            "strength to 0.7-0.9 replaces backgrounds and reaches 77.0%-78.0% val "
            "(76.0% test for m3-strength-0.9). Conversely, light IP-Adapter "
            "(scale=0.3) creates fresh scenes (74.0% val, 75.3% test), whereas "
            "high scale (0.7-1.0) collapses back to repetitive upright studio "
            "profiles and drops to 71.0% (with 3/110 safety blocks at 1.0).",
        )
        draw_image(
            fig,
            [0.06, 0.065, 0.88, 0.235],
            "evidence/m3_sweeps.png",
            "Figure 3: Meeting 3 sweeps: moving away from source photos helps "
            "img2img (left); heavy IP-Adapter over-anchors (right).",
        )
        footer(fig, 2)
        pdf.savefig(fig)
        plt.close(fig)

        # PAGE 3: Meeting 4 & Failure Modes
        fig = new_a4_figure()
        y = 0.955
        y = draw_heading(
            fig, y, "5. Meeting 4 — Editing Training Photos: New Cats vs Backgrounds"
        )
        y = draw_para(
            fig,
            y,
            "Inpainting keeps every real cat pixel (Egyptian_Mau_165 skipped due "
            "to empty trimap, leaving 14 sources) and repaints only the "
            "background. A single autumn-bench prompt (m4-background-one) caused "
            "a clear background shortcut: val recall dropped to 67.0% (Macro-F1 "
            "0.8788, equal to oversampling). Cycling 6 varied scenes "
            "(m4-backgrounds) removed the shortcut (+4.0 pp to 71.0% val, 73.3% "
            "test), yet trailed T2I (82.0% val) with Macro-F1 0.8761. Outpainting "
            "at 1.25x, 1.5x, and 2.0x degraded monotonically (67.0% -> 65.0% -> "
            "62.0%, test 66.7% at 1.25x): shrinking the cat leaves fewer cat "
            "pixels inside the 224x224 crop while wrapping studio photos in "
            "picture frames (0004, 0007). Thus, the classifier needs genuinely "
            "new cats (poses, faces, coats), not new backgrounds alone.",
        )
        draw_image(
            fig,
            [0.06, 0.485, 0.88, 0.27],
            "evidence/m4_val_comparison.png",
            "Figure 4: Meeting 4 validation results (A: single-scene shortcut vs "
            "6 scenes vs M2 T2I; B: outpaint scale drop).",
        )
        draw_image(
            fig,
            [0.08, 0.065, 0.84, 0.375],
            "evidence/m4_failure_examples.png",
            "Figure 5: Typical editing failures (leg merge, hallucinated second "
            "cat, monochrome bleed, picture frames, safety block).",
        )
        footer(fig, 3)
        pdf.savefig(fig)
        plt.close(fig)

        # PAGE 4: Final Comparison, Uncertainty, Cost, Recommendation
        fig = new_a4_figure()
        y = 0.955
        y = draw_heading(fig, y, "6. Final Test Comparison Across Meetings 1–4")
        y = draw_para(
            fig,
            y,
            "The validation ranking held 100% intact on the 240 held-out test "
            "photos. m2-scheduler-ddim ranks #1 on both Egyptian Mau recall "
            "(77.3% ± 2.8%) and 8-breed Macro-F1 (0.8951 ± 0.0102), beating "
            "m1-oversample on all 5 seeds (+3.3 to +13.3 pp) and beating or "
            "tying m1-augment on all 5 seeds (0.0 to +13.3 pp).",
        )

        draw_table(
            fig,
            [0.04, 0.65, 0.92, 0.235],
            [
                "Chosen Run",
                "Val Mau",
                "Test Mau ± SD",
                "Test F1",
                "Δ vs Oversample",
                "Δ vs Augment",
                "Cost (Time/Blk)",
            ],
            [
                [
                    "m1-real",
                    "48.0%",
                    "50.7% ± 8.0%",
                    "0.8576",
                    "-18.0 [-26.7,-6.7]",
                    "-20.0 [-33.3,-10.0]",
                    "0m / -",
                ],
                [
                    "m1-oversample",
                    "67.0%",
                    "68.7% ± 1.8%",
                    "0.8798",
                    "0.0",
                    "-2.0 [-6.7,+3.3]",
                    "0m / -",
                ],
                [
                    "m1-augment",
                    "69.0%",
                    "70.7% ± 5.5%",
                    "0.8789",
                    "+2.0 [-3.3,+6.7]",
                    "0.0",
                    "0m / -",
                ],
                [
                    "m2-scheduler-ddim",
                    "82.0%",
                    "77.3% ± 2.8%",
                    "0.8951",
                    "+8.7 [+3.3,+13.3]",
                    "+6.7 [0.0,+13.3]",
                    "5.97m / 1/110",
                ],
                [
                    "m3-strength-0.9",
                    "78.0%",
                    "76.0% ± 2.8%",
                    "0.8917",
                    "+7.3 [+3.3,+13.3]",
                    "+5.3 [-3.3,+10.0]",
                    "5.42m / 0/110",
                ],
                [
                    "m3-ip-0.3",
                    "74.0%",
                    "75.3% ± 3.0%",
                    "0.8864",
                    "+6.7 [+3.3,+13.3]",
                    "+4.7 [-3.3,+13.3]",
                    "5.99m / 0/110",
                ],
                [
                    "m4-backgrounds",
                    "71.0%",
                    "73.3% ± 5.3%",
                    "0.8761",
                    "+4.7 [0.0,+13.3]",
                    "+2.7 [-3.3,+6.7]",
                    "5.92m / 0/110",
                ],
                [
                    "m4-outpaint-1.25",
                    "67.0%",
                    "66.7% ± 4.7%",
                    "0.8745",
                    "-2.0 [-6.7,+3.3]",
                    "-4.0 [-6.7,0.0]",
                    "5.92m / 2/110",
                ],
            ],
            col_widths=[0.175, 0.08, 0.145, 0.095, 0.18, 0.175, 0.15],
            highlight_row=3,
            font_size=7.0,
        )

        draw_image(
            fig,
            [0.05, 0.355, 0.90, 0.275],
            "evidence/final_test_comparison.png",
            "Figure 6: Held-out test scores (A) and paired seed-by-seed gains "
            "over M1 baselines (B).",
        )

        y = 0.315
        y = draw_heading(fig, y, "7. Recommendation & Key Conclusions")
        y = draw_para(
            fig,
            y,
            "• Recommendation: USE unconditioned T2I (m2-scheduler-ddim) with "
            "prompt refinement to avoid Bengal triggers.\n"
            "• Gain & Uncertainty: Cuts test Mau errors from 74 (m1-real) and "
            "44 (m1-augment) to 34/150, halving seed SD (2.8% vs 5.5%) and "
            "Russian Blue errors (16 -> 8) while maintaining 8-breed Macro-F1.\n"
            "• Key Levers: Guidance scale (low CFG avoids stereotypes) and DDIM "
            "in M2; moving away from source photos in M3; generating new cats "
            "rather than just new backgrounds in M4.\n"
            "• Cost & Limitation: ~6.0 min per 110-image pool on RTX 4060 (<=2% "
            "safety blocks). Bengal test errors stayed 21/150 due to 'bronze "
            "spotted' prompts—revising prompts toward silver spotted coats is "
            "the immediate next step.",
            size=8.2,
            lh=0.015,
            width=102,
        )
        footer(fig, 4)
        pdf.savefig(fig)
        plt.close(fig)

    print(f"Saved {OUT_PDF}")


if __name__ == "__main__":
    build_report()
