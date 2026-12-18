# Synthetic Data Generation with Diffusion Models

**Student:** Bartłomiej Cichy  
**Course:** [Synthetic Data Generation with Diffusion Models](https://patrykbart.github.io/teaching/synthetic-data-generation-with-diffusion-models/)  
**Detailed Experiment Log:** [`EXPERIMENTS.md`](EXPERIMENTS.md) | **Technical Report (PDF):** [`report.pdf`](report.pdf)  
**Decision-Tree Presentation:** [`PRESENTATION.md`](PRESENTATION.md) | **Slides (16:9 PDF):** [`presentation_slides.pdf`](presentation_slides.pdf) | **Flowchart:** [`evidence/decision_flowchart.png`](evidence/decision_flowchart.png)

---

## Quick Navigation

- [Repository Structure & Where to Look](#repository-structure)
- [Meeting 1 — Real-Data Baselines (Completed)](#meeting-1--real-data-baselines)
- [Meeting 2 — Text-to-Image Generation](#meeting-2--text-to-image-generation)
- [Meeting 3 — Generation from Training Photos](#meeting-3--generation-from-training-photos)
- [Meeting 4 — Editing Training Photos](#meeting-4--editing-training-photos)
- [Final Comparison](#final-comparison)
- [Commands to Reproduce](#commands-to-reproduce)

---

## Repository Structure

| Path | Contents & Purpose |
| :--- | :--- |
| [`EXPERIMENTS.md`](EXPERIMENTS.md) | **Main laboratory logbook** with full tables, charts, and analysis per meeting |
| [`PRESENTATION.md`](PRESENTATION.md) | **Decision-making presentation script** (`Problem → Options → Decision → Result → Takeaway`) |
| [`presentation_slides.pdf`](presentation_slides.pdf) | **Ready-to-present 8-slide 16:9 deck** illustrating all 6 decision cycles and failed attempts |
| [`report.pdf`](report.pdf) | **4-page technical report (PDF)** summarizing protocol, ablations, uncertainty, and recommendation |
| [`src/synthdata/balance.py`](src/synthdata/balance.py) | Implementations of `oversample()` and `augment()` (`m1-augment-v2`) |
| [`evidence/`](evidence/) | High-resolution evaluation charts (`m1_*`–`m4_*`, `final_*`, `decision_flowchart.png`) |
| [`runs/`](runs/) | Metrics (`results.json`, `test-results.json`) across 25 runs (125 trained models) |
| [`pools/`](pools/) | Generated synthetic image pools, `manifest.jsonl`, `pool.json`, and `contact-sheet.jpg` |
| `generate_*.py` | Reproducible scripts regenerating all evidence plots, `report.pdf`, and `presentation_slides.pdf` |

---

## Meeting 1 — Real-Data Baselines

- **Objective:** Evaluate how classical imbalance countermeasures (oversampling and label-preserving data augmentation) impact Egyptian Mau recall compared to imbalanced training data.
- **Implemented Code:**
  - `oversample()` in [`src/synthdata/balance.py`](src/synthdata/balance.py): Repeats the 15 minority photos 3 full times (`45`) plus `rng.sample(minority_photos, 10)` and `rng.shuffle()` to reach the 55-sample budget reproducibly.
  - `augment()` in [`src/synthdata/balance.py`](src/synthdata/balance.py): Runs before `train.TRAIN_TRANSFORM` (`RandomResizedCrop`, `RandomHorizontalFlip`, `ColorJitter(0.15)`) on the 55 added copies (`train.even_order`). Initial `m1-augment` used `RandomRotation(15)`, `RandomPerspective(0.2, p=0.5)`, and `ColorJitter(0.2, 0.2, 0.2, 0.05)`; updated `m1-augment-v2` (current `balance.py`) drops stacked hue/color jitter and black corners in favor of neutral-filled `RandomAffine` (`20°`, shift `0.08`, scale `0.85–1.15`, shear `8`, `fill=128`), `RandomAutocontrast(0.3)`, `RandomAdjustSharpness(1.8, p=0.3)`, and `GaussianBlur` (`p=0.25`).
- **Completed Runs (`Mean ± SD` = sample standard deviation across 5 seeds):**
  - `runs/m1-real/` (imbalanced baseline, 15 real Egyptian Mau training photos; duplicate `runs/baseline-real` removed)
  - `runs/m1-oversample/` (oversampling +55 photos)
  - `runs/m1-augment/` (v1 augmentation +55 photos, tested)
  - `runs/m1-augment-v2/` (v2 augmentation +55 photos, validation-only ablation)

### Summary of Results (5 Seeds, Mean ± SD)

| Run | Validation Mau Recall | Test Mau Recall | Test Macro-F1 (All 8 Breeds) | Test Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| `m1-real` | 48.0% ± 7.6% | 50.7% ± 8.0% | 0.8576 ± 0.0094 | 86.33% ± 0.80% |
| `m1-oversample` | 67.0% ± 5.7% | 68.67% ± 1.8% | 0.8798 ± 0.0099 | 88.08% ± 1.00% |
| `m1-augment` (v1) | 69.0% ± 6.5% | 70.67% ± 5.5% | 0.8789 ± 0.0122 | 88.00% ± 1.16% |
| `m1-augment-v2` | 72.0% ± 2.7% | *(val only)* | *(val Macro-F1: 0.8953 ± 0.0073)* | *(val Acc: 89.62%)* |

### Key Evidence & Charts (in [`evidence/`](evidence/))

- [`evidence/m1_mau_recall.png`](evidence/m1_mau_recall.png): Egyptian Mau recall across Validation & Test sets with individual seed distributions.
- [`evidence/m1_macro_f1.png`](evidence/m1_macro_f1.png): Macro-F1 across all 8 breeds.
- [`evidence/m1_per_breed_test_recall.png`](evidence/m1_per_breed_test_recall.png): Test recall by breed confirming non-minority classes remain intact (>85–98%).
- [`evidence/m1_mau_misclassifications.png`](evidence/m1_mau_misclassifications.png): Error destination breakdown (Bengal, Russian Blue, Abyssinian).

### Key Takeaway
> **Oversampling lifts test recall by +18.0 pp, while tuning classical augmentation (`m1-augment` 69.0% → `m1-augment-v2` 72.0% ± 2.7% SD on validation) yields a modest gain by avoiding stacked hue jitter, yet still hits a ~72% ceiling.**  
> *Why:* `train.TRAIN_TRANSFORM` already applies crops, horizontal flips, and color jitter to every run; adding affine/focus perturbations in `augment()` still recycles the exact same 15 underlying cats and cannot synthesize novel feline poses, backgrounds, or viewpoints. Full commentary in [`EXPERIMENTS.md`](EXPERIMENTS.md).

---

## Meeting 2 — Text-to-Image Generation

- **Objective:** Generate synthetic Egyptian Mau pools with Stable Diffusion 1.5 (`t2i`), inspect failure modes on contact sheets, sweep single generation settings (`prompt`, `guidance`, `steps`, `scheduler`), and evaluate downstream classification on the fixed course split.
- **Pools & Runs:**
  - Base pool: [`pools/m2-base/`](pools/m2-base/) (4 varied prompts, `guidance=7.5`, `steps=30`, `scheduler=dpm`)
  - Simple prompt reference: [`pools/pool-mau-basic/`](pools/pool-mau-basic/) (`runs/exp-synthetic-basic`)
  - Single-setting ablations: `m2-guidance-2`, `m2-guidance-15`, `m2-steps-5`, `m2-steps-10`, `m2-scheduler-euler`, **`m2-scheduler-ddim`** (selected)
- **Summary of Results (5 Seeds):**
  - Validation: `m2-scheduler-ddim` reached **82.0% ± 5.7%** Egyptian Mau recall and **0.9083 ± 0.0095** Macro-F1 (vs `69.0%` / `0.8919` for `m1-augment`).
  - Test (`m2-scheduler-ddim`): **77.3% ± 2.8%** Egyptian Mau recall (+6.7 pp over `m1-augment`), **0.8951 ± 0.0102** Macro-F1, **89.50% ± 0.99%** Accuracy, cutting Russian Blue confusions in half (`16 → 8`).
- **Evidence & Plots:** [`evidence/m2_all_pools_val.png`](evidence/m2_all_pools_val.png), [`evidence/m2_sweeps.png`](evidence/m2_sweeps.png), [`evidence/m2_seed_comparison_grid.png`](evidence/m2_seed_comparison_grid.png), [`evidence/m2_failure_examples.png`](evidence/m2_failure_examples.png), [`evidence/m2_test_vs_baselines.png`](evidence/m2_test_vs_baselines.png). Full analysis in [`EXPERIMENTS.md`](EXPERIMENTS.md).

---

## Meeting 3 — Generation from Training Photos

- **Objective:** Evaluate `img2img` (`strength` in `0.3, 0.5, 0.7, 0.9`) and `ip-adapter` (`ip_adapter_scale` in `0.3, 0.5, 0.7, 1.0`) conditioned on the 15 Egyptian Mau training images using `ddim` and the Meeting 2 prompts.
- **Pools & Runs:**
  - `img2img`: `m3-strength-0.3`, `m3-strength-0.5`, `m3-strength-0.7`, **`m3-strength-0.9`** (best `img2img`)
  - `ip-adapter`: **`m3-ip-0.3`** (best `ip-adapter`), `m3-ip-0.5`, `m3-ip-0.7`, `m3-ip-1.0`
- **Summary of Results (5 Seeds):**
  - Validation sweeps move in opposite directions that tell the same story: `img2img` rises as it moves *away* from the photos (`72.0% → 76.0% → 77.0% → 78.0%`), while `ip-adapter` drops as conditioning gets stronger (`74.0% → 73.0% → 71.0% → 71.0%`), both trailing unconditioned T2I (`m2-scheduler-ddim`, `82.0%`).
  - Test (`m3-strength-0.9`): **76.0% ± 2.8%** Mau recall, **0.8917 ± 0.0107** Macro-F1, **89.17% ± 1.06%** Accuracy (`36/150` Mau errors).
  - Test (`m3-ip-0.3`): **75.3% ± 3.0%** Mau recall, **0.8864 ± 0.0090** Macro-F1, **88.67% ± 0.90%** Accuracy (`37/150` Mau errors).
- **Evidence & Plots:** [`evidence/m3_sweeps.png`](evidence/m3_sweeps.png), [`evidence/m3_proximity_grid.png`](evidence/m3_proximity_grid.png), [`evidence/m3_test_vs_m1_m2.png`](evidence/m3_test_vs_m1_m2.png). Full analysis in [`EXPERIMENTS.md`](EXPERIMENTS.md).

---

## Meeting 4 — Editing Training Photos

- **Objective:** Evaluate cat-preserving background `inpaint` (1 scene shortcut `m4-background-one` vs 6 varied scenes `m4-backgrounds`, across the 14 valid sources) and `outpaint` scale sweep (`1.25`, `1.5`, `2.0`).
- **Summary of Results (5 Seeds):**
  - Validation: `m4-background-one` (`67.0%`, `0.8788` Macro-F1) exposes a single-background shortcut; `m4-backgrounds` reaches **`71.0%`** (`0.8779` Macro-F1); `outpaint` drops monotonically (`67.0% → 65.0% → 62.0%`).
  - Test (`m4-backgrounds`): **73.3% ± 5.3%** Mau recall, **0.8761 ± 0.0148** Macro-F1 (`40/150` errors).
  - Test (`m4-outpaint-1.25`): **66.7% ± 4.7%** Mau recall, **0.8745 ± 0.0144** Macro-F1 (`50/150` errors).
- **Evidence & Plots:** [`evidence/m4_val_comparison.png`](evidence/m4_val_comparison.png), [`evidence/m4_failure_examples.png`](evidence/m4_failure_examples.png).

---

## Final Comparison

- **Ranking Held 100% on Held-Out Test Set (5 Seeds):**
  - `m2-scheduler-ddim` (**77.3% ± 2.8%** Mau recall, **0.8951** Macro-F1, **+8.7 pp** vs `m1-oversample`, **+6.7 pp** vs `m1-augment`)
  - > `m3-strength-0.9` (**76.0% ± 2.8%**, `0.8917`)
  - > `m3-ip-0.3` (**75.3% ± 3.0%**, `0.8864`)
  - > `m4-backgrounds` (**73.3% ± 5.3%**, `0.8761`)
  - > `m1-augment` (`70.7% ± 5.5%`, `0.8789`) > `m1-oversample` (`68.7% ± 1.8%`, `0.8798`) > `m4-outpaint-1.25` (`66.7% ± 4.7%`, `0.8745`) > `m1-real` (`50.7% ± 8.0%`, `0.8576`).
- **Recommendation:** **Use** T2I synthetic data (`m2-scheduler-ddim`, ~6 min/pool on RTX 4060, 1/110 blocked) with prompt refinement to avoid Bengal/tabby rosette triggers. Full analysis in [`EXPERIMENTS.md`](EXPERIMENTS.md) and [`report.pdf`](report.pdf).
- **Evidence Plot:** [`evidence/final_test_comparison.png`](evidence/final_test_comparison.png).

---

## Commands to Reproduce

All environments and dependencies are managed via `uv`:

```bash
# 1. Run unit tests and lint
uv run pytest
uv run ruff check

# 2. Reproduce Meeting 1 baselines (5 seeds each)
uv run synth-train --name m1-real --method real
uv run synth-train --name m1-oversample --method oversample
uv run synth-train --name m1-augment-v2 --method augment --tag aug=v2
uv run synth-test --run m1-real && uv run synth-test --run m1-oversample && uv run synth-test --run m1-augment

# 3. Reproduce best Meeting 2-4 pools (see EXPERIMENTS.md for all sweep commands)
uv run synth-generate --name m2-scheduler-ddim --scheduler ddim --prompt ...
uv run synth-train --name m2-scheduler-ddim --method synthetic --pool m2-scheduler-ddim --tag prompt=varied --tag guidance=7.5 --tag steps=30 --tag scheduler=ddim --tag model=sd15
uv run synth-test --run m2-scheduler-ddim

# 4. Re-generate evidence plots, technical report, and presentation slides
uv run python generate_m1_plots.py
uv run python generate_m2_plots.py
uv run python generate_m3_plots.py
uv run python generate_m4_and_final_plots.py
uv run python generate_report.py
uv run python generate_presentation_assets.py
```
