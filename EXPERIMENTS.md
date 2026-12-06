# Experiment Log

Keep one section per meeting. Add the tables and plots you make from
`runs/*/results.json` and `test-results.json` (save the plots in `evidence/`),
link the pools' contact sheets, and explain what you see. A result that shows no
effect is still a result: say so and say why.

## Meeting 1 — Real-data baselines

- **Question:** How much do oversampling and ordinary augmentation help Egyptian
  Mau recall compared with the imbalanced data?
- **How `oversample()` works:**
  `oversample(minority_photos, budget, rng)` in [`src/synthdata/balance.py`](src/synthdata/balance.py) computes `full_repeats = budget // len(minority_photos)` (`55 // 15 = 3`, giving 45 names via `list(minority_photos) * 3`) and `remainder = budget % len(minority_photos)` (`55 % 15 = 10`). When `remainder > 0`, it appends `rng.sample(minority_photos, remainder)` (10 distinct photos drawn without replacement) so 10 photos are added 4 times and 5 photos are added 3 times (maximum count difference $\le 1$; combined with the 15 original training entries in `train.py`, each photo appears 4 or 5 times per epoch). Finally, `rng.shuffle(chosen)` randomizes the order reproducibly from `rng`. *(Note: an early duplicate run directory `runs/baseline-real`, identical to `runs/m1-real`, was removed so only `m1-real` represents `--method real`.)*
- **How `augment()` works, how it interacts with `train.py`, and the augmentation change tested:**
  In [`src/synthdata/train.py`](src/synthdata/train.py), **every** training image across all methods (`real`, `oversample`, `augment`, `synthetic`) already passes through `TRAIN_TRANSFORM`: `RandomResizedCrop(224, scale=(0.75, 1.0))`, `RandomHorizontalFlip()`, `ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15)`, `ToTensor()`, and ImageNet normalization. When `--method augment` is selected, `train.added_examples()` chooses the 55 added minority copies via `even_order(minority, budget, rng)` (tagged `kind="augment"`, leaving the original 15 minority photos as `kind="real"`) and applies `balance.augment(image.copy())` **before** `TRAIN_TRANSFORM` on every epoch:
  - **Initial augmentation (`m1-augment`, v1):** Applied `RandomRotation(degrees=15)`, `RandomPerspective(distortion_scale=0.2, p=0.5)`, and `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)` before `TRAIN_TRANSFORM`. Because `TRAIN_TRANSFORM` already jitters brightness/contrast/saturation, v1 stacked a second color jitter (including `hue=0.05`, which shifts silver/bronze coat tones) and introduced solid black border corners (`fill=0`) from rotation and perspective warps.
  - **Modified augmentation (`m1-augment-v2`, current [`src/synthdata/balance.py`](src/synthdata/balance.py)):** Changed `AUGMENT_TRANSFORMS` once to drop the stacked hue/color jitter and black corners, replacing v1 with:
    - `transforms.RandomAffine(degrees=20, translate=(0.08, 0.08), scale=(0.85, 1.15), shear=8, fill=128)`: wider tilt, shift, zoom, and shear using neutral mid-grey border fill (`128`) while preserving PIL image dimensions.
    - `transforms.RandomAutocontrast(p=0.3)` and `transforms.RandomAdjustSharpness(sharpness_factor=1.8, p=0.3)`: simulate lighting contrast and camera-sensor sharpness differences without shifting coat hue.
    - `transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 0.8))], p=0.25)`: simulates mild out-of-focus candid shots.
- **Commands:**
  ```bash
  # Training baselines on 5 seeds (0-4); spread reported below is sample standard deviation (SD)
  uv run synth-train --name m1-real --method real
  uv run synth-train --name m1-oversample --method oversample
  uv run synth-train --name m1-augment --method augment          # v1 augmentation
  uv run synth-train --name m1-augment-v2 --method augment --tag aug=v2  # modified augmentation (current balance.py)

  # Evaluating the three initial baselines on the test set
  uv run synth-test --run m1-real
  uv run synth-test --run m1-oversample
  uv run synth-test --run m1-augment
  ```
- **Results on validation (Mean ± Sample Standard Deviation across 5 seeds):**

  | Baseline Run | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | **Mean ± SD** |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
  | **`m1-real` Mau Recall** | 0.450 | 0.500 | 0.450 | 0.400 | 0.600 | **0.480 ± 0.076 (48.0%)** |
  | **`m1-oversample` Mau Recall** | 0.650 | 0.600 | 0.650 | 0.750 | 0.700 | **0.670 ± 0.057 (67.0%)** |
  | **`m1-augment` (v1) Mau Recall** | 0.700 | 0.600 | 0.650 | 0.750 | 0.750 | **0.690 ± 0.065 (69.0%)** |
  | **`m1-augment-v2` Mau Recall** | 0.700 | 0.700 | 0.700 | 0.750 | 0.750 | **0.720 ± 0.027 (72.0%)** |
  | **`m1-real` Macro-F1** | 0.8671 | 0.8570 | 0.8554 | 0.8403 | 0.8715 | **0.8583 ± 0.0121** |
  | **`m1-oversample` Macro-F1** | 0.8851 | 0.8724 | 0.8911 | 0.8994 | 0.9044 | **0.8905 ± 0.0126** |
  | **`m1-augment` (v1) Macro-F1** | 0.9038 | 0.8721 | 0.8791 | 0.8992 | 0.9054 | **0.8919 ± 0.0153** |
  | **`m1-augment-v2` Macro-F1** | 0.8863 | 0.8926 | 0.8930 | 0.9056 | 0.8991 | **0.8953 ± 0.0073** |
  | **`m1-real` Accuracy** | 0.8750 | 0.8625 | 0.8625 | 0.8500 | 0.8750 | **0.8650 ± 0.0105** |
  | **`m1-oversample` Accuracy** | 0.8875 | 0.8750 | 0.8938 | 0.9000 | 0.9062 | **0.8925 ± 0.0120** |
  | **`m1-augment` (v1) Accuracy** | 0.9062 | 0.8750 | 0.8812 | 0.9000 | 0.9062 | **0.8938 ± 0.0147** |
  | **`m1-augment-v2` Accuracy** | 0.8875 | 0.8938 | 0.8938 | 0.9062 | 0.9000 | **0.8962 ± 0.0071** |

  ![Meeting 1 Mau Recall](evidence/m1_mau_recall.png)
  ![Meeting 1 Macro-F1](evidence/m1_macro_f1.png)

- **What I see:**
  1. **Oversampling Provides a Clear Initial Lift Over Imbalance:**
     - In `m1-real`, the minority class has only 15 training examples against 70 for each other breed. The model heavily penalizes predicting Egyptian Mau, resulting in a poor validation recall of 48.0% ± 7.6% SD (and 50.7% ± 8.0% SD on test).
     - Repeating minority examples (`m1-oversample`) brings the effective sample count up to 70 and increases validation recall to 67.0% ± 5.7% SD (+19.0 pp) and test recall to 68.7% ± 1.8% SD (+18.0 pp).
  2. **Why `m1-augment` (v1) Added Little Over Oversampling, and Effect of Changing to `m1-augment-v2`:**
     - Comparing `m1-augment` (v1) against `m1-oversample`:
       - Validation Mau recall: 69.0% vs 67.0% (a small difference of +2.0 pp, well within the across-seed standard deviation of $\pm 5.7\%$ and $\pm 6.5\%$).
       - Test Mau recall: 70.7% vs 68.7% (+2.0 pp, or 3 fewer errors out of 150 test instances across 5 seeds), with virtually identical Test Macro-F1 (0.8789 vs 0.8798) and Accuracy (0.8800 vs 0.8808).
     - **Why did v1 barely improve over `m1-oversample`?** Because `train.TRAIN_TRANSFORM` *already* applies `RandomResizedCrop(224, scale=(0.75, 1.0))`, `RandomHorizontalFlip()`, and `ColorJitter(0.15, 0.15, 0.15)` to `m1-oversample` every epoch. Adding v1's `ColorJitter(..., hue=0.05)` stacked a second color perturbation that slightly blurred silver/bronze coat boundaries, while `RandomRotation(15)` and `RandomPerspective(0.2)` introduced black corner triangles.
     - **Effect of changing `augment()` to `m1-augment-v2`:** Removing the stacked hue/color jitter and black corners in favor of neutral-filled `RandomAffine` (`degrees=20`, `translate=0.08`, `scale=0.85–1.15`, `shear=8`, `fill=128`) plus contrast/sharpness/blur perturbations lifted validation Egyptian Mau recall to **72.0% ± 2.7% SD** (+3.0 pp over `m1-augment`, +5.0 pp over `m1-oversample`), halved the seed-to-seed standard deviation (`2.7%` vs `6.5%`), and improved validation Macro-F1 to **0.8953 ± 0.0073**. Even so, classical pixel/affine transforms remain capped around ~72% validation recall because every epoch still warps the exact same 15 underlying cats and backgrounds—no new feline postures, 3D head angles, or novel scenes are created. *(Because `m1-augment` had already been evaluated on the held-out test set in the initial baseline pass, `m1-augment-v2` is kept strictly validation-only to avoid testing multiple augmentation variants on the test split.)*
  3. **Error Analysis on the Test Photos:**
     - In `m1-real`, Egyptian Mau was misclassified 74 times (out of 150 evaluations): 45 as Bengal, 25 as Russian Blue, 4 as Abyssinian.
     - In `m1-oversample`, errors dropped to 47: 20 as Russian Blue, 20 as Bengal, 6 as Abyssinian, 1 as Siamese.
     - In `m1-augment`, errors were 44: 20 as Bengal, 16 as Russian Blue, 7 as Abyssinian, 1 as Siamese.
     - Both oversampling and augmentation hit a performance ceiling of ~69–71% recall because the model cannot distinguish ambiguous Egyptian Mau features from Bengal (spotted) and Russian Blue (silver/grey) without seeing genuinely new visual instances.

- **Test results of the three baselines:**

  | Baseline Run | Egyptian Mau Recall (Mean ± SD) | Macro-F1 across 8 Breeds (Mean ± SD) | Overall Accuracy (Mean ± SD) |
  | :--- | :---: | :---: | :---: |
  | **`m1-real`** | 0.507 ± 0.080 (50.7%) | 0.8576 ± 0.0094 (85.76%) | 0.8633 ± 0.0080 (86.33%) |
  | **`m1-oversample`** | 0.687 ± 0.018 (68.7%) | 0.8798 ± 0.0099 (87.98%) | 0.8808 ± 0.0100 (88.08%) |
  | **`m1-augment`** | 0.707 ± 0.055 (70.7%) | 0.8789 ± 0.0122 (87.89%) | 0.8800 ± 0.0116 (88.00%) |

  ![Per-Breed Test Recall](evidence/m1_per_breed_test_recall.png)
  ![Test Error Breakdown](evidence/m1_mau_misclassifications.png)

## Meeting 2 — Text-to-image generation

- **Question:** How do text-to-image generation settings (prompt complexity, classifier-free guidance, denoising steps, and sampling scheduler) affect synthetic Egyptian Mau image quality and downstream classifier recall compared with the Meeting 1 real-data baselines?
- **Setting changed in each pool (one at a time):**
  All Meeting 2 pools share `sd15`, `size=512`, `seed=1000`, `count=110`, and the default negative prompt, varying **one** parameter relative to **`m2-base`**:
  - **`m2-base`** (base pool): 4 varied descriptive prompts (`silver Egyptian Mau ... wooden floor`, `bronze spotted ... garden`, `silver tabby ... sofa`, `spotted grey ... windowsill`), `guidance=7.5`, `steps=30`, `scheduler=dpm` (`110/110` usable).
  - **Prompt axis:** [`pool-mau-basic`](pools/pool-mau-basic/pool.json) (trained in `runs/exp-synthetic-basic`, evaluated strictly on validation `results.json`; premature pre-Meeting-2 test files were removed so only the validation-chosen Meeting 2 pool is tested) uses 1 simple prompt (`"a photo of an Egyptian Mau cat"`) with all other settings identical to `m2-base` (`110/110` usable).
  - **Guidance axis:** `m2-guidance-2` (`--guidance 2`, `110/110` usable) and `m2-guidance-15` (`--guidance 15`, `110/110` usable).
  - **Steps axis:** `m2-steps-5` (`--steps 5`, `110/110` usable) and `m2-steps-10` (`--steps 10`, `110/110` usable).
  - **Scheduler axis:** `m2-scheduler-euler` (`--scheduler euler`, `110/110` usable) and `m2-scheduler-ddim` (`--scheduler ddim`, `109/110` usable; `m2-scheduler-ddim-0072` flagged `safety_blocked`).
- **Commands:**
  ```bash
  # Base pool (4 varied prompts, sd15 defaults: guidance=7.5, steps=30, scheduler=dpm)
  uv run synth-generate --name m2-base \
    --prompt "a candid photograph of a silver Egyptian Mau cat with small dark spots and green eyes sitting on a wooden floor indoors, natural window light" \
    --prompt "a photo of a bronze spotted Egyptian Mau cat standing on grass in a sunlit garden, full body" \
    --prompt "a portrait photograph of a silver tabby Egyptian Mau cat with gooseberry green eyes resting on a sofa, shallow depth of field" \
    --prompt "a realistic photo of an Egyptian Mau cat with a spotted grey coat lounging on a windowsill, soft daylight"
  uv run synth-train --name m2-base --method synthetic --pool m2-base \
    --tag prompt=varied --tag guidance=7.5 --tag steps=30 --tag scheduler=dpm --tag model=sd15

  # Single-setting ablations (same 4 prompts, changing one flag at a time)
  uv run synth-generate --name m2-steps-5 --steps 5 --prompt ...
  uv run synth-train --name m2-steps-5 --method synthetic --pool m2-steps-5 --tag prompt=varied --tag guidance=7.5 --tag steps=5 --tag scheduler=dpm --tag model=sd15

  uv run synth-generate --name m2-steps-10 --steps 10 --prompt ...
  uv run synth-train --name m2-steps-10 --method synthetic --pool m2-steps-10 --tag prompt=varied --tag guidance=7.5 --tag steps=10 --tag scheduler=dpm --tag model=sd15

  uv run synth-generate --name m2-guidance-2 --guidance 2 --prompt ...
  uv run synth-train --name m2-guidance-2 --method synthetic --pool m2-guidance-2 --tag prompt=varied --tag guidance=2 --tag steps=30 --tag scheduler=dpm --tag model=sd15

  uv run synth-generate --name m2-guidance-15 --guidance 15 --prompt ...
  uv run synth-train --name m2-guidance-15 --method synthetic --pool m2-guidance-15 --tag prompt=varied --tag guidance=15 --tag steps=30 --tag scheduler=dpm --tag model=sd15

  uv run synth-generate --name m2-scheduler-euler --scheduler euler --prompt ...
  uv run synth-train --name m2-scheduler-euler --method synthetic --pool m2-scheduler-euler --tag prompt=varied --tag guidance=7.5 --tag steps=30 --tag scheduler=euler --tag model=sd15

  uv run synth-generate --name m2-scheduler-ddim --scheduler ddim --prompt ...
  uv run synth-train --name m2-scheduler-ddim --method synthetic --pool m2-scheduler-ddim --tag prompt=varied --tag guidance=7.5 --tag steps=30 --tag scheduler=ddim --tag model=sd15

  # Test chosen pool
  uv run synth-test --run m2-scheduler-ddim
  ```
- **Contact sheets:**
  - [`pools/m2-base/contact-sheet.jpg`](pools/m2-base/contact-sheet.jpg) | [`pools/pool-mau-basic/contact-sheet.jpg`](pools/pool-mau-basic/contact-sheet.jpg)
  - [`pools/m2-steps-5/contact-sheet.jpg`](pools/m2-steps-5/contact-sheet.jpg) | [`pools/m2-steps-10/contact-sheet.jpg`](pools/m2-steps-10/contact-sheet.jpg)
  - [`pools/m2-guidance-2/contact-sheet.jpg`](pools/m2-guidance-2/contact-sheet.jpg) | [`pools/m2-guidance-15/contact-sheet.jpg`](pools/m2-guidance-15/contact-sheet.jpg)
  - [`pools/m2-scheduler-euler/contact-sheet.jpg`](pools/m2-scheduler-euler/contact-sheet.jpg) | [`pools/m2-scheduler-ddim/contact-sheet.jpg`](pools/m2-scheduler-ddim/contact-sheet.jpg)

  ![Same Seed Across Settings](evidence/m2_seed_comparison_grid.png)
  ![Observed Failure Modes](evidence/m2_failure_examples.png)

  **Failure types observed across the contact sheets:**
  1. **Wrong breed / Bengal rosettes:** The `"bronze spotted ... garden"` prompt repeatedly pushed SD 1.5 toward large Bengal/Serval rosettes and elongated torsos (e.g., `m2-base-0001`, `#13`, `#17`, `#21`).
  2. **Wrong coat pattern (mackerel/zebra stripes):** Including `"silver tabby"` in the sofa prompt caused striped tabby/zebra coats instead of small Egyptian Mau spots (e.g., `m2-base-0018`, `#2`).
  3. **Impossible / collapsed anatomy & color artifacts (low steps):** At `steps=5`, images are under-denoised with melted/headless bodies (`m2-steps-5-0015`, `#6`, `#18`), pinched necks (`#21`), neon purple/green color artifacts and extra tails (`m2-steps-5-0017`). At `steps=10`, compositions converge toward `m2-base` with softer fur/spot edges (`#8`, `#20`).
  4. **Breed drift & facial collapse (low guidance):** At `guidance=2`, backgrounds look candid and natural, but loose prompt adherence produces non-Mau breeds—fluffy brown longhair with collapsed face (`m2-guidance-2-0016`), ginger back (`#11`), mackerel tabby (`#18`)—and merged limbs (`#4`, `#6`, `#19`).
  5. **Over-saturation & prompt literalism (high guidance):** At `guidance=15`, colors and spots become hyper-contrasty and CGI-like (`#1`, `#10`, `#14`), and `"Egyptian"` literally triggers a Giza pyramid outside the window (`m2-guidance-15-0003`).
  6. **Scheduler local artifacts & safety blocks:** `m2-scheduler-ddim` mirrors `m2-base` globally, with occasional merged hindquarters/extra tail (`m2-scheduler-ddim-0017`) and 1 black safety-blocked attempt (`m2-scheduler-ddim-0072`, seed 1072), which the manifest logs as `safety_blocked` and `pools.usable()` skips cleanly.
  7. **Repeated poses & extreme crops:** Across pools, `"sofa"` prompts produce tight eye/nose close-ups (`#10`, `#14`, `#22`) and `"windowsill"` prompts repeat similar window-frame silhouettes (`#7`, `#15`, `#19`).

- **Results on validation:**

  | Run | Changed Setting | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | **Mau Recall (Mean ± SD)** | **Macro-F1 (Mean ± SD)** | **Accuracy** |
  | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `m1-real` | Imbalanced baseline | 0.450 | 0.500 | 0.450 | 0.400 | 0.600 | 0.480 ± 0.076 | 0.8583 ± 0.0121 | 0.8650 |
  | `m1-oversample` | Real oversampling | 0.650 | 0.600 | 0.650 | 0.750 | 0.700 | 0.670 ± 0.057 | 0.8905 ± 0.0126 | 0.8925 |
  | `m1-augment` | Real augmentation | 0.700 | 0.600 | 0.650 | 0.750 | 0.750 | 0.690 ± 0.065 | 0.8919 ± 0.0153 | 0.8938 |
  | `exp-synthetic-basic` | `prompt=basic` (1 prompt) | 0.800 | 0.750 | 0.750 | 0.850 | 0.800 | 0.790 ± 0.042 | 0.9060 ± 0.0116 | 0.9062 |
  | **`m2-base`** | Base (4 varied prompts) | 0.700 | 0.750 | 0.800 | 0.850 | 0.800 | 0.780 ± 0.057 | 0.9032 ± 0.0094 | 0.9038 |
  | `m2-steps-5` | `steps=5` | 0.750 | 0.750 | 0.800 | 0.850 | 0.800 | 0.790 ± 0.042 | 0.9018 ± 0.0069 | 0.9025 |
  | `m2-steps-10` | `steps=10` | 0.700 | 0.750 | 0.800 | 0.850 | 0.800 | 0.780 ± 0.057 | 0.9008 ± 0.0074 | 0.9012 |
  | `m2-guidance-2` | `guidance=2` | 0.800 | 0.800 | 0.800 | 0.850 | 0.850 | **0.820 ± 0.027** | 0.9007 ± 0.0080 | 0.9012 |
  | `m2-guidance-15` | `guidance=15` | 0.700 | 0.750 | 0.750 | 0.800 | 0.750 | 0.750 ± 0.035 | 0.8968 ± 0.0057 | 0.8975 |
  | `m2-scheduler-euler` | `scheduler=euler` | 0.700 | 0.750 | 0.800 | 0.850 | 0.800 | 0.780 ± 0.057 | 0.9020 ± 0.0072 | 0.9025 |
  | **`m2-scheduler-ddim`** | **`scheduler=ddim` (Chosen)** | 0.850 | 0.750 | 0.800 | 0.900 | 0.800 | **0.820 ± 0.057** | **0.9083 ± 0.0095** | **0.9088** |

  ![Validation Overview](evidence/m2_all_pools_val.png)
  ![Single-Setting Sweeps](evidence/m2_sweeps.png)

- **What I see:**
  1. **Every synthetic T2I pool beats all Meeting 1 real-data baselines:** Even the weakest T2I run (`m2-guidance-15` at 75.0%) outperforms `m1-augment` (69.0%) by +6.0 pp on validation Mau recall, confirming that genuinely novel synthetic poses, viewpoints, and backgrounds overcome the 15-photo diversity bottleneck.
  2. **Visual plausibility $\neq$ classifier usefulness (Guidance & Steps surprises):**
     - **Guidance sweep (`2` → `7.5` → `15`)** shows a strict monotonic drop in Egyptian Mau recall: `82.0%` → `78.0%` → `75.0%`. High CFG (`15`) looks crisper to a human observer, yet exaggerates hyper-saturated Bengal-like rosettes and synthetic textures that pull the training distribution away from real Oxford-IIIT Pet photos. Conversely, `guidance=2` looks messy and anatomically broken on the contact sheet, yet preserves natural, un-exaggerated lighting and fur textures that boost Mau recall to `82.0%`—at the hidden cost of dragging **Bengal** validation recall down to `77.0%` (vs `83.0%` in `m2-base`) because loose non-Mau coats blur the Mau–Bengal boundary.
     - **Steps sweep (`5` → `10` → `30`)** is surprisingly flat (`79.0%` → `78.0%` → `78.0%`; Macro-F1 `0.9018` → `0.9008` → `0.9032`). Even severely under-denoised 5-step images still give EfficientNet-B0 useful coarse spotted-cat color/texture statistics, though Macro-F1 peaks at 30 steps.
  3. **Prompt complexity (`simple` vs `4 varied`):** `exp-synthetic-basic` (`pool-mau-basic`, 1 simple prompt) slightly edges out `m2-base` (`79.0%` vs `78.0%` recall; `0.9060` vs `0.9032` Macro-F1). Writing `"bronze spotted"` and `"silver tabby"` in `m2-base` inadvertently injected Bengal rosettes and striped tabbies that diluted breed specificity.
  4. **Scheduler (`dpm` vs `euler` vs `ddim`):** `euler` produces identical per-seed Mau recall to `dpm` (`78.0%`), whereas **`ddim`** reaches **`82.0%` Mau recall** while keeping **Bengal recall at `82.0%`** and achieving the **highest Macro-F1 (`0.9083`) and Accuracy (`90.88%`)** of all 11 runs.

- **Pool I take forward, and why:**
  I take **`m2-scheduler-ddim`** forward. Both `m2-scheduler-ddim` and `m2-guidance-2` tie for the highest validation Egyptian Mau recall (`82.0%`, +13.0 pp over `m1-augment`). However, looking beyond Mau recall alone:
  - `m2-guidance-2` achieves `82.0%` Mau recall by over-predicting Egyptian Mau on visually similar spotted cats, dropping validation **Bengal recall to `77.0%`** (`-6.0 pp` vs `m2-base`) and Macro-F1 to `0.9007`, consistent with its heavy breed drift on the contact sheet (`#11`, `#16`, `#18`).
  - `m2-scheduler-ddim` achieves **`82.0%` Mau recall** *without* sacrificing majority breeds (Bengal `82.0%`, Birman `91.0%`, Bombay `99.0%`, Russian Blue `100.0%`), yielding the best overall **Macro-F1 (`0.9083 ± 0.0095`)** and **Accuracy (`90.88%`)**, while keeping mostly coherent feline anatomy and spotted coats on its contact sheet.

- **Its test result, compared with the baselines:**

  | Run | Test Mau Recall (Mean ± SD) | Test Macro-F1 (Mean ± SD) | Test Accuracy (Mean ± SD) | Total Mau Errors / 150 | Error Breakdown |
  | :--- | :---: | :---: | :---: | :---: | :--- |
  | `m1-real` | 0.507 ± 0.080 (50.7%) | 0.8576 ± 0.0094 | 86.33% ± 0.80% | 74 | Bengal 45, Russian Blue 25, Abyssinian 4 |
  | `m1-oversample` | 0.687 ± 0.018 (68.7%) | 0.8798 ± 0.0099 | 88.08% ± 1.00% | 47 | Bengal 20, Russian Blue 20, Abyssinian 6, Siamese 1 |
  | `m1-augment` | 0.707 ± 0.055 (70.7%) | 0.8789 ± 0.0122 | 88.00% ± 1.16% | 44 | Bengal 20, Russian Blue 16, Abyssinian 7, Siamese 1 |
  | **`m2-scheduler-ddim`** | **0.773 ± 0.028 (77.3%)** | **0.8951 ± 0.0102** | **89.50% ± 0.99%** | **34** | **Bengal 21, Russian Blue 8, Abyssinian 5, Siamese 0** |

  *(Per-seed test Mau recall for `m2-scheduler-ddim`: `0.800, 0.767, 0.767, 0.800, 0.733`; per-seed Macro-F1: `0.900, 0.891, 0.900, 0.905, 0.879`.)*

  ![Meeting 2 Test vs Baselines](evidence/m2_test_vs_baselines.png)

  On the held-out test set, `m2-scheduler-ddim` improves Egyptian Mau recall by **+6.7 pp** over `m1-augment` (`77.3%` vs `70.7%`), **+8.7 pp** over `m1-oversample` (`68.7%`), and **+26.7 pp** over `m1-real` (`50.7%`), with half the seed-to-seed variance of `m1-augment` (`±2.8%` vs `±5.5%`) and higher overall Macro-F1 (`0.8951` vs `0.8789`). Notably, misclassifications as **Russian Blue** drop in half (`16 → 8`), while misclassifications as **Bengal** remain unchanged (`20 → 21`)—confirming that silver-coat prompts helped separate Mau from Russian Blue, whereas Bengal-like rosettes from the `"bronze spotted"` prompt left the Mau–Bengal boundary unresolved (motivating photo-conditioned generation in Meeting 3).

## Meeting 3 — Generation from training photos

- **Question:** How close to the real photos should the synthetic images be?
- **img2img strength values and IP-Adapter scale values tried:**
  All Meeting 3 pools use the 15 Egyptian Mau training photos in turn (`7` or `8` images per source across 110 attempts, `seed=1000`), paired with the `ddim` scheduler and the same 4 varied prompts carried forward from `m2-scheduler-ddim`:
  - **`img2img` sweep (`--mode img2img --scheduler ddim`):**
    - `m3-strength-0.3`: `strength=0.3`, `effective_steps=9` (`110/110` usable)
    - `m3-strength-0.5`: `strength=0.5`, `effective_steps=15` (`110/110` usable)
    - `m3-strength-0.7`: `strength=0.7`, `effective_steps=21` (`110/110` usable)
    - `m3-strength-0.9`: `strength=0.9`, `effective_steps=27` (`110/110` usable)
  - **`ip-adapter` sweep (`--mode ip-adapter --scheduler ddim`):**
    - `m3-ip-0.3`: `ip_adapter_scale=0.3`, `effective_steps=30` (`110/110` usable)
    - `m3-ip-0.5`: `ip_adapter_scale=0.5`, `effective_steps=30` (`110/110` usable)
    - `m3-ip-0.7`: `ip_adapter_scale=0.7`, `effective_steps=30` (`110/110` usable)
    - `m3-ip-1.0`: `ip_adapter_scale=1.0`, `effective_steps=30` (`107/110` usable; `m3-ip-1.0-0044`, `0083`, `0089` flagged `safety_blocked`)
- **Commands:**
  ```bash
  # img2img sweep (strength in 0.3, 0.5, 0.7, 0.9; same 4 prompts and --scheduler ddim)
  uv run synth-generate --name m3-strength-0.3 --mode img2img --strength 0.3 --scheduler ddim --prompt ...
  uv run synth-train --name m3-strength-0.3 --method synthetic --pool m3-strength-0.3 --tag mode=img2img --tag strength=0.3 --tag scheduler=ddim --tag prompt=varied

  uv run synth-generate --name m3-strength-0.5 --mode img2img --strength 0.5 --scheduler ddim --prompt ...
  uv run synth-train --name m3-strength-0.5 --method synthetic --pool m3-strength-0.5 --tag mode=img2img --tag strength=0.5 --tag scheduler=ddim --tag prompt=varied

  uv run synth-generate --name m3-strength-0.7 --mode img2img --strength 0.7 --scheduler ddim --prompt ...
  uv run synth-train --name m3-strength-0.7 --method synthetic --pool m3-strength-0.7 --tag mode=img2img --tag strength=0.7 --tag scheduler=ddim --tag prompt=varied

  uv run synth-generate --name m3-strength-0.9 --mode img2img --strength 0.9 --scheduler ddim --prompt ...
  uv run synth-train --name m3-strength-0.9 --method synthetic --pool m3-strength-0.9 --tag mode=img2img --tag strength=0.9 --tag scheduler=ddim --tag prompt=varied

  # IP-Adapter sweep (scale in 0.3, 0.5, 0.7, 1.0; same 4 prompts and --scheduler ddim)
  uv run synth-generate --name m3-ip-0.3 --mode ip-adapter --ip-adapter-scale 0.3 --scheduler ddim --prompt ...
  uv run synth-train --name m3-ip-0.3 --method synthetic --pool m3-ip-0.3 --tag mode=ip-adapter --tag ip_adapter_scale=0.3 --tag scheduler=ddim --tag prompt=varied

  uv run synth-generate --name m3-ip-0.5 --mode ip-adapter --ip-adapter-scale 0.5 --scheduler ddim --prompt ...
  uv run synth-train --name m3-ip-0.5 --method synthetic --pool m3-ip-0.5 --tag mode=ip-adapter --tag ip_adapter_scale=0.5 --tag scheduler=ddim --tag prompt=varied

  uv run synth-generate --name m3-ip-0.7 --mode ip-adapter --ip-adapter-scale 0.7 --scheduler ddim --prompt ...
  uv run synth-train --name m3-ip-0.7 --method synthetic --pool m3-ip-0.7 --tag mode=ip-adapter --tag ip_adapter_scale=0.7 --tag scheduler=ddim --tag prompt=varied

  uv run synth-generate --name m3-ip-1.0 --mode ip-adapter --ip-adapter-scale 1.0 --scheduler ddim --prompt ...
  uv run synth-train --name m3-ip-1.0 --method synthetic --pool m3-ip-1.0 --tag mode=ip-adapter --tag ip_adapter_scale=1.0 --tag scheduler=ddim --tag prompt=varied

  # Test best run of each mode
  uv run synth-test --run m3-strength-0.9
  uv run synth-test --run m3-ip-0.3
  ```
- **Contact sheets:**
  - `img2img`: [`pools/m3-strength-0.3/contact-sheet.jpg`](pools/m3-strength-0.3/contact-sheet.jpg) | [`pools/m3-strength-0.5/contact-sheet.jpg`](pools/m3-strength-0.5/contact-sheet.jpg) | [`pools/m3-strength-0.7/contact-sheet.jpg`](pools/m3-strength-0.7/contact-sheet.jpg) | [`pools/m3-strength-0.9/contact-sheet.jpg`](pools/m3-strength-0.9/contact-sheet.jpg)
  - `ip-adapter`: [`pools/m3-ip-0.3/contact-sheet.jpg`](pools/m3-ip-0.3/contact-sheet.jpg) | [`pools/m3-ip-0.5/contact-sheet.jpg`](pools/m3-ip-0.5/contact-sheet.jpg) | [`pools/m3-ip-0.7/contact-sheet.jpg`](pools/m3-ip-0.7/contact-sheet.jpg) | [`pools/m3-ip-1.0/contact-sheet.jpg`](pools/m3-ip-1.0/contact-sheet.jpg)

  ![Closeness to Training Photos](evidence/m3_proximity_grid.png)

- **Results on validation:**

  | Run | Mode / Setting | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | **Mau Recall (Mean ± SD)** | **Macro-F1 (Mean ± SD)** | **Accuracy** |
  | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `m1-real` | Imbalanced baseline | 0.450 | 0.500 | 0.450 | 0.400 | 0.600 | 0.480 ± 0.076 | 0.8583 ± 0.0121 | 0.8650 |
  | `m1-augment` | Real augmentation | 0.700 | 0.600 | 0.650 | 0.750 | 0.750 | 0.690 ± 0.065 | 0.8919 ± 0.0153 | 0.8938 |
  | `m2-scheduler-ddim` | M2 T2I (`ddim`) | 0.850 | 0.750 | 0.800 | 0.900 | 0.800 | **0.820 ± 0.057** | **0.9083 ± 0.0095** | **0.9088** |
  | `m3-strength-0.3` | `img2img` (`strength=0.3`) | 0.750 | 0.650 | 0.700 | 0.750 | 0.750 | 0.720 ± 0.045 | 0.8927 ± 0.0104 | 0.8938 |
  | `m3-strength-0.5` | `img2img` (`strength=0.5`) | 0.850 | 0.650 | 0.700 | 0.800 | 0.800 | 0.760 ± 0.082 | 0.8980 ± 0.0143 | 0.8988 |
  | `m3-strength-0.7` | `img2img` (`strength=0.7`) | 0.800 | 0.750 | 0.700 | 0.800 | 0.800 | 0.770 ± 0.045 | **0.9032 ± 0.0123** | **0.9038** |
  | **`m3-strength-0.9`** | **`img2img` (`strength=0.9`, Best img2img)** | 0.800 | 0.750 | 0.700 | 0.900 | 0.750 | **0.780 ± 0.076** | 0.9005 ± 0.0117 | 0.9012 |
  | **`m3-ip-0.3`** | **`ip-adapter` (`scale=0.3`, Best IP-Adapter)** | 0.750 | 0.700 | 0.700 | 0.850 | 0.700 | **0.740 ± 0.065** | **0.8977 ± 0.0081** | **0.8988** |
  | `m3-ip-0.5` | `ip-adapter` (`scale=0.5`) | 0.800 | 0.650 | 0.650 | 0.800 | 0.750 | 0.730 ± 0.076 | 0.8977 ± 0.0119 | 0.8988 |
  | `m3-ip-0.7` | `ip-adapter` (`scale=0.7`) | 0.700 | 0.650 | 0.650 | 0.800 | 0.750 | 0.710 ± 0.065 | 0.8926 ± 0.0112 | 0.8937 |
  | `m3-ip-1.0` | `ip-adapter` (`scale=1.0`) | 0.700 | 0.650 | 0.650 | 0.800 | 0.750 | 0.710 ± 0.065 | 0.8965 ± 0.0116 | 0.8975 |

  ![Meeting 3 Sweeps](evidence/m3_sweeps.png)

- **What I see (how close to the real photos synthetic images should be):**
  Across both sweeps, **images that stay close to the 15 training photos help far less than images that synthesize genuinely new poses and backgrounds**. In `img2img`, low strength (`0.3`, `0.5`) produces near-copies that preserve the exact camera framing, plain studio backdrops, and even non-breed artifacts like the photographer's signature (`m3-strength-0.3-0005`, `m3-strength-0.5-0005` copying `©Chanan`, and `#2`/`#17` copying `Helms`), yielding only `72.0%`–`76.0%` validation Mau recall—barely above `m1-augment` (`69.0%`). Raising `strength` to `0.7`–`0.9` overwrites the source backgrounds and signatures (occasionally fighting the source pose, e.g. the detached tail in `m3-strength-0.7-0016` or floating tail in `m3-strength-0.7-0007`), climbing monotonically to `77.0%` (`strength=0.7`, highest `img2img` Macro-F1 `0.9032`) and `78.0%` (`strength=0.9`), still trailing unconditioned Meeting 2 T2I (`82.0%`). In `ip-adapter`, the opposite direction confirms the exact same principle: light conditioning (`scale=0.3`, `m3-ip-0.3-0019`) generates fresh windowsill/room/garden scenes and poses while keeping silver-spotted coats (`74.0%`), whereas increasing scale to `0.7`–`1.0` (`m3-ip-1.0-0019`) collapses generations back into repetitive upright studio profiles on flat backdrops (`#4`, `#5`, `#7`, `#8`, `#9`, `#11`, `#19`, `#20`, `#23`) and drops recall down to `71.0%` (plus 3 `safety_blocked` attempts at `scale=1.0`). Thus, anchoring too closely to 15 training photos—whether in pixel space (`img2img` low strength) or CLIP reference space (`ip-adapter` high scale)—starves the classifier of the pose and scene diversity it actually needs.

- **Best run of each mode, and its test result:**
  Selected on validation: **`m3-strength-0.9`** (best `img2img` Mau recall `78.0%`, with `m3-strength-0.7` a close runner-up at `77.0%` / `0.9032` Macro-F1) and **`m3-ip-0.3`** (best `ip-adapter` Mau recall `74.0%` and Macro-F1 `0.8977`).

  | Run | Test Mau Recall (Mean ± SD) | Test Macro-F1 (Mean ± SD) | Test Accuracy (Mean ± SD) | Total Mau Errors / 150 | Error Breakdown |
  | :--- | :---: | :---: | :---: | :---: | :--- |
  | `m1-real` | 0.507 ± 0.080 (50.7%) | 0.8576 ± 0.0094 | 86.33% ± 0.80% | 74 | Bengal 45, Russian Blue 25, Abyssinian 4 |
  | `m1-oversample` | 0.687 ± 0.018 (68.7%) | 0.8798 ± 0.0099 | 88.08% ± 1.00% | 47 | Bengal 20, Russian Blue 20, Abyssinian 6, Siamese 1 |
  | `m1-augment` | 0.707 ± 0.055 (70.7%) | 0.8789 ± 0.0122 | 88.00% ± 1.16% | 44 | Bengal 20, Russian Blue 16, Abyssinian 7, Siamese 1 |
  | `m2-scheduler-ddim` | **0.773 ± 0.028 (77.3%)** | **0.8951 ± 0.0102** | **89.50% ± 0.99%** | **34** | Bengal 21, Russian Blue 8, Abyssinian 5, Siamese 0 |
  | **`m3-strength-0.9`** | 0.760 ± 0.028 (76.0%) | 0.8917 ± 0.0107 | 89.17% ± 1.06% | 36 | Bengal 19, Russian Blue 10, Abyssinian 7, Siamese 0 |
  | **`m3-ip-0.3`** | 0.753 ± 0.030 (75.3%) | 0.8864 ± 0.0090 | 88.67% ± 0.90% | 37 | Bengal 19, Russian Blue 11, Abyssinian 6, Siamese 1 |

  *(Per-seed test Mau recall: `m3-strength-0.9` = `0.800, 0.733, 0.767, 0.733, 0.767`; `m3-ip-0.3` = `0.800, 0.767, 0.733, 0.733, 0.733`.)*

  ![Meeting 3 Test Evaluation](evidence/m3_test_vs_m1_m2.png)

  Both photo-conditioned runs beat all Meeting 1 baselines on test (+4.7 to +5.3 pp Mau recall over `m1-augment`, with half the seed variance `±2.8–3.0%`), and preserve the exact validation ranking (`m2-scheduler-ddim` > `m3-strength-0.9` > `m3-ip-0.3` > `m1-augment`). Notably, `m3-strength-0.9` and `m3-ip-0.3` slightly trim Bengal errors (`21 → 19`), but still trail `m2-scheduler-ddim` overall (`76.0%` / `75.3%` vs `77.3%`) because conditioning on the 15 photos narrows background and pose novelty.

## Meeting 4 — Editing training photos

- **Question:** Does the classifier need new cats or new backgrounds?
- **Background prompts and outpainting scales tried:**
  All Meeting 4 pools use `stable-diffusion-v1-5/stable-diffusion-inpainting` with `--scheduler ddim`, `steps=30`, `guidance=7.5`, `count=110`, `seed=1000`:
  - **Inpainting (`--mode inpaint`, 14 source photos; `Egyptian_Mau_165` automatically skipped because its trimap marks no cat):**
    - `m4-background-one`: 1 single background prompt (`"a candid photograph of an Egyptian Mau cat on a wooden park bench surrounded by autumn orange leaves"`, `110/110` usable) to test background shortcuts.
    - `m4-backgrounds`: 6 varied realistic indoor/outdoor background prompts (wooden floor indoors, sunlit garden grass, beige fabric sofa, stone windowsill, patterned living-room carpet, patio tiles; `110/110` usable).
  - **Outpainting (`--mode outpaint`, all 15 training photos, same 6 varied prompts):**
    - `m4-outpaint-1.25`: `--outpaint-scale 1.25` (`108/110` usable; `0022`, `0052` `safety_blocked`).
    - `m4-outpaint-1.5`: `--outpaint-scale 1.5` (`109/110` usable; `0052` `safety_blocked`).
    - `m4-outpaint-2.0`: `--outpaint-scale 2.0` (`110/110` usable).
- **Commands:**
  ```bash
  # Inpainting: single background shortcut test vs 6 varied backgrounds
  uv run synth-generate --name m4-background-one --mode inpaint --scheduler ddim \
    --prompt "a candid photograph of an Egyptian Mau cat on a wooden park bench surrounded by autumn orange leaves"
  uv run synth-train --name m4-background-one --method synthetic --pool m4-background-one \
    --tag mode=inpaint --tag backgrounds=one --tag scheduler=ddim

  uv run synth-generate --name m4-backgrounds --mode inpaint --scheduler ddim --prompt ... # 6 scenes
  uv run synth-train --name m4-backgrounds --method synthetic --pool m4-backgrounds \
    --tag mode=inpaint --tag backgrounds=varied --tag scheduler=ddim

  # Outpainting scale sweep (1.25, 1.5, 2.0) with same 6 scenes
  uv run synth-generate --name m4-outpaint-1.25 --mode outpaint --outpaint-scale 1.25 --scheduler ddim --prompt ...
  uv run synth-train --name m4-outpaint-1.25 --method synthetic --pool m4-outpaint-1.25 \
    --tag mode=outpaint --tag outpaint_scale=1.25 --tag scheduler=ddim

  uv run synth-generate --name m4-outpaint-1.5 --mode outpaint --outpaint-scale 1.5 --scheduler ddim --prompt ...
  uv run synth-train --name m4-outpaint-1.5 --method synthetic --pool m4-outpaint-1.5 \
    --tag mode=outpaint --tag outpaint_scale=1.5 --tag scheduler=ddim

  uv run synth-generate --name m4-outpaint-2.0 --mode outpaint --outpaint-scale 2.0 --scheduler ddim --prompt ...
  uv run synth-train --name m4-outpaint-2.0 --method synthetic --pool m4-outpaint-2.0 \
    --tag mode=outpaint --tag outpaint_scale=2.0 --tag scheduler=ddim

  # Test best run of each mode
  uv run synth-test --run m4-backgrounds
  uv run synth-test --run m4-outpaint-1.25
  ```
- **Contact sheets:**
  - Inpainting: [`pools/m4-background-one/contact-sheet.jpg`](pools/m4-background-one/contact-sheet.jpg) | [`pools/m4-backgrounds/contact-sheet.jpg`](pools/m4-backgrounds/contact-sheet.jpg)
  - Outpainting: [`pools/m4-outpaint-1.25/contact-sheet.jpg`](pools/m4-outpaint-1.25/contact-sheet.jpg) | [`pools/m4-outpaint-1.5/contact-sheet.jpg`](pools/m4-outpaint-1.5/contact-sheet.jpg) | [`pools/m4-outpaint-2.0/contact-sheet.jpg`](pools/m4-outpaint-2.0/contact-sheet.jpg)

  ![Meeting 4 Editing Failure Modes](evidence/m4_failure_examples.png)

  **Contact-sheet observations & editing failure modes:**
  - **Cat pixels preserved (inpaint):** On both `m4-background-one` and `m4-backgrounds`, the cat pixels match the real source photo exactly (while studio backdrops and signatures like `©Chanan` / `Helms` are painted over).
  - **Inpainting failures:**
    1. *Hallucinated extra cat / body extension:* On unusual poses or edge-cropped sources (`Egyptian_Mau_144` `#7`/`#21` and `Egyptian_Mau_147` `#8`/`#22`), the model fills empty surround around the curved back with a second spotted cat torso (`m4-backgrounds-0007`).
    2. *Monochrome background bleed:* Greyscale-toned studio cats pull the surrounding scene into black-and-white (`m4-backgrounds-0018`).
    3. *Unsupported limbs & mask halos:* Dangling paws or tails fuse into awkward planks/grass (`m4-background-one-0001`), and trimap neck gaps create soft collar halos (`#0`, `#2`, `#16`).
  - **Outpainting failures:**
    1. *Picture-frame & sticker borders:* Around studio backdrops (`#2`, `#4`, `#5`, `#7`, `#8`, `#14`, `#17`, `#19`, `#20`, `#22`), SD inpainting treats the shrunken square as a framed print, painting ornate frames (`m4-outpaint-1.25-0004`) or framed canvases lying on grass (`m4-outpaint-2.0-0007`), while keeping original signatures inside the pasted square.
    2. *Safety blocks:* `2/110` (`0022`, `0052`) in `m4-outpaint-1.25` and `1/110` (`0052`) in `m4-outpaint-1.5` came back black (`safety_blocked`).

- **Results on validation:**

  | Run | Mode / Setting | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | **Mau Recall (Mean ± SD)** | **Macro-F1 (Mean ± SD)** | **Accuracy** |
  | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `m1-real` | Imbalanced baseline | 0.450 | 0.500 | 0.450 | 0.400 | 0.600 | 0.480 ± 0.076 | 0.8583 ± 0.0121 | 0.8650 |
  | `m1-oversample` | Real oversampling | 0.650 | 0.600 | 0.650 | 0.750 | 0.700 | 0.670 ± 0.057 | 0.8905 ± 0.0126 | 0.8925 |
  | `m1-augment` | Real augmentation | 0.700 | 0.600 | 0.650 | 0.750 | 0.750 | 0.690 ± 0.065 | 0.8919 ± 0.0153 | 0.8938 |
  | `m2-scheduler-ddim` | M2 T2I (`ddim`) | 0.850 | 0.750 | 0.800 | 0.900 | 0.800 | **0.820 ± 0.057** | **0.9083 ± 0.0095** | **0.9088** |
  | `m3-strength-0.9` | M3 `img2img` (`0.9`) | 0.800 | 0.750 | 0.700 | 0.900 | 0.750 | 0.780 ± 0.076 | 0.9005 ± 0.0117 | 0.9012 |
  | `m4-background-one` | `inpaint` (1 scene) | 0.700 | 0.550 | 0.700 | 0.700 | 0.700 | 0.670 ± 0.067 | 0.8788 ± 0.0121 | 0.8812 |
  | **`m4-backgrounds`** | **`inpaint` (6 scenes, Best inpaint)** | 0.750 | 0.650 | 0.700 | 0.700 | 0.750 | **0.710 ± 0.042** | 0.8779 ± 0.0098 | 0.8800 |
  | **`m4-outpaint-1.25`** | **`outpaint` (`1.25x`, Best outpaint)** | 0.650 | 0.600 | 0.650 | 0.750 | 0.700 | **0.670 ± 0.057** | **0.8853 ± 0.0106** | **0.8875** |
  | `m4-outpaint-1.5` | `outpaint` (`1.5x`) | 0.650 | 0.500 | 0.600 | 0.750 | 0.750 | 0.650 ± 0.106 | 0.8835 ± 0.0201 | 0.8863 |
  | `m4-outpaint-2.0` | `outpaint` (`2.0x`) | 0.600 | 0.550 | 0.600 | 0.650 | 0.700 | 0.620 ± 0.057 | 0.8793 ± 0.0110 | 0.8825 |

  ![Meeting 4 Validation Comparison](evidence/m4_val_comparison.png)

- **What I see:**
  1. **Single-background shortcut confirmed:** Inpainting all 110 images onto the same orange autumn-leaf bench (`m4-background-one`) drops validation recall to `67.0%` (identical to `m1-oversample`, with Macro-F1 dropping from `0.8905` to `0.8788`), because the model latches onto the shared background as a spurious cue. Cycling 6 varied scenes (`m4-backgrounds`) removes the shortcut and recovers +4.0 pp (`71.0%`), though Macro-F1 stays at `0.8779`.
  2. **Outpainting degrades monotonically with scale:** Zooming out (`1.25x → 1.5x → 2.0x`) drops validation Mau recall monotonically (`67.0% → 65.0% → 62.0%`), performing worse than simple oversampling (`67.0%`). Shrinking the cat leaves fewer cat pixels inside the 224×224 classifier crop while adding distracting picture-frame borders around studio portraits.
  3. **New cats beat new backgrounds by a wide margin:** Even with 6 diverse backgrounds (`71.0%`), keeping the same 14 cats barely outperforms `m1-augment` (`69.0%`) and trails generating genuinely new cats (`m2-scheduler-ddim` `82.0%`, `m3-strength-0.9` `78.0%`) by 7–11 pp.

- **Best run of each mode, and its test result:**
  Selected on validation: **`m4-backgrounds`** (best inpainted: `71.0%`) and **`m4-outpaint-1.25`** (best outpainted: `67.0%`, `0.8853` Macro-F1).
  - **`m4-backgrounds` (test):** Mau recall `0.733 ± 0.053` (`73.3%`; seeds: `0.800, 0.667, 0.700, 0.733, 0.767`), Macro-F1 `0.8761 ± 0.0148`, Accuracy `87.67%` (`40/150` Mau errors: Bengal 19, Russian Blue 12, Abyssinian 8, Siamese 1).
  - **`m4-outpaint-1.25` (test):** Mau recall `0.667 ± 0.047` (`66.7%`; seeds: `0.667, 0.600, 0.667, 0.733, 0.667`), Macro-F1 `0.8745 ± 0.0144`, Accuracy `87.58%` (`50/150` Mau errors: Russian Blue 22, Bengal 19, Abyssinian 8, Siamese 1).

## Final comparison

- **Runs chosen in Meetings 1–4:**
  - **Meeting 1 (Real baselines):** `m1-real` (imbalanced), `m1-oversample` (real oversampling), `m1-augment` (classical augmentation)
  - **Meeting 2 (Text-to-image):** `m2-scheduler-ddim` (`sd15`, 4 varied prompts, `guidance=7.5`, `steps=30`, `scheduler=ddim`)
  - **Meeting 3 (Photo-conditioned):** `m3-strength-0.9` (`img2img`, `strength=0.9`, `ddim`) and `m3-ip-0.3` (`ip-adapter`, `scale=0.3`, `ddim`)
  - **Meeting 4 (Photo editing):** `m4-backgrounds` (`inpaint`, 6 scenes, `ddim`) and `m4-outpaint-1.25` (`outpaint`, `scale=1.25`, `ddim`)

- **Results:** (from `runs/*/test-results.json`, `runs/*/seed-*/test-predictions.csv`, and `pools/*/manifest.jsonl`)

  | Chosen Run | Val Mau Recall | Test Mau Recall (Mean ± SD) | Test Macro-F1 (Mean ± SD) | Test Accuracy | Δ Test vs Oversample [min, max] | Δ Test vs Augment [min, max] | Gen Cost (Time / Blocked) |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
  | `m1-real` | 48.0% ± 7.6% | 50.7% ± 8.0% | 0.8576 ± 0.0094 | 86.33% | −18.0 pp [−26.7, −6.7] | −20.0 pp [−33.3, −10.0] | 0 min / — |
  | `m1-oversample` | 67.0% ± 5.7% | 68.7% ± 1.8% | 0.8798 ± 0.0099 | 88.08% | 0.0 pp | −2.0 pp [−6.7, +3.3] | 0 min / — |
  | `m1-augment` | 69.0% ± 6.5% | 70.7% ± 5.5% | 0.8789 ± 0.0122 | 88.00% | +2.0 pp [−3.3, +6.7] | 0.0 pp | 0 min / — |
  | **`m2-scheduler-ddim`** | **82.0% ± 5.7%** | **77.3% ± 2.8%** | **0.8951 ± 0.0102** | **89.50%** | **+8.7 pp [+3.3, +13.3]** | **+6.7 pp [0.0, +13.3]** | 5.97 min / 1/110 |
  | `m3-strength-0.9` | 78.0% ± 7.6% | 76.0% ± 2.8% | 0.8917 ± 0.0107 | 89.17% | +7.3 pp [+3.3, +13.3] | +5.3 pp [−3.3, +10.0] | 5.42 min / 0/110 |
  | `m3-ip-0.3` | 74.0% ± 6.5% | 75.3% ± 3.0% | 0.8864 ± 0.0090 | 88.67% | +6.7 pp [+3.3, +13.3] | +4.7 pp [−3.3, +13.3] | 5.99 min / 0/110 |
  | `m4-backgrounds` | 71.0% ± 4.2% | 73.3% ± 5.3% | 0.8761 ± 0.0148 | 87.67% | +4.7 pp [0.0, +13.3] | +2.7 pp [−3.3, +6.7] | 5.92 min / 0/110 |
  | `m4-outpaint-1.25` | 67.0% ± 5.7% | 66.7% ± 4.7% | 0.8745 ± 0.0144 | 87.58% | −2.0 pp [−6.7, +3.3] | −4.0 pp [−6.7, 0.0] | 5.92 min / 2/110 |

  ![Final Comparison Across Meetings 1-4](evidence/final_test_comparison.png)

- **Did the validation ranking hold on the test photos?**
  **Yes—the complete validation ranking held identically on the held-out test photos:**
  `m2-scheduler-ddim` (`77.3%`) > `m3-strength-0.9` (`76.0%`) > `m3-ip-0.3` (`75.3%`) > `m4-backgrounds` (`73.3%`) > `m1-augment` (`70.7%`) > `m1-oversample` (`68.7%`) > `m4-outpaint-1.25` (`66.7%`) > `m1-real` (`50.7%`).
  The only nuance is that `m4-backgrounds` scored slightly higher on test Mau recall (`73.3%`) than validation (`71.0%`), yet its test Macro-F1 (`0.8761`) still remained lower than both `m1-oversample` (`0.8798`) and `m1-augment` (`0.8789`), confirming that changing backgrounds alone slightly compromises precision on other breeds.

- **Recommendation:** **Use synthetic data (specifically unconditioned text-to-image `m2-scheduler-ddim`, paired with prompt revision for Bengal-prone prompts).**
  1. *Does any synthetic method beat oversampling and augmentation on the test photos?* **Yes.** `m2-scheduler-ddim` outperforms `m1-oversample` on **all 5 seeds** (`+3.3` to `+13.3 pp`, mean `+8.7 pp`) and beats or ties `m1-augment` on **all 5 seeds** (`0.0` to `+13.3 pp`, mean `+6.7 pp`), while cutting seed-to-seed SD in half (`±2.8%` vs `±5.5%`) and lifting overall 8-breed Macro-F1 to `0.8951` (vs `0.8798` / `0.8789`). `m3-strength-0.9` (`+7.3 pp` vs oversampling) and `m3-ip-0.3` (`+6.7 pp`) also consistently beat oversampling on every seed, whereas `m4-outpaint-1.25` underperforms (`−2.0 pp`).
  2. *Which generation setting mattered most in Meeting 2, and why?* **Guidance scale** (`82.0% → 78.0% → 75.0%` from CFG `2` to `15`) and **scheduler** (`ddim` `82.0%` vs `dpm`/`euler` `78.0%`). High CFG makes images look crisper to humans yet amplifies Bengal rosettes, zebra stripes, and literal pyramids, pulling synthetic images away from real Oxford-IIIT Pet photos; `ddim` matches the top `82.0%` Mau recall while preserving Bengal precision (`0.9083` val Macro-F1).
  3. *How close to the real photos should synthetic images be?* **Far enough to generate genuinely novel poses, camera angles, and scenes.** Near-copies (`img2img` `0.3`–`0.5`, `ip-adapter` `0.7`–`1.0`) recycle the same 15 poses, studio backdrops, and even photographer signatures (`©Chanan`, `Helms`), yielding only `71%`–`76%` val recall. Performance rises monotonically as `img2img` moves away (`0.3 → 0.9`) and as `ip-adapter` weakens (`1.0 → 0.3`), peaking in unconditioned T2I (`m2-scheduler-ddim`).
  4. *Does the classifier need new cats or new backgrounds?* **New cats.** Keeping the real cat pixels while varying 6 backgrounds (`m4-backgrounds`, `73.3%` test recall, `0.8761` Macro-F1) or zooming out (`m4-outpaint-1.25`, `66.7%`) lags far behind generating new Egyptian Mau instances (`m2-scheduler-ddim`, `77.3%`, `0.8951` Macro-F1). Meanwhile, single-background inpainting (`m4-background-one`, `67.0%` val) creates a destructive background shortcut.
  5. *Cost & remaining limitation:* Generating 110 images takes **~5.4–6.0 minutes** on an RTX 4060 Laptop GPU (~3.2 GB VRAM), with **0–2% safety-checker blocks** (`1/110` in `m2-scheduler-ddim`, `2/110` in `m4-outpaint-1.25`, `3/110` in `m3-ip-1.0`). Even in `m2-scheduler-ddim`, Russian Blue test errors dropped by half (`16 → 8`) while Bengal errors remained flat (`20 → 21`) due to the `"bronze spotted"` prompt producing Bengal-like rosettes—so adopting T2I in production should revise prompts to avoid Bengal/tabby triggers.
