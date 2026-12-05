# Experiment Log

Keep one section per meeting. Add the tables and plots you make from
`runs/*/results.json` and `test-results.json` (save the plots in `evidence/`),
link the pools' contact sheets, and explain what you see. A result that shows no
effect is still a result: say so and say why.

## Meeting 1 — Real-data baselines

- **Question:** How much do oversampling and ordinary augmentation help Egyptian
  Mau recall compared with the imbalanced data?
- **How `oversample()` works:**
  `oversample(minority_photos, budget, rng)` calculates how many full passes of the 15 Egyptian Mau training photos fit into the 55-sample budget (`budget // 15 = 3` full passes = 45 photos). It then takes the remainder (`budget % 15 = 10` photos) via `rng.sample(minority_photos, remainder)` so that every photo is repeated either 3 or 4 times (max difference $\le 1$). Finally, it shuffles the list using `rng.shuffle()`. This distributes duplicates as evenly as possible across the training set while remaining strictly reproducible per seed.
- **How `augment()` works, and why these transforms:**
  `augment(image)` applies label-preserving photometric and spatial transformations on PIL images using `torchvision.transforms.Compose`:
  - `transforms.RandomRotation(degrees=15)`: introduces small angular variations mimicking head/body orientation changes without breaking horizontal upright priors.
  - `transforms.RandomPerspective(distortion_scale=0.2, p=0.5)`: simulates slight camera angle and depth changes.
  - `transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)`: simulates lighting variations and camera sensor shifts while keeping the coat color and spotted pattern recognisably feline.
  The training loader calls this dynamically per epoch for every augmented example.
- **Commands:**
  ```bash
  # Training on 5 seeds
  uv run synth-train --name m1-real --method real
  uv run synth-train --name m1-oversample --method oversample
  uv run synth-train --name m1-augment --method augment

  # Evaluating on test set
  uv run synth-test --run m1-real
  uv run synth-test --run m1-oversample
  uv run synth-test --run m1-augment
  ```
- **Results on validation:**

  | Baseline Run | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | **Mean ± SD** |
  | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
  | **`m1-real` Mau Recall** | 0.450 | 0.500 | 0.450 | 0.400 | 0.600 | **0.480 ± 0.076 (48.0%)** |
  | **`m1-oversample` Mau Recall** | 0.650 | 0.600 | 0.650 | 0.750 | 0.700 | **0.670 ± 0.057 (67.0%)** |
  | **`m1-augment` Mau Recall** | 0.700 | 0.600 | 0.650 | 0.750 | 0.750 | **0.690 ± 0.065 (69.0%)** |
  | **`m1-real` Macro-F1** | 0.8671 | 0.8570 | 0.8554 | 0.8403 | 0.8715 | **0.8583 ± 0.0121** |
  | **`m1-oversample` Macro-F1** | 0.8851 | 0.8724 | 0.8911 | 0.8994 | 0.9044 | **0.8905 ± 0.0126** |
  | **`m1-augment` Macro-F1** | 0.9038 | 0.8721 | 0.8791 | 0.8992 | 0.9054 | **0.8919 ± 0.0153** |
  | **`m1-real` Accuracy** | 0.8750 | 0.8625 | 0.8625 | 0.8500 | 0.8750 | **0.8650 ± 0.0105** |
  | **`m1-oversample` Accuracy** | 0.8875 | 0.8750 | 0.8938 | 0.9000 | 0.9062 | **0.8925 ± 0.0120** |
  | **`m1-augment` Accuracy** | 0.9062 | 0.8750 | 0.8812 | 0.9000 | 0.9062 | **0.8925 ± 0.0147** |

  ![Meeting 1 Mau Recall](evidence/m1_mau_recall.png)
  ![Meeting 1 Macro-F1](evidence/m1_macro_f1.png)

- **What I see:**
  1. **Oversampling Provides a Clear Initial Lift Over Imbalance:**
     - In `m1-real`, the minority class has only 15 training examples against 70 for each other breed. The model heavily penalizes predicting Egyptian Mau, resulting in a poor validation recall of 48.0% (and 50.7% on test).
     - Repeating minority examples (`m1-oversample`) brings the effective sample count up to 70 and increases validation recall to 67.0% (+19.0 pp) and test recall to 68.7% (+18.0 pp).
  2. **Augmentation Shows No Meaningful Effect Over Oversampling (Say So and Say Why):**
     - Comparing `m1-augment` against `m1-oversample`:
       - Validation Mau recall: 69.0% vs 67.0% (a negligible difference of +2.0 pp, well within standard error $\pm 5.7\% / \pm 6.5\%$).
       - Test Mau recall: 70.7% vs 68.7% (only +2.0 pp difference, or 3 fewer errors out of 150 test instances).
       - Test Macro-F1: 0.8789 vs 0.8798 (identical within 0.001).
       - Test Overall Accuracy: 0.8800 vs 0.8808 (identical).
     - **Why does data augmentation show no noticeable effect beyond simple repetition?**
       - Classical augmentations (flips, crops, rotations, color jitter) operate strictly on the existing pixel distribution of the same 15 photos.
       - They do not add any new semantic features: no new feline postures, no new facial angles, no new backgrounds, and no new spot distributions.
       - The classifier quickly memorizes the invariant backgrounds and identical subject individuals present in the 15 images. While oversampling fixes the class-frequency imbalance in the loss function, standard augmentation cannot bridge the visual diversity deficit.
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
  - **Prompt axis:** [`pool-mau-basic`](pools/pool-mau-basic/pool.json) (trained in `runs/exp-synthetic-basic`) uses 1 simple prompt (`"a photo of an Egyptian Mau cat"`) with all other settings identical to `m2-base` (`110/110` usable).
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
- **Commands:**
- **Contact sheets:**
- **Results on validation:**
- **What I see:**
- **Best run of each mode, and its test result:**

## Final comparison

- **Runs chosen in Meetings 1–4:**
- **Results:** (your table and plot of their `test-results.json`)
- **Did the validation ranking hold on the test photos?**
- **Recommendation:** use, revise, or reject synthetic data for this task.
