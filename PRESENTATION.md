# Presentation Plan (12 Minutes: 8-Min Talk + 4-Min Q&A)

**Title:** Synthetic Data Generation with Diffusion Models for Egyptian Mau Classification  
**Student:** Bartłomiej Cichy  

---

## 8-Minute Talk Structure

### 1. Question & Fixed Protocol (1 min)
- **Core question:** Can diffusion-generated synthetic images improve minority-class recall on a fine-grained cat breed classifier where real augmentation hits a wall?
- **Fixed protocol (`Oxford-IIIT Pet`, 8 breeds):**
  - **Train:** `70` photos per majority breed, **`15` Egyptian Mau** photos (`+55` budget added by every method).
  - **Evaluation:** Fixed `160` validation photos (`20`/breed) for all pool/parameter choices; fixed `240` test photos (`30`/breed) run **once** per selected method with `synth-test`.
  - **Classifier & seeds:** `EfficientNet-B0`, 8 epochs, **5 seeds (`0–4`)** per run. Each synthetic pool has `110` attempts (`seed 1000+i`); each training seed draws a random `55` usable images.
- **Meeting 1 baseline ceiling:** Oversampling lifts test Mau recall from `50.7%` (`m1-real`) to `68.7%`, and classical augmentation (`m1-augment`) reaches `70.7%` (`0.8789` Macro-F1; `69.0% ± 6.5%` SD on validation). Refining `augment()` to avoid stacked hue jitter and black rotation corners (`m1-augment-v2`) lifts validation recall to `72.0% ± 2.7%` SD (`0.8953` Macro-F1), yet still hits a ceiling because affine/focus transforms cannot create new poses, viewpoints, or cats.

### 2. Generation Methods & Failure Modes Found (2 min)
- **Meeting 2 (Text-to-Image, SD 1.5):** Base pool `m2-base` (`4` varied prompts, `guidance=7.5`, `steps=30`, `dpm`) plus single-setting ablations (`prompt`, `guidance 2/7.5/15`, `steps 5/10/30`, `dpm/euler/ddim`).
  - *Visual failures* ([`evidence/m2_failure_examples.png`](evidence/m2_failure_examples.png)): Bengal rosettes from `"bronze spotted"` (`m2-base-0001`), zebra stripes from `"silver tabby"` (`0018`), headless/neon artifacts at 5 steps (`m2-steps-5-0015`, `0017`), Giza pyramids at `CFG 15` (`m2-guidance-15-0003`), and `1/110` safety-blocked black image in `m2-scheduler-ddim` (`0072`).
- **Meeting 3 (From 15 Training Photos):** `img2img` (`strength 0.3–0.9`) vs `ip-adapter` (`scale 0.3–1.0`).
  - *Visual failures* ([`evidence/m3_proximity_grid.png`](evidence/m3_proximity_grid.png)): Low `img2img` strength (`0.3–0.5`) copies exact framing, studio backdrops, and photographer watermarks (`©Chanan`, `Helms`). High `ip-adapter` scale (`0.7–1.0`) collapses generations back to rigid studio profiles (`m3-ip-1.0-0019`) and triggers `3/110` safety blocks.
- **Meeting 4 (Editing Training Photos):** Background `inpaint` (`1` scene shortcut vs `6` varied scenes across `14` valid sources; `Egyptian_Mau_165` skipped for empty trimap) and `outpaint` (`1.25x`, `1.5x`, `2.0x`).
  - *Visual failures* ([`evidence/m4_failure_examples.png`](evidence/m4_failure_examples.png)): Hallucinated second cat body (`m4-backgrounds-0007`), monochrome bleed (`0018`), picture-frame borders around studio portraits (`m4-outpaint-1.25-0004`, `m4-outpaint-2.0-0007`), and `2/110` safety blocks (`m4-outpaint-1.25`).

### 3. Validation & Test Results with Uncertainty (3 min)
- **Key validation trends:**
  - **M2 Guidance vs Looks:** Mau recall falls monotonically from `82.0%` (`CFG 2`) → `78.0%` (`7.5`) → `75.0%` (`15`). `CFG 2` matches `82.0%` recall but drops Bengal val recall to `77.0%` (`0.9007` Macro-F1); **`m2-scheduler-ddim`** achieves `82.0%` Mau recall with the best 8-breed Macro-F1 (`0.9083`).
  - **M3 Proximity:** `img2img` improves monotonically as it moves *away* from the photos (`72.0% → 76.0% → 77.0% → 78.0%`), while `ip-adapter` drops as conditioning strengthens (`74.0% → 73.0% → 71.0% → 71.0%`).
  - **M4 Shortcut & New-Cat Need:** Single-scene `inpaint` (`67.0%`) confirms a background shortcut; 6-scene `inpaint` recovers to `71.0%` (`0.8779` Macro-F1), while `outpaint` drops (`67.0% → 65.0% → 62.0%`).
- **Held-out test ranking held 100% intact** ([`evidence/final_test_comparison.png`](evidence/final_test_comparison.png)):
  - **`m2-scheduler-ddim`**: **`77.3% ± 2.8%`** Mau recall, **`0.8951`** Macro-F1 (**`+8.7 pp` `[+3.3, +13.3]`** vs `m1-oversample`; **`+6.7 pp` `[0.0, +13.3]`** vs `m1-augment`; `34/150` errors).
  - `m3-strength-0.9`: `76.0% ± 2.8%`, `0.8917` F1 (`+7.3 pp` vs oversample).
  - `m3-ip-0.3`: `75.3% ± 3.0%`, `0.8864` F1 (`+6.7 pp` vs oversample).
  - `m4-backgrounds`: `73.3% ± 5.3%`, `0.8761` F1 (`+4.7 pp` vs oversample).
  - `m1-augment`: `70.7% ± 5.5%`, `0.8789` F1 | `m1-oversample`: `68.7% ± 1.8%`, `0.8798` F1.
  - `m4-outpaint-1.25`: `66.7% ± 4.7%`, `0.8745` F1 (`−2.0 pp` vs oversample) | `m1-real`: `50.7% ± 8.0%`, `0.8576` F1.

### 4. Recommendation, Cost & Limitations (2 min)
- **Recommendation:** **Use unconditioned T2I (`m2-scheduler-ddim`) with prompt refinement.**
- **Cost:** ~`6.0 minutes` per 110-image pool on a laptop RTX 4060 GPU (~`3.2 GB` VRAM), with `1/110` (`0.9%`) safety-blocked.
- **Limitation:** Russian Blue test confusions dropped in half (`16 → 8`), but Bengal confusions stayed `21/150` due to `"bronze spotted"` prompt drift—removing Bengal/tabby prompt triggers is the logical next step.

---

## Quick Reference: Five Questions for Q&A

1. **Does any synthetic method beat oversampling and augmentation on the test photos?**  
   Yes: `m2-scheduler-ddim` beats `m1-oversample` on all 5 seeds (`+3.3` to `+13.3 pp`, mean `+8.7 pp`) and beats or ties `m1-augment` on all 5 seeds (`0.0` to `+13.3 pp`, mean `+6.7 pp`), while halving seed SD (`2.8%` vs `5.5%`) and improving Macro-F1 (`0.8951` vs `0.8789`).
2. **Which generation setting mattered most in Meeting 2, and why?**  
   Guidance scale (`82.0% → 78.0% → 75.0%` from CFG `2` to `15`) and scheduler (`ddim` `82.0%` vs `dpm`/`euler` `78.0%`). High guidance looks crisper to humans but exaggerates non-Mau stereotypes (Bengal rosettes, pyramids, zebra stripes), whereas `ddim` balances Mau recall with 8-breed Macro-F1 (`0.9083`).
3. **How close to the real photos should synthetic images be?**  
   Far enough to create new poses, viewpoints, and backgrounds. Near-copies (`img2img` `0.3–0.5`, `ip-adapter` `0.7–1.0`) recycle the 15 training poses and even studio signatures (`©Chanan`), whereas moving away from the source photos improves recall across both sweeps.
4. **Does the classifier need new cats or new backgrounds?**  
   New cats. Preserving real cat pixels while changing 6 backgrounds (`m4-backgrounds`, `73.3%` test recall, `0.8761` Macro-F1) or outpainting (`66.7%`) lags far behind synthesizing new Egyptian Mau cats (`77.3%`, `0.8951` Macro-F1).
5. **What does each method cost in generation time and failed images?**  
   Every chosen 110-image pool took `5.4–6.0` minutes on an RTX 4060 Laptop GPU (`~3.1–3.3 s/image`, `~3.26 GB` peak VRAM) with `0–2` safety-checker blocks (`1/110` in `m2-scheduler-ddim`, `2/110` in `m4-outpaint-1.25`, `0/110` in `m3-strength-0.9`, `m3-ip-0.3`, `m4-backgrounds`).
