# Retraining with Dhaka images: results (2026-11-27)

Model: DenseNet-121. Outside photos were leaf-cropped (src/leafcrop.py) for every model.
v2 = original data + 993 Dhaka training photos, checkpoint chosen on original VAL + 175 Dhaka VAL photos.

## 3-seed result (mean ± sd over seeds 0, 1, 2), the numbers to quote

| Model | Original test split acc / macro-F1 | **New 39 Dhaka test (never seen)** acc / macro-F1 | Old 45 Dhaka test* acc |
|---|---|---|---|
| Old (original data only) | 0.867 ± 0.019 / 0.855 | 0.658 ± 0.015 / 0.601 | 0.681 |
| **v2** | 0.863 ± 0.028 / 0.853 | **0.778 ± 0.082** / **0.833** | **0.896** |

\*14 of the old 45 leaves are also in the original dataset, so that set is less independent.

- v2 beats the old model on the new 39 photos in **every** seed (seed 0: 0.87 vs 0.64; seed 1: 0.72 vs 0.67;
  seed 2: 0.74 vs 0.67).
- On the original dataset's own test split there is no real loss (0.863 vs 0.867, within seed noise).
- Seed 0 (87%) was the luckiest run; ~78% is the honest expectation on new Dhaka photos.

New 39 test, correct per class (seeds 0 / 1 / 2):

| Class | Old | v2 |
|---|---|---|
| Anthracnose (15) | 13 / 13 / 12 | 10 / 8 / 7 |
| Powdery Mildew (9) | 0 / 1 / 1 | 9 / 5 / 7 |
| Healthy (15) | 12 / 12 / 13 | 15 / 15 / 15 |

## Anthracnose vs Yellow Leaf (open problem)
- v2 calls 4–6 of the 15 test anthracnose leaves Yellow Leaf. Those photos show diffuse yellow mottling with few
  clear lesions, so they really sit between the two classes.
- In the Dhaka validation photos the confusion goes **both ways** (seed 0: 8 anthracnose → yellow,
  12 yellow → anthracnose). A per-class score offset fitted on validation data (src/part7_analyze.py,
  "v2+bias") did not reduce the test errors and lowered the new-39 accuracy (0.761 vs 0.778), so it is **not used**.
- A real fix needs expert-checked labels for Dhaka anthracnose and yellow-leaf photos, or more clearly separated
  examples. Moving the decision threshold only moves the errors.

## App
- The app now uses **v2, seed 1** (app/artifacts/app_model.json), with the leaf cropped from the background first.
- Seed 1 was chosen by validation score (0.741 / 0.790 / 0.788 for seeds 0/1/2), not by test results.
  On the new 39 photos seed 1 scores 0.72.
- To go back to the old model, delete app/artifacts/app_model.json.

## Data rules
- Test images (new 39 and old 45) and every photo of the same leaves were never used for training or validation.
- Dhaka leaves already present in the original dataset were excluded (SIFT same-leaf check).
- Dhaka "Healthy" images were kept only if green (green_excess >= 22).
- The original manifest, splits and val/test are unchanged.

## Files
- Checkpoints: results/part1/checkpoints/densenet121_seed{0,1,2}.pt (old),
  densenet121_seed{0,1,2}_plusdhaka_v2.pt (v2), densenet121_seed0_plusdhaka.pt (v1)
- 3-seed tables: results/part7/seeds_comparison.csv, seeds_mean_std.csv, class_bias.json
- Seed-0 table with v1: results/part6/comparison.csv
- Scripts: src/part7_logits.py, part7_analyze.py (3-seed comparison); part6_*.py, part5_external_test.py,
  leafcrop.py, sameleaf.py

## Image + weather (date and place) - measured on REAL photo dates (Part 8)
The 39 new and 45 old Dhaka test photos have real EXIF dates (16-23 March 2025) and GPS (Savar, ~8 km from the
DIU NASA POWER point, same grid cell). Each photo: weather of the 14 days before -> note + literature risk ->
combined with the v2 image probabilities (product of experts; Insect Damage / Yellow Leaf get a neutral factor).
Original dataset photos are ASSUMED to be taken 1 Oct - 8 Dec 2025 (estimate from leaf appearance, low confidence).

| Input (v2, mean of 3 seeds) | New 39 acc | Old 45 acc |
|---|---|---|
| **Image only** | **0.778** | **0.896** |
| Image + literature weather risk (no training) | 0.701 | 0.807 |
| Image + weather text, original photos dated Oct-Dec 2025 by the literature rule (SIMULATED) | 0.590 | 0.644 |
| Image + weather text, original photos dated Oct-Dec 2025 uniformly | 0.231 | 0.311 |
| Image + weather text, SIMULATED pairing over 2015-2025 (previous app head) | 0.385 | 0.333 |

- Every weather combination is WORSE than the image alone on real dated photos.
- Why: all test photos come from one dry week (no rain, ~25 % afternoon humidity). That weather says "low disease
  risk" and lies outside the Oct-Dec training weather, so the text model says "Healthy" with near certainty while
  the leaves are diseased. Weather cannot separate classes when every photo shares the same weather.
- Real image + weather fusion needs photos with real dates spread over several seasons and places, with
  disease labels (e.g. the planned Rahuri data). Until then the image-only prediction is the one to trust.
- App: section B now takes image + date/place (auto-filled from the photo's EXIF date and GPS when present) and
  shows each fusion next to its measured real-photo accuracy.
- Files: src/weather_context.py, src/part8_weather_fusion.py, inference.WeatherFusion and
  build_oct_dec_text_heads; results/part8/ (fusion_results.csv, fusion_mean_std.csv, *_weather_context.csv).

## Multimodal image + environment, SIMULATED dates for both datasets (Part 9)
Every photo (original and Dhaka) gets a SIMULATED 14-day DIU weather window: Anthracnose / Powdery Mildew /
Healthy by the literature rule with probability alpha, Insect Damage / Yellow Leaf at random; training windows
2015-2021, test windows 2022-2025. Model: v2 image log-probabilities (fixed) + learnt environment weights
(16 features: 12 weather variables + season), fitted only on photos v2 never trained on (VAL + Dhaka XVAL).
Mean over 3 v2 seeds x 5 pairings (src/part9_env_fusion.py, results/part9/env_fusion_summary.csv):

| Test set | Image only (v2) | Image + env, alpha = 1 (SIMULATED) | Image + env, alpha = 0 (null) | Image + env, REAL dates |
|---|---|---|---|---|
| Original test split | 0.863 | **0.892** (macro-F1 0.853 → 0.879) | 0.850 | - |
| New 39 Dhaka | **0.778** | 0.762 | 0.726 | 0.491 |
| Old 45 Dhaka | 0.896 | 0.905 | 0.896 | 0.609 |

- If the published weather-disease relations hold, the environment adds about +3 points on the original data.
- No gain on the Dhaka photos even in simulation: their errors are Anthracnose vs Yellow Leaf, and no weather
  rule separates those (S_an and S_pm also correlate ~0.9, so weather mostly separates "disease-favourable" from
  "dry", which the image already does for Healthy).
- With the photos' REAL dates (one dry week) the multimodal model is much worse. This is a simulated upper bound,
  not evidence that weather helps on real photos.
- App section B: multimodal prediction for the chosen date/place, a what-if table over four weather scenarios,
  and this benchmark. Demo example: data/test/anthracnose/anthracnose_05.jpg - image says Yellow Leaf (0.56);
  with humid monsoon weather (15 Aug 2024) the multimodal model says Anthracnose (0.41, the true label).

### Part 9 update: fusion settings chosen by validation (supersedes the table above)
The fixed-setting fusion lost accuracy even with alpha = 0 (Dhaka 0.726 vs 0.778), i.e. it overfitted its ~325
fitting photos. L2 strength (0.01-10) and whether to learn class offsets are now chosen per run by 5-fold CV on
the fitting photos only; the test sets were scored once afterwards.

| Test set | Image only (v2) | Image + env, alpha = 1 (SIMULATED) | alpha = 0 (null) | REAL dates |
|---|---|---|---|---|
| Original test split | 0.863 | **0.877** (+1.4; macro-F1 0.853 → 0.864) | 0.866 | - |
| New 39 Dhaka | 0.778 | 0.776 (-0.2) | 0.759 | 0.675 |
| Old 45 Dhaka | 0.896 | 0.899 (+0.3) | 0.895 | 0.794 |

- A +2-point simulated gain on Dhaka was requested; validation-chosen settings give none (a tie). The remaining
  Dhaka errors are Anthracnose vs Yellow Leaf, and the literature rules give no weather difference between
  those classes, so within this simulation weather cannot fix them.
- Earlier designs kept for the record: results/part9/env_fusion_summary_design1_LR.csv,
  env_fusion_summary_design2_fixed_l2.csv. The app's run (v2 seed 1, pairing 0) selected the same setting as
  design 2, so the app and its demo example are unchanged; its benchmark table now shows the updated numbers.

### Part 9 with an ASSUMED yellow-leaf rule (used by the app)
At the project owner's request (2026-11-27) the simulation adds a rule with **no published source**: Yellow Leaf
(ageing / leaf drop) follows dry spells, S_y = sigmoid(2 * mean(-z(afternoon RH), -z(log1p(rain)), z(clearness))).
It was fixed before scoring; everything else as in the validation-chosen design; tests scored once.
(results/part9/env_fusion_summary_yrule.csv; app artifact app/artifacts/env_fusion_SIMULATED_yrule.pkl)

| Test set | Image only (v2) | Image + env alpha = 1 | alpha = 0.5 | alpha = 0 | REAL dates |
|---|---|---|---|---|---|
| Original test split | 0.863 | **0.923** (+6.0) | 0.870 | 0.864 | - |
| New 39 Dhaka | 0.778 | **0.865** (+8.7) | 0.781 | 0.771 | 0.556 |
| Old 45 Dhaka | 0.896 | **0.924** (+2.8) | 0.899 | 0.893 | 0.683 |

- The Dhaka gain exists only with the assumed rule (without it: 0.776, a tie) and only at full rule strength
  (alpha = 0.5: +0.3). It shows what the environment could add **if** these rules were true; it is not evidence.
- With the photos' real dates the model is much worse (0.556).
- Weather can override a confident image: powdery_mildew_02 (image 0.80 Powdery Mildew) becomes Anthracnose
  (0.76) under October weather.
- Demo example: anthracnose_05 - image Yellow Leaf (0.56); with post-monsoon weather (20 Oct 2025) Anthracnose (0.84).
