# Jujube multimodal demo (public data)

This demo runs the dissertation pipeline from Obj. 1 to Obj. 3 on public data only. Every number in it is one of three kinds: **real**, an **explicit control**, or explicitly labelled **SIMULATED**. Nothing is presented as real paired image–weather data, because none exists yet. See `report/index.html` (the results page), `LIMITATIONS.md` and `CITATIONS.md`.

## Setup (Windows 11, CPU only, Python 3.13)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Downloaded data is treated as untrusted. Every script runs with `python -I`, each download goes into its own folder, and no code is run from inside `data/`.

## Reproduce, one command per step

| Step | Command | Output |
|---|---|---|
| Data. Place `Jujubi Dataset with Verification.zip` in `data/raw/download/` and extract it to `data/raw/extracted/` (the SHA-256 is checked). | – | – |
| 0a. Manifest, contact sheets, groups | `.venv\Scripts\python.exe -I src\part0_prepare.py` | `data/clean/manifest.csv`, `results/part0/` |
| 0b. Duplicate candidates (human review in `data/clean/duplicate_review.csv`; exclusions in `data/clean/exclusions.csv`; then rerun 0a) | `.venv\Scripts\python.exe -I src\part0_dup_candidates.py` | `results/part0/dup_candidates_*.jpg` |
| 1a. Splits (group-aware 70/15/15, seeds 0, 1, 2) | `.venv\Scripts\python.exe -I src\data.py` | `data/clean/splits/` |
| 1b. Fine-tuning (12 runs, about 4 h on CPU) | `.venv\Scripts\python.exe -I src\part1_finetune.py --model <efficientnet_b0\|mobilenetv3_large\|resnet50\|densenet121> --seed <0\|1\|2>` | `results/part1/runs/`, `checkpoints/` |
| 1c. Frozen ViT, CLIP linear probe, CLIP zero-shot | `.venv\Scripts\python.exe -I src\part1_frozen.py` | `results/part1/runs/` |
| 1d. Benchmark, selection, calibration, Grad-CAM (keep the CPU otherwise idle: it measures latency) | `.venv\Scripts\python.exe -I src\part1_report.py` | `results/part1/benchmark.csv`, `figures/` |
| W. NASA POWER weather (Rahuri, and DIU Bangladesh) | `.venv\Scripts\python.exe -I src\weather_download.py --site rahuri` and `--site diu` | `data/weather/` |
| 3a. Re-digitise More et al. Fig. 1 (needs the PDF in `data/raw/papers/more2022/`) | `.venv\Scripts\python.exe -I src\part3_digitise_fig1.py` | `data/weather/more2022_fig1_digitised.csv` |
| 3b. Rule check against the Rahuri data | `.venv\Scripts\python.exe -I src\part3_simulator_check.py` | `results/part3/` |
| 2a. Weather windows, literature scores, field notes, leakage guard | `.venv\Scripts\python.exe -I src\part2_env.py` | `results/part2/env/` |
| 2b. Multimodal protocol (conditions A, B, C, E; 5 folds × 5 pairing seeds) | `.venv\Scripts\python.exe -I src\part2_run.py` | `results/part2/runs/` |
| 2c. Statistics, SIMULATED figures, robustness, Grad-CAM | `.venv\Scripts\python.exe -I src\part2_report.py` | `results/part2/SIMULATED_*` |
| App artifacts (calibration, unknown threshold, SIMULATED 3-class heads) | `.venv\Scripts\python.exe -I src\build_app.py` | `app/artifacts/` |
| *(optional, not part of this demo)* Part 4: farm photos in `data/farm/` | `.venv\Scripts\python.exe -I src\part4_farm.py` | `results/part4/` |
| Results page | `.venv\Scripts\python.exe -I src\make_report.py` | `report/index.html` |
| App | `.venv\Scripts\python.exe -m streamlit run app\app.py --server.address 127.0.0.1` | runs locally in the browser |

## What the app does

1. **Image input.** Upload one leaf. You get the 5-class prediction from the Part 1 model with Grad-CAM, plus an "unknown" flag. The flag's threshold is set on validation data.
2. **Weather input.** Pick a site (DIU Bangladesh or MPKV Rahuri) and a date, or draw a SIMULATED collection date. The app reads the real NASA POWER weather for the 14 days before that date and writes the field note automatically.
3. **Combined output.** For Powdery Mildew / Anthracnose / Healthy it shows image-only, text-only, fused and knowledge-prior probabilities. A permanent banner reads: *"Environmental fusion trained on simulated pairing; real gain not yet measured."*

## Fixed seeds

Every script calls `seed_everything` (seeds `random`, `numpy` and `torch`, and sets `torch.use_deterministic_algorithms(True, warn_only=True)`). Splits and CV folds are fixed, and pairing seeds are derived deterministically from the setting name.
