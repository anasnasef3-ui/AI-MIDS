# AI-MIDS (AI Missing Identity Detection System)

**AI-MIDS** is an end-to-end AI backend and demo UI built for two core missions:
1. **Missing-Persons Cross-Age Search**: Register missing individuals (children or adults) with one or more photos, and search with newer photos across 10–25+ year age gaps or group photos.
2. **Egyptian National ID Verification**: Detect an Egyptian national ID card, locate fields, read and structurally validate the 14-digit national ID (digit count, century digit, governorate code, and real calendar birth date; the registry's 14th check digit has no publicly documented algorithm), decode demographics (birth date, governorate, gender), crop the ID portrait, and verify it against a live selfie with anti-spoofing liveness detection.

> **Deployment Notice**: AI-MIDS is currently a **local demo service with no authentication**. Keep `uvicorn` bound to `127.0.0.1` and do not expose it directly to a public network.

---

## Architecture Overview

* **Face Embedding Engines (`Arc face/`)**:
  * **`aimids_crossage` (Default, `face_engine_custom.py`, 1024-d)**: Runs one shared SCRFD-10G detector pass, extracts Flip-TTA embeddings from `antelopev2` (512-d, `0.55` weight) and pediatric cross-age fine-tuned AdaFace IR-101 (`aimids_adaface_ir101_child_ft.onnx` default, falling back to `aimids_adaface_ir101_ft.onnx`, 512-d, `0.45` weight), concatenates and L2-normalizes to 1024-d, scores per-face quality in `[0.25, 1.0]`, and optionally extracts apparent age + male probability (`est_age`, `est_gender` via single `genderage.onnx` pass) and masked upper-face embedding (`peri_vec`). Automatically falls back to `antelopev2` → `buffalo_l` if custom ONNX weights are missing.
  * **`antelopev2` (`face_engine_antelopev2.py`, 512-d)**: InsightFace Glint360K ResNet-100 with optional Flip-TTA (`AIMIDS_TTA=1`).
  * **`aimids_ft` (`face_engine_adaface_ft.py`, 512-d)**: Drop-in custom ONNX backbone configured via `AIMIDS_ONNX_PATH` (defaults to `aimids_adaface_ir101_child_ft.onnx` → `aimids_adaface_ir101_ft.onnx`; also supports `aimids_scratch_ir50_crossage.onnx`).
  * **`buffalo_l` (`face_engine.py`, 512-d)**: Lightweight fallback ArcFace ResNet-50 engine.
* **Vector Storage & Search (`Arc face/store.py` + `calibration.py`)**:
  * **SQLite + Per-Model FAISS (`IndexIDMap(IndexFlatIP)`)**: Every embedding is tagged with `faces.model`, isolating `512`-d and `1024`-d indexes strictly per engine. Multiple photos per person are combined into a quality- and inverse-age-density-weighted centroid.
  * **No Score Cutoff & Optional Investigative Filters**: Always returns a ranked Top-$k$ shortlist (`k=1..50`, default `10`, `/demo` offers `Top 5/10/20/50`, `min_sim=-1.0`) labeled with confidence tiers (`STRONG`, `possible`, `weak`) so severe 15–25+ year child-to-adult matches are never silently hidden, with optional `gender` (`male`/`female`), `min_age`, and `max_age` filters (`OpenSetCalibrator` scales automatically to filtered `n_eff_gal`).
  * **Calibration v3 (`SCHEMA_VERSION_V3 = 3`, Default for `aimids_crossage`) & v2 (`SCHEMA_VERSION = 2`, Default for `antelopev2` & `fromscratchv2`)**: Automatically activates when `Arc face/pretrained/calib_<model>.npz` exists:
    1. **Cross-Age v3 Child-Gated Stack (`aimids_crossage`)**: Stores optional `est_age`, `est_gender`, and `peri_vec` in SQLite, runs per-branch `LEACE + rSVD5` age erasure (`LeaceSubspaceTransform`) + unclamped `WeightedASNormScorer` (`LAG_ADULT 600`, `top_k=40`) + 2-branch `MultiBranchBosarisQMag` + `1/M` Mean-LSE pooling, soft-blends `S_close` and `S_xage` via `ChildDetector(l2_reg=0.002)` + `compute_px(probe_adult_tau=0.75, probe_adult_power=1.5)` (`known_age < 15` override), uses zero-copy coarse-to-fine FAISS shortlisting (`n_active > 3000`) for sub-15 ms latency at 25K, and re-ranks Top-50 candidates with `peri_vec` (`w_peri=0.10`), while keeping raw SQLite embeddings and 1:1 `/api/verify-id` untouched.
    2. **Cross-Age Subspace Projection + Quality-Aware LLR (`v2` path for `antelopev2` / `fromscratchv2`)**: Lazily projects vectors orthogonal to the top-5 young-vs-adult shift directions (`proj_basis`), normalizes against **600 adult faces (`LAG_ADULT`)**, and blends centroid + best single photo via `c_llr + 0.35 * max(0, p_llr - c_llr)`.
    3. **Gallery-Size Adaptive Open-Set Tiers**: Adapts `STRONG` (~1% stranger FP target) and `possible` (~8% target) thresholds across `N = 1 .. 25,050` using empirical stranger max-score distributions + GPD tail scaling (`p_nonmate`), plus background standout `z_bg` and non-gating `advisory_flags`.
  * **Automatic Cosine Fallback**: Uncalibrated engines (e.g. `buffalo_l` or a custom ONNX without a matching `calib_*.npz`) cleanly fall back to `max(best_photo_sim, centroid_sim)` with fixed `STRONG` ($\ge 0.36$), `possible` ($\ge 0.26$), and `weak` ($< 0.26$) tiers.
* **Egyptian ID Reader & Liveness (`OCR_Egyptian_ID-main/`)**:
  * 3-stage YOLO pipeline (`best.pt`, `detect_odjects.pt`, `detect_id_new.pt`) for card detection, field localization, 14-digit OCR/validation, demographic decoding, and 25% padded ID portrait cropping.
  * MiniFASNet (V2 + V1SE) anti-spoofing liveness checker (`liveness.py`, lazily loaded on first `/api/verify-id` call) enforcing live capture and **20%–55%** face framing height.
* **Photo Quality Gatekeeper (`Arc face/photo_quality.py`)**: Checks blur, resolution, and pose angle, and generates numbered group-photo previews in `uploads/previews/` (auto-cleaned after 1 hour).

---

## Getting Started

### 1. Setup & Installation (Windows PowerShell, Python 3.10)
```powershell
git clone https://github.com/anasnasef3-ui/AI-MIDS.git
cd AI-MIDS
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```
* **Optional CUDA GPU Acceleration**: Install `onnxruntime-gpu==1.20.2` with `--no-deps` (keeps `numpy<2` compatible with `faiss-cpu`, `insightface`, and `torch`). On Windows, `ensure_cuda_dll_paths()` automatically registers bundled CUDA 12 / cuDNN 9 DLLs from `torch\lib` and falls back to CPU if CUDA is unavailable.
* **Optional Custom ONNX Weights (>100 MB, excluded from GitHub)**:
  * To run the default `aimids_crossage` engine, place `aimids_adaface_ir101_child_ft.onnx` (or legacy `aimids_adaface_ir101_ft.onnx`) inside `Arc face\pretrained\`.
  * To run the from-scratch `IR-SE-50` model, place `aimids_scratch_ir50_crossage.onnx` inside `Arc face\pretrained\` and set `AIMIDS_ENGINE=aimids_ft` + `AIMIDS_ONNX_PATH`.
  * Without the custom `.onnx` file, `api.py` automatically falls back to **`antelopev2` + Calibration v2** (`calib_antelopev2.npz` is included in the repo).

### 2. Running the Server & Demo UI
```powershell
$env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```
* Interactive Swagger API docs: **`http://127.0.0.1:8000/docs`**
* Built-in 3-tab Demo UI (Search/Register, Egyptian ID + Live Webcam Framing/Liveness, Database Manager): **`http://127.0.0.1:8000/demo`**

To run against the prebuilt 5-dataset **v3** demo database (`5,320` people, `22,527` photos; `89.03%` R1 / `93.35%` T10 across `9,188` held-back probes):
```powershell
$env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
$env:AIMIDS_DB_PATH="demo_v3_crossage.db"
$env:AIMIDS_DEMO_WORK_DIR="demo_v3_work"
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

### 3. Environment Variables & Limits

| Variable | Default | Purpose |
|---|---|---|
| `AIMIDS_ENGINE` | `aimids_crossage` | Active face engine (`aimids_crossage`, `antelopev2`, `buffalo_l`, `aimids_ft`); auto-falls back if missing |
| `AIMIDS_TTA` | `1` | Horizontal Flip Test-Time Augmentation (`1` = on, `0` = off) |
| `AIMIDS_USE_GPU` | `1` | Use CUDA GPU when available (`0` forces CPU) |
| `AIMIDS_DB_PATH` | `Arc face\aimids.db` | SQLite database file path |
| `AIMIDS_CALIB_DIR` | `Arc face\pretrained\` | Optional override directory for `calib_<model>.npz` bundles |
| `AIMIDS_DEMO_WORK_DIR` | *(empty)* | Optional base folder for `/api/demo/probes/*` (`manifest.json`, `summary.json`, probe images) |
| `AIMIDS_ONNX_PATH` | *(empty)* | Explicit path to custom `.onnx` backbone when `AIMIDS_ENGINE=aimids_ft` (auto-resolves `calib_<stem>.npz`) |
| `AIMIDS_ALLOWED_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Allowed browser CORS/Origin list for write requests |

**Safety Limits (`api.py`)**: Max upload **15 MB**, max image **20 megapixels**, `k` in `1..50`, `Host` pinned to `127.0.0.1`/`localhost`, and cross-site write requests (`POST`/`PUT`/`PATCH`/`DELETE`) require an allowed `Origin`.

---

## REST API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/` | `GET` | Health check: active `engine`, `calibration` (`calibrated`/`cosine_fallback`), `tta`, `gpu`, `asnorm_active`, and DB stats |
| `/api/stats` | `GET` | Counts of `people`, `photos`, and indexed photos per `model` |
| `/api/persons` | `GET` / `POST` | List registered persons / create a new person (`name`, `notes`) |
| `/api/persons/{id}` | `GET` / `DELETE` | Fetch person + relative `photo_url`s / delete person from SQLite, FAISS, and disk |
| `/api/persons/{id}/photos` | `POST` | Register a photo (quality checked; multi-face photos return `choose_face` + numbered `preview_url`) |
| `/api/photos/{face_id}` | `GET` | Serve a registered face JPEG |
| `/api/preview/{filename}` | `GET` | Serve a numbered group-photo preview (`#0`, `#1`, ...) |
| `/api/search` | `POST` | Search missing persons (`k=1..50`, optional `gender`, `min_age`, `max_age` filters; single or group photo). Returns ranked Top-$k$ hits with `verdict`, `tier`, `match_source`, `similarity`, plus calibrated `calibrated_llr`, `match_prob`, `p_nonmate`, `z_bg`, and `advisory_flags` |
| `/api/verify-id` | `POST` | Verify Egyptian ID card image against live selfie with mandatory liveness (`ACCEPT`, `REVIEW`, `REJECT`, `RETRY_CARD`, `RETRY_SELFIE`, `REJECT_SPOOF`) |
| `/api/verify-id/check-framing` | `POST` | Lightweight SCRFD framing check (`20%–55%` height + centering) for live webcam capture |
| `/demo` | `GET` | Serves the 3-tab demo web UI (`demo_page.html`) |
| `/api/demo/probes/{path}` | `GET` | Serves held-back demo probe images, `manifest.json`, and `summary.json` |

---

## Verified Benchmarks

### 1. Wave 3B Pediatric Backbone + Calibration v3 Two-Case Suite (`2,814` IDs, Zero Leakage)
Zero-shot evaluation across `2,814` deduplicated subjects (disjoint from all `1,113` pediatric training/val IDs, `LAG`, and `CACD`), comparing the promoted **`W3B_3` (`antelopev2` + `aimids_adaface_ir101_child_ft.onnx` + v3 stack)** against the prior `aimids_crossage` v2 baseline:

| Configuration | `Long Child -> Adult` R1 / T10 (`STRONG`) | `0–4y` R1 | `5–9y` R1 | `10–14y` R1 | `FG-NET` R1 | `ECAF` R1 | `CAF` R1 | `Close-Child` / `Long-Adult` R1 | Adult Strangers (`200`) / Latency |
|---|---|---|---|---|---|---|---|---|---|
| **`aimids_crossage` v3 (Promoted)** | **74.63%** / **86.55%** (**25.49%**) | **43.68%** | **47.21%** | **78.72%** | **90.64%** | **77.80%** | **77.76%** | **90.62%** / **94.57%** | **1.0%** / **1.0%** \| `13.97` ms |
| **`aimids_crossage` v2 (Prior Baseline)** | 65.48% / 82.11% (23.05%) | 25.86% | 31.04% | 70.86% | 86.70% | 69.35% | 71.75% | **90.62%** / **94.67%** | **1.0%** / **1.0%** \| `9.90` ms |

*(Paired exact McNemar gain: **`+9.15%`** over v2 baseline and **`+4.56%`** over `W2_fast_no_emd_ref` with `p = 2.28e-72`; held-out combined `C_llr = 0.1840`.)*

### 2. Unified 3-Engine Full-Pipeline Evaluation (`full_pipeline_eval.py`, Calibration v2)
Evaluates **`aimids_crossage`**, **`antelopev2`**, and **`fromscratchv2`** (`IR-SE-50` trained 100% from random weights on `WebFace4M` + cross-age data) under **identical Calibration v2 settings** on a single deduplicated 5-dataset gallery (**2,806 people / 6,607 gallery photos / 7,714 mated probes + 200 unseen strangers**, excluding all `LAG`, `CACD`, and calibration-fit identities; GPU + Flip-TTA, `0` failed detections, `24/24` cache parity `min_cos >= 0.9999998`):

| Engine (`Stage 1` Smoke / `Stage 3` Live HTTP Parity) | Fair-4 Datasets (`no CAF`, `6,506–6,507`) v2 R1 / T10 *(v1 R1)* | All-5 Datasets (`7,713–7,714`) R1 / T10 | `FG-NET` (`463`) R1 / T10 | `ECAF` (`3,752`) v2 R1 / T10 *(v1 R1)* | `CAF` (`1,207`) R1 / T10 | `AgeDB` (`924`) R1 / T10 | `CALFW` (`1,368`) R1 / T10 | Stranger FP (`STRONG` / `Poss+`) | Query / HTTP Latency |
|---|---|---|---|---|---|---|---|---|---|
| **`aimids_crossage`** (`30/30` S1, `30/30` S3 `0.0` diff) | **80.39%** / **91.59%** *(73.96%)* | **79.47%** / **90.42%** | **93.74%** / **98.27%** | **70.42%** / **87.90%** *(59.70%)* | **74.48%** / **84.26%** | **95.35%** / **97.29%** | **93.13%** / **94.81%** | **1.00%** / **5.50%** | `15.57` / `136.99` ms |
| **`antelopev2`** (`30/30` S1, `30/30` S3 `0.0` diff) | 79.99% / 90.84% *(73.68%)* | 79.02% / 89.56% | 92.66% / 96.33% | 70.07% / 86.78% *(59.22%)* | 73.82% / 82.85% | 94.70% / 96.86% | 92.98% / 94.66% | **1.00%** / 6.00% | `13.72` / `110.77` ms |
| **`fromscratchv2`** (`30/30` S1, `30/30` S3 `0.0` diff) | 66.20% / 81.99% *(57.27%)* | 65.34%\* / 81.04%\* | 85.96% / 94.82% | 48.56% / 71.75% *(33.34%)* | 60.73%\* / 76.06%\* | 89.18% / 95.35% | 92.39% / 94.66% | **1.00%** / 7.00% | `14.11` / `83.90` ms |

*\*`CAF` was included in `fromscratchv2` Stage 2 training, so **Fair-4** (`FG-NET`, `ECAF`, `AgeDB`, `CALFW`) is the primary fair 3-way metric. Paired exact McNemar: `aimids_crossage` vs `antelopev2` is `+0.40%` on Fair-4 R1 (`p=0.1223`, NS; `+0.75%` Top-10), while both lead `fromscratchv2` by `+14.19%` / `+13.79%` (`p < 1e-208`).*

### 3. Strict Single-Dataset Verification & Paper Protocols (`Arc face/strict_eval.py --include-paper-protocols`, 2026-12-02)
Full official protocols comparing promoted **`aimids_crossage` (`antelopev2` + `aimids_adaface_ir101_child_ft.onnx`)** vs **`antelopev2`** (no `--limit`, strict out-of-fold 1:1 thresholds, `CACD` + duplicate + `LAG` cohort exclusion, `0` failed detections, `32/32` live cache parity):

| Benchmark | Metric | `aimids_crossage` (`child_ft`) | `antelopev2` | McNemar (`p`) |
|---|---|---|---|---|
| **Official AgeDB-30** (`6,000` pairs) | 1:1 Acc | 98.27% | **98.33%** | `-0.07%` (`p=0.424`, NS) |
| **Official CALFW** (`6,000` pairs) | 1:1 Acc | 96.00% | **96.07%** | `-0.07%` (`p=0.219`, NS) |
| **FG-NET LOO** (`82` IDs / `1,002` imgs) | Raw 1-NN R1 / T10 | **97.21%** / **99.30%** | 96.51% / **99.30%** | **`+0.70%`** (`p=0.0391`, **SIG**) |
| **FG-NET strict child** (`74` IDs / `463` probes) | Raw / Cal R1 | **96.76%** / **96.76%** | 96.33% / 95.68% | `+0.43%` raw (`100.0%` raw T10) |
| **CAF `fully_unseen`** (`225` IDs / `965` probes) | Raw / Cal R1 | **91.40%** / **91.30%** | 87.98% / 87.98% | **`+3.32%`** cal (`p=6.68e-08`, **SIG**) |
| **ECAF Official `model_strict`** (`605` IDs / `3,658` probes) | Raw / Cal R1 (`Cal T10`) | **86.91%** / **88.76%** (**95.82%**) | 80.95% / 84.42% (93.63%) | **`+4.34%`** cal (`p=1.32e-27`, **SIG**) |
| **ECAF 1:1 Adult–Child** (`6,000` pairs) | 10-Fold Acc (TAR@1%) | **94.80% ± 1.46%** (**88.63%**) | 93.03% ± 1.52% (82.77%) | **`+1.77%`** (`p=1.77e-16`, **SIG**) |
| **ECAF 1:1 Child–Child** (`2,000` pairs) | 10-Fold Acc (TAR@1%) | **94.85% ± 1.57%** (**89.30%**) | 93.80% ± 1.90% (87.70%) | **`+1.05%`** (`p=0.00010`, **SIG**) |

*(Compare published paper baselines: MTLFace TPAMI 2023 FG-NET LOO **95.00%**, ECAF 1:1 Adult–Child **93.73%**, Child–Child **92.15%**; Deb et al. FG-NET LOO **95.91%**. In standalone Colab benchmarks, `fromscratchv2` IR-SE-50 achieved **95.81%** AgeDB-30, **95.08%** CALFW, **91.96%** LAG, **97.57%** YLFW, and **90.93%** FG-NET R1 / **98.16%** T10 with `1.000000` ONNX parity.)*

### 4. Large-$N$ Scaling ($1\text{K} \to 25\text{K}$), TinyFace 1:N & `genderage` Audit (`Arc face/scale_eval.py`, 2026-12-03)
Expands the `2,832`-ID Two-Case gallery with `UTKFace` single-photo distractors (`D:\GRAD\Assets\UTKFace\`) and evaluates `TinyFace` (`D:\GRAD\Assets\TinyFace\`, ~20×16 px) using `W3B_3_ant_plus_child_ft_Phase3_25K` + zero-copy coarse-to-fine FAISS shortlisting (`n_active > 3000`, `0` parity mismatches):

| Gallery $N$ (`Photos`) | `Long Child -> Adult` (`6,489`) R1 / T10 / T50 | `Long Adult -> Adult` (`2,192`) R1 / T10 | `calfw_200` Stranger `STRONG` FP | `UTKFace` Non-Dup (`<0.55`) `STRONG` FP | Median CPU Latency |
|---:|---|---|---|---|---|
| `1,000` (`4,451`) | **78.86%** / **88.64%** / **92.41%** | **94.87%** / **95.89%** | **0.00%** | **1.61%** (`0–12y` 3.21%) | `5.77` ms |
| `2,832` (`12,588`) | **75.57%** / **86.62%** / **90.88%** | **94.66%** / **95.26%** | **1.00%** | **0.56%** (`0–12y` 0.20%) | `10.88` ms |
| `5,000` (`14,756`) | **67.79%** / **85.58%** / **89.97%** | **93.75%** / **95.16%** | **1.50%** | **1.15%** (`0–12y` 2.39%) | `10.04` ms |
| `10,000` (`19,756`) | **59.10%** / **83.43%** / **88.55%** | **92.02%** / **95.03%** | **3.00%** | **0.78%** (`0–12y` 2.23%) | `11.02` ms |
| `25,000` (`34,756`) | **46.54%** / **79.46%** / **86.44%** | **88.82%** / **94.89%** | **4.00%** (`0.00%` `<0.55`) | **0.51%** (`0–12y` **1.27%**, adults **0.00–0.63%**) | **`14.93` ms** |

* **TinyFace 1:N (`3,728` probes vs `155,997` gallery IDs, tiny-crop fallback)**: `aimids_crossage` **69.37%** raw R1 (**68.88%** v3 R1 / **72.51%** T10) vs `antelopev2` **67.36%** R1 (`+2.01%`). *(Strict SCRFD-detected subset `53,997` gallery IDs: **67.89%** raw / **67.49%** v3 vs `antelopev2` **66.41%**).*
* **`genderage.onnx` UTKFace Audit (`23,696` faces)**: Overall Age MAE **10.33y**, Gender Accuracy **85.63%** (`0–9y` MAE **16.20y** / gender **59.50%**; `20–69y` MAE **7.56–10.07y** / gender **91.53%–93.50%**).
* **FPIR Fix (`W3B_3_ant_plus_child_ft_Phase3_25K` vs baseline diagnosis in `fpir_diagnosis.json`)**: `30.10%` (`602/2,000`) of raw UTKFace stranger probes have an unlabeled same-person duplicate (`cos >= 0.55`) in UTKFace distractors (leaving `29.70%` unfiltered UTK FPIR at 25K); similarly, all `8` raw `calfw_200` hits at 25K are cross-dataset celebrity overlaps (`>=0.60` cos, `0.00%` on `<0.55` clean pairs). After tightening `ChildDetector(l2_reg=0.002)` + `compute_px(probe_adult_tau=0.75, probe_adult_power=1.5)` and widening `OpenSetCalibrator` `n_grid` to `25,050` (`700` disjoint non-mate probes, `547` dup pairs masked), clean `<0.55` `STRONG` FPIR at `N=25K` dropped from **`19.75% -> 1.27%`** on `0–12y` children and **`6.37% -> 0.51%`** overall, while coarse-to-fine shortlisting sped up 25K CPU search **`57.56 -> 14.93 ms/q`** (`3.86x`).

---

## Running Tests & Evaluations

```powershell
$env:OMP_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"

# 1. Calibration v2/v3 unit & integration tests (12/12, offline)
python "Arc face\test_calibration.py"

# 2. Strict evaluation guard, paper-protocol & metric tests (16/16, offline)
python "Arc face\test_strict_eval.py"

# 3. Large-N scaling & TinyFace evaluation unit tests (8/8, offline)
python "Arc face\test_scale_eval.py"

# 4. Full-pipeline evaluation unit tests (7/7, offline)
python "Arc face\test_full_pipeline_eval.py"

# 5. End-to-end FastAPI integration suite (80/80; requires local private test fixtures)
python test_api_endpoints.py

# 6. Full 3-engine calibrated GPU pipeline benchmark (requires local datasets)
python full_pipeline_eval.py --engines aimids_crossage,antelopev2,fromscratchv2

# 7. Strict paper protocols (FG-NET LOO, ECAF 1:1) & 25K scaling / TinyFace benchmarks
python "Arc face\strict_eval.py" --include-paper-protocols
python "Arc face\scale_eval.py" --batch-size 32

# 8. Rebuild v3 cross-age or v2 calibration bundles
python "Arc face\build_v3_crossage_bundle.py"
python "Arc face\calibrate_thresholds.py" --cohort-source lag --skip-ab

# 9. Standalone Egyptian ID + live webcam verification
python "OCR_Egyptian_ID-main\id_verify.py" ID.jpg
```

---

## Repository Structure

```text
AI-MIDS/
├── README.md                          # Project documentation & setup guide
├── requirements.txt                   # Python dependencies (numpy<2)
├── api.py                             # FastAPI backend server
├── demo_page.html                     # 3-tab demo web UI served at GET /demo
├── demo_setup.py                      # Builds/resumes demo SQLite gallery & held-back probes
├── demo_eval.py                       # Evaluates held-back demo probes against running API
├── full_pipeline_eval.py              # Unified 3-engine, 5-dataset calibrated pipeline evaluator
├── test_api_endpoints.py              # Full FastAPI integration test suite (80 checks)
├── uploads/                           # Runtime uploaded photos & temporary group previews
├── Arc face/
│   ├── face_engine.py                 # buffalo_l engine + Windows CUDA DLL registration
│   ├── face_engine_antelopev2.py      # Glint360K ResNet-100 engine (Flip-TTA)
│   ├── face_engine_adaface_ft.py      # Custom ONNX engine (aimids_ft / fromscratchv2)
│   ├── face_engine_custom.py          # Default 1024-d dual-branch engine (aimids_crossage + est_age/peri_vec)
│   ├── store.py                       # SQLite + per-model FAISS + Calibration v2/v3 routing
│   ├── calibration.py                 # Calibration v2 & Cross-Age v3 stack (LEACE+rSVD5, AS-Norm, BOSARIS+QMag, ChildDetector, OpenSet, COVE)
│   ├── build_v3_crossage_bundle.py    # Offline v3 calib_aimids_crossage.npz builder
│   ├── calibrate_thresholds.py        # Offline v2 calibration bundle fitter
│   ├── photo_quality.py               # Photo quality gatekeeper & multi-face preview drawer
│   ├── bench_datasets.py              # Dataset loaders, NFKD/alias dedup & leakage filters
│   ├── strict_eval.py                 # Strict full-protocol + FG-NET LOO & ECAF 1:1 evaluator
│   ├── scale_eval.py                  # 1K->25K gallery scaling, UTKFace FPIR, genderage & TinyFace evaluator
│   ├── evaluate.py                    # Legacy single-dataset evaluation CLI
│   ├── test_calibration.py            # Calibration v2/v3 unit tests (12 checks)
│   ├── test_strict_eval.py            # Strict evaluator unit tests (16 checks)
│   ├── test_scale_eval.py             # Scale evaluator unit tests (8 checks)
│   ├── test_full_pipeline_eval.py     # Full-pipeline unit tests (7 checks)
│   ├── pretrained/                    # v2/v3 calib_*.npz/.json bundles (+ place custom .onnx here)
│   ├── bench_results/                 # Strict, scaling (`scale/`), & full-pipeline JSON/CSV benchmark reports
│   └── archive/                       # Superseded historical scripts
└── OCR_Egyptian_ID-main/
    ├── utils.py                       # 3-stage YOLO Egyptian ID reader & 14-digit validator
    ├── id_verify.py                   # ID card vs. selfie verification pipeline
    ├── liveness.py                    # MiniFASNet anti-spoofing & 20%–55% framing checker
    ├── best.pt                        # YOLO ID card detector weights
    ├── detect_odjects.pt              # YOLO ID field detector weights
    └── detect_id_new.pt               # YOLO 14-digit OCR weights
```
