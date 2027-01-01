---
title: Paris 2024 Olympics Analytics & AI Studio
emoji: 🏅
colorFrom: blue
colorTo: yellow
sdk: gradio
sdk_version: 6.34.0
python_version: "3.13"
app_file: app.py
short_description: Paris 2024 analytics, 8-model AI studio & W&B MLOps
pinned: false
---

# Paris 2024 Olympics — Analytics, Multi-Task AI Studio & W&B MLOps

End-to-end **Paris 2024 Olympic Summer Games** executive analytics, 3-model predictive AI studio, and **Weights & Biases (W&B)** MLOps platform built with **Gradio 6**.

> **Zero-Leakage Guarantee:** All predictive models train strictly on pre-Games features (demographics, entry slates, delegation structure, coaching provenance, officiating presence, and competition schedules). All post-Games medal, rank, and result columns are explicitly excluded.

## Execution Plan Status

- [x] **Step 1:** Data Cleaning & Enrichment (`paris-2024-clean-dataset:v3-step1-final`, 10 processed Parquet tables)
- [x] **Step 2:** Analysis & Reusable Visuals (5 full-viewport `100vh` editorial analytics tabs)
- [x] **Step 3:** Multi-Task ML Suite, Explainability & W&B Model Registry (3 production models registered in W&B 0.32)
- [x] **Step 4:** Gradio 6 AI Predictor Studio (4 interactive modes) & Live W&B Monitoring / PSI Drift Engine
- [x] **Step 5:** Automated Test Suite, Hugging Face Spaces-Ready Docs & Timed Demo Script

---

## Live Architecture

```text
data/raw (58 CSVs)
   └──► Step 1: Data Pipeline ──► data/processed/parquet/ (10 tables)
                                     │
                                     ├──► Tabs 1–5: Executive Analytics (100vh Bento, <5ms JS tabs)
                                     ├──► Task 1: Athlete Medal Ensemble v2 + Conformal + TreeSHAP + Counterfactuals
                                     ├──► Task 2: 45-Sport Archetype Atlas + 11,113-Athlete Olympic Twin Matcher
                                     └──► Task 3: 206-NOC Delegation Forecaster + OOF Overperformance Index
                                            │
                                            ├──► Page 6: AI Predictor & Studio (4 Sub-Tabs)
                                            └──► Page 7: W&B MLOps & Monitor (Dual-Sink JSONL + Live W&B + PSI/KS Drift)
```

---

## Verified ML Benchmark Suite

### Task 1 — Athlete Medal Predictor (Classification · 11,113 Athletes × 48 Raw Pre-Games Features)

Deterministic 3-way stratified split: **68% Train (7,556) / 16% Cal (1,778) / 16% Sealed Test (1,779)**; base rate **18.49%**.

#### 5-Fold Stratified CV Baselines (v2 Pre-Games Features, Train Split)

| Model Family | CV PR-AUC | CV ROC-AUC | Brier | LogLoss | ECE | F1* | Lift@10% | Precision@10% |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **CatBoost** | **0.7756 ± 0.0161** | **0.8934** | **0.0811** | **0.2804** | 0.0316 | **0.6992** | **4.98×** | **91.9%** |
| Random Forest | 0.7613 ± 0.0139 | 0.8860 | 0.0882 | 0.3017 | 0.0561 | 0.6884 | 4.88× | 90.2% |
| LightGBM | 0.7604 ± 0.0161 | 0.8862 | 0.0841 | 0.2894 | 0.0327 | 0.6853 | 4.85× | 89.5% |
| XGBoost | 0.7107 ± 0.0086 | 0.8680 | 0.0943 | 0.3164 | 0.0362 | 0.6474 | 4.45× | 82.3% |
| Logistic Regression | 0.4560 ± 0.0269 | 0.7804 | 0.1261 | 0.3990 | **0.0174** | 0.4903 | 2.81× | 51.9% |

#### Promoted Champion — Calibrated Ensemble v2 (`90% CatBoost + 5% LightGBM + 5% XGBoost`, 1.90 MB)

Tuned via 24 named W&B Bayesian sweep trials (`catboost`: `0.7945` CV, `lgbm`: `0.7730`, `xgb`: `0.7699`). Post-hoc calibrated via explicit monotonic `PostHocCalibratedModel` (isotonic regression, `thr = 0.2800`).

| Evaluation Protocol | PR-AUC | ROC-AUC | Brier | ECE | F1 | Lift@10% | Notes |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Sealed Test (v1 baseline, LGBM)** | 0.7411 | 0.8945 | 0.0864 | 0.0156 | 0.6472 | 4.50× | Previous 30-feature v1 model |
| **Sealed Test (v2, Ensemble Raw)** | 0.8270 | 0.9250 | 0.0685 | 0.0233 | 0.7360 | 5.23× | **+8.6 pp PR-AUC vs v1** |
| **Sealed Test (v2, Calibrated)** | **0.8028** | **0.9225** | **0.0677** | **0.0108** | **0.7358** | **5.16×** | **ECE reduced to 0.0108** |
| Unseen Cohorts (`StratifiedGroupKFold`) | 0.3846 | 0.6823 | 0.1500 | 0.0929 | — | — | Up from 0.3428 in v1 |

- **Exact Weighted TreeSHAP Audit:** `max_additivity_error = 5.03 × 10⁻⁷` (`lgbm`: `1.3e-14`, `catboost`: `1.1e-14`, `xgb`: `7.7e-6`). Top drivers: Country (NOC) base rate, NOC share of sport field, max team roster size, profile bio richness, log podium exposure.
- **Mondrian Split Conformal (`α = 0.10`):** Cal empirical coverage **90.6%** / Sealed Test coverage **83.2%** (tier split: `556` confident medallists, `258` uncertain/toss-up, `965` confident non-medallists). *Transparency note:* isotonic calibration fit on Cal introduces slight optimism on Cal quantiles relative to Test, surfaced directly in Page 7's Governance table.
- **Key Storytelling Finding (Legend Presets):** Model gives **Simone Biles (USA)** `87.0%`, **Imane Khelif (ALG)** `21.9%` (`Confident Medallist`), **Léon Marchand (FRA)** `21.9%` (`Confident Medallist`), **Novak Djokovic (SRB)** `18.0%`, **Armand Duplantis (SWE)** `11.1%` (`Uncertain / Toss-Up`), and **Kaylia Nemour (ALG)** `4.9%` — demonstrating why pre-Games tabular features without world-championship rankings miss breakthrough upsets!

---

### Task 2 — 45-Sport Archetype Atlas & Olympic Twin Matcher (Unsupervised · 0.55 MB)

Uses **12 strictly 100%-coverage pre-Games features** across all 45 disciplines (avoiding the 30/45 missing-height trap; a separate 14-sport Biometric toggle displays Height × Age). Winner: **K-Means (`k = 4`, balanced `min ≥ 4` sports, Silhouette `0.2143`, ARI stability `0.5211`)** — plus missing-height-aware masked distance across all **11,113 athletes**.

| Cluster | Archetype Name | Sports | Avg Age | Avg Team % | Avg Window |
| :---: | :--- | ---: | ---: | ---: | ---: |
| 3 | **Arena Team Marathons** | 7 | 27.4y | 99.1% | 13.7d |
| 0 | **Youth & Judged Precision** | 10 | 24.7y | 38.5% | 6.5d |
| 2 | **Veteran Precision & Tactics** | 6 | 30.8y | 43.1% | 9.5d |
| 1 | **Endurance, Combat & Individual** | 22 | 26.7y | 34.1% | 7.1d |

---

### Task 3 — 206-NOC Delegation Medal Forecaster & Overperformance Index (Regression · 0.32 MB)

**5×5 Repeated Stratified CV** on 19 strictly pre-Games delegation features (zero medal/rank leakage). Promoted: **`blend(catboost_log1p 60% + rf_log1p 40%)`**.

| Model Family | RMSE | MAE | RMSLE | R² | Spearman ρ | Medalling F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Promoted Blend (CatBoost+RF)** | **7.8243** | **2.3158** | **0.4731** | **0.6964** | **0.8233** | **0.8601** |
| CatBoost (`log1p`) | 7.7702 | 2.2277 | 0.4769 | 0.7006 | 0.8210 | 0.8586 |
| Random Forest (`log1p`) | 8.0992 | 2.4693 | 0.4786 | 0.6747 | 0.8211 | 0.8601 |
| LightGBM (`log1p`) | 8.0320 | 2.4456 | 0.4817 | 0.6800 | 0.8159 | 0.8646 |
| Ridge (`log1p`) | 12.4912 | 2.8916 | 0.4729 | 0.2261 | 0.8241 | 0.8431 |
| Poisson GLM | 10.0649 | 3.0984 | 0.5946 | 0.4976 | 0.8056 | 0.6643 |
| Tweedie GLM | 11.8162 | 3.1168 | 0.5620 | 0.3075 | 0.8055 | 0.7448 |

- **80% Conformal Band:** `q80_log = 0.6062` from strictly out-of-fold log-residuals.
- **Top 5 "Punching Above Their Weight" Nations (OOF Z-Score):** DPR Korea `PRK` (6 vs 0.5, `+3.25σ`), Kenya `KEN` (11 vs 2.2, `+2.77σ`), Georgia `GEO` (7 vs 1.4, `+2.57σ`), IR Iran `IRI` (12 vs 2.9, `+2.53σ`), China `CHN` (91 vs 28.4, `+2.41σ`).

---

## Weights & Biases (W&B) Project & Model Registry Links

- **W&B Project:** `paris-2024-olympics-analytics-ai` — [Open Project](https://forge.coreweave.com/wandb/habdeselam-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris-2024-olympics-analytics-ai)
- **Dataset Artifact:** `paris-2024-clean-dataset:v3-step1-final`
- **Task 1 Champion (`athlete-medal-ensemble:v1`, `:production`):** [Promotion Run](https://forge.coreweave.com/wandb/habdeselam-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris-2024-olympics-analytics-ai/runs/8xe60mq9) · Registry `wandb-registry-model/athlete-medal-predictor`
- **Task 2 Sport Atlas (`sport-archetype-clusterer:v2`, `:production`):** [Promotion Run](https://forge.coreweave.com/wandb/habdeselam-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris-2024-olympics-analytics-ai/runs/gfn9wc8c) · Registry `wandb-registry-model/sport-archetype-atlas`
- **Task 3 Delegation Forecaster (`delegation-medal-forecaster:v1`, `:production`):** [Promotion Run](https://forge.coreweave.com/wandb/habdeselam-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris-2024-olympics-analytics-ai/runs/3h2ty5un) · Registry `wandb-registry-model/delegation-medal-forecaster`
- **Live Telemetry Monitor (`step4-live-monitoring`):** [Seeded Run](https://forge.coreweave.com/wandb/habdeselam-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris-2024-olympics-analytics-ai/runs/4vpce3o1)

---

## Quick Start & Local Run

```bash
pip install -r requirements.txt
cp .env.example .env          # Add WANDB_API_KEY, WANDB_ENTITY, WANDB_PROJECT
python app.py                 # Opens http://127.0.0.1:7860 (override via GRADIO_SERVER_PORT)
```

### Reproducing Pipelines & Tests

```bash
python scripts/prepare_data.py
python scripts/train.py --log-wandb --models logreg,rf,xgb,lgbm,catboost
python scripts/sweep.py --model-family lgbm --count 10
python scripts/sweep.py --model-family catboost --count 8
python scripts/sweep.py --model-family xgb --count 6
python scripts/promote_task1_ensemble.py
python scripts/train_clustering.py --log-wandb
python scripts/train_delegation.py --log-wandb
python scripts/seed_monitoring.py
python -m unittest discover -s tests -v
```

### Deploying to Hugging Face Spaces (1-Click)

1. Log in locally with a **Write** Hugging Face token (`python -c "from huggingface_hub import login; login()"`).
2. Run `python scripts/deploy_hf_space.py` (use `--dry-run` to inspect staged files first).
   - Creates/updates the public **Gradio 6.34.0 (Python 3.13)** Space `paris-2024-olympics-analytics-ai`.
   - Uploads only the clean allowlisted app bundle (all 8 `.joblib` bundles total ~9.1 MB, largest 3.5 MB — no LFS required).
   - Syncs `GRADIO_SERVER_NAME=0.0.0.0`, `GRADIO_SERVER_PORT=7860`, `WANDB_ENTITY`, `WANDB_PROJECT`, and `WANDB_API_KEY` (as a Space secret from `.env`).
   - Polls Space runtime until `RUNNING`.
3. All 7 pages (5 Analytics + AI Predictor Studio + W&B MLOps Monitor) boot ready.

## Demo Script

See [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) for a timed 4-minute presentation & screen-recording walkthrough.
