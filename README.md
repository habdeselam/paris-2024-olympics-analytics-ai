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

# Paris 2024 Olympics — Analytics, 8-Model AI Studio & W&B MLOps

[![Live App (Render)](https://img.shields.io/badge/Live_App-Render-0F766E)](https://paris-2024-olympics-analytics-ai.onrender.com)
[![Hugging Face Space](https://img.shields.io/badge/HF_Space-Static_Embed-D97706)](https://huggingface.co/spaces/habdeselam/paris-2024-olympics-analytics-ai)
[![W&B Project](https://img.shields.io/badge/MLOps-W%26B_0.32_(178_runs)-1D4ED8)](https://forge.coreweave.com/wandb/habdeselam-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris-2024-olympics-analytics-ai)
[![W&B Report](https://img.shields.io/badge/Executive_Report-Live_W%26B-0F2942)](https://forge.coreweave.com/wandb/habdeselam-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris-2024-olympics-analytics-ai/reports/Paris-2024-Olympics-%E2%80%94-Multi-Task-ML-&-MLOps-Executive-Report--VmlldzoxODQ5NDA1Nw==)
[![Tests](https://img.shields.io/badge/Tests-40%2F40_passing-16A34A)](#reproducing-pipelines--tests)

An end-to-end **Paris 2024 Olympic Summer Games** analytics platform, **8-model predictive AI studio**, and **Weights & Biases (W&B)** MLOps command center built with **Gradio 6.34** and **Python 3.13**.

> [!IMPORTANT]
> **Zero-Leakage Guarantee:** Every predictive model trains exclusively on pre-Games signals (demographics, entry slates, delegation structure, coaching provenance, officiating presence, biography text, and competition schedules). Post-Games medals, ranks, and result columns are explicitly excluded from training features, and sparse `weight_kg` (`97.2%` missing) is dropped rather than noisily imputed.

---

## Key Capabilities

- **Data Foundation (`58 → 10` Parquet):** Merges 12 core CSVs and 45 per-sport result CSVs (skipping `schedules_preliminary.csv`) into 5 main and 5 secondary Parquet tables — cutting disk size from `17.23 MB` to `4.21 MB` (`4.1×` smaller) and load time from `406 ms` to `63 ms` (`6.4×` faster).
- **5 Cross-Filtered Analytics Tabs:** Full-viewport (`100vh`) editorial dashboards synced across 6 global slicers (Country, Sport, Event Format, Age Group, Division, Medal Type):
  1. **Overview:** KPI summary (`11,113` athletes, `206` NOCs, `1,044` medals, `45` sports, `329` events) & toggleable Top 10 standings.
  2. **Countries & World Map:** Choropleth medal map, athlete-to-medal efficiency scatter (Log/Linear), efficiency ranking & continental totals.
  3. **Athletes & Profiles:** Instant Olympian search & dossier cards, sport-by-sport age distributions & Gender Parity Audit (`49.1% F / 50.9% M`).
  4. **Sports & Results:** `21,316` unified stage results, medal parity, `1,342` active teams & `504` cleaned IRM disruption flags (`DNF`/`DNS`/`DSQ`).
  5. **Venues & Schedule:** Interactive map of `35` venues (Paris, Île-de-France, regional France, Tahiti), 19-day Gantt timeline (`3,887` sessions), peak-load heatmap & weather cancellations.
- **AI Predictions Studio (Page 6):** Organized into **Simple Predict** (6 plain-English consumer tools) and **Analyst Lab** (calibrated ensemble, TreeSHAP, Head-to-Head Duel, 45-Sport Atlas & Olympic Twin Matcher).
- **W&B MLOps & Monitor (Page 7):** Live KPI strip, clickable 5-node lineage ribbon, `PSI/KS` input drift burst simulator, cross-task benchmark arena (`T1–T8`), live inference audit CSV export, live W&B Registry refresh & atomic `:production` verification, `wandb.alert` guardrails, and embedded live Executive Report.

---

## Architecture

```text
data/raw/ (58 Kaggle CSVs)
   └──► scripts/prepare_data.py ──► data/processed/parquet/ (5 main + 5 secondary tables)
                                      │  logged as paris-2024-clean-dataset:v3-step1-final
                                      │
        ┌─────────────────────────────┴─────────────────────────────────┐
        ▼                                                               ▼
  Analytics (Pages 1–5)                                     8 Zero-Leakage ML Models (models/*.joblib, 9.12 MB)
   • Overview & Global Filters                               • Simple Predict (6 tools): T3, T4, T5, T6, T7, T8
   • Countries, World Map & ROI                              • Analyst Lab: T1 Podium Scout + Duel, T2 Atlas + Twins
   • Athletes, Profiles & Parity                                        │
   • Sports, Teams & Stage Results                                      ▼
   • Venues Map & 19-Day Schedule                           Page 7: W&B MLOps & Monitor
                                                             • Hot path: logs/inference_events.jsonl (<1 ms)
                                                             • Cold path: async W&B thread + 8-model lineage
                                                             • PSI/KS drift alerts, Registry gate & rollback
```

---

## Verified 8-Model Benchmark Suite

All 8 production bundles total **`9.12 MB`** (largest: `nlp_sport_classifier.joblib`, `3.50 MB`). Deterministic splits hold sealed test sets untouched during hyperparameter sweeps.

| Task | Studio Tool | Mode | Algorithm | Protocol | Verified Headline Metric | Bundle |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| **T1** | Podium Scout & Duel | Analyst Lab | `90% CB + 5% LGBM + 5% XGB` (isotonic) | Sealed Test (`1,779`) | **PR-AUC `0.8028`** · ROC-AUC `0.9225` · ECE `0.0108` · Lift@10% `5.16×` | [8xe60mq9](https://forge.coreweave.com/wandb/habdeselam-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris-2024-olympics-analytics-ai/runs/8xe60mq9) |
| **T2** | 45-Sport Atlas & Twins | Analyst Lab | K-Means (`k=4`) + masked k-NN | `45` sports × `12` full cols | **Silhouette `0.2143`** · ARI stability `0.5211` | [gfn9wc8c](https://forge.coreweave.com/wandb/habdeselam-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris-2024-olympics-analytics-ai/runs/gfn9wc8c) |
| **T3** | Country Medals | Simple Predict | `60/40 CatBoost + RF` (`log1p`) | `5×5` Stratified OOF (`206` NOCs) | **Spearman `ρ = 0.8233`** · R² `0.6964` · RMSLE `0.4731` | [3h2ty5un](https://forge.coreweave.com/wandb/habdeselam-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris-2024-olympics-analytics-ai/runs/3h2ty5un) |
| **T4** | Road to Final | Simple Predict | `CatBoost + LightGBM` (Platt) | Sealed Test (event-grouped) | **ROC-AUC `0.8200`** · PR-AUC `0.7146` · ECE `0.0164` | [g2pxqfjq](https://forge.coreweave.com/wandb/habdeselam-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris-2024-olympics-analytics-ai/runs/g2pxqfjq) |
| **T5** | Match Winner (A vs B) | Simple Predict | Mirror `CatBoost + RF` (`23` A−B gaps) | Sealed Test (`21` sports) | **ROC-AUC `0.7011`** · Acc `64.9%` · exact `A%+B%=100%` | [jnzj7qw9](https://forge.coreweave.com/wandb/habdeselam-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris-2024-olympics-analytics-ai/runs/jnzj7qw9) |
| **T6** | Bio → Sport Fit | Simple Predict | `TF-IDF + Calibrated LinearSVC` | Sealed Test (`45` sports) | **Top-5 `92.6%`** · Top-3 `87.3%` · Top-1 `70.8%` | [7e9ie3r4](https://forge.coreweave.com/wandb/habdeselam-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris-2024-olympics-analytics-ai/runs/7e9ie3r4) |
| **T7** | Best Sport to Fund | Simple Predict | `CatBoost + LightGBM` (Platt) | Sealed Test (unseen NOCs) | **ROC-AUC `0.9002`** · PR-AUC `0.7136` · F1 `0.6437` | [opabbha8](https://forge.coreweave.com/wandb/habdeselam-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris-2024-olympics-analytics-ai/runs/opabbha8) |
| **T8** | Peak Age & Career | Simple Predict | Quantile `LGBM` + `CatBoost` curve | Sealed Test (`2024→2032`) | **MAE `3.17 yrs`** (`P25–P75`) · Curve **ROC-AUC `0.8631`** | [ts6rn06w](https://forge.coreweave.com/wandb/habdeselam-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris-2024-olympics-analytics-ai/runs/ts6rn06w) |

### Task Highlights

- **T1 Explainability & Calibration:** Exact weighted TreeSHAP (`max_additivity_error = 5.03 × 10⁻⁷`), Mondrian split conformal tiers (`α = 0.10`: `90.6%` Cal / `83.2%` Sealed Test empirical coverage), counterfactual levers respecting immutable traits, and `+8.6 pp` raw PR-AUC gain over the 30-feature v1 LightGBM baseline (`0.4560` Logistic Regression CV → `0.7756` CatBoost CV → `0.8028` calibrated Sealed Test).
- **T2 Full-Coverage Clustering:** Uses 12 strictly `100%`-coverage sport features across all 45 disciplines (avoiding the 30/45 missing-height trap); twin matcher computes missing-height-safe masked distance across all `11,113` Olympians.
- **T3 What-If Scenarios:** Simulates `Send +20% Athletes`, `Focus on Top Sports`, `Boost Coaching & Support`, `Host-Nation Effect`, and custom slider overrides with `80%` conformal bands (`q80_log = 0.6062`) and an out-of-fold overperformance Z-score index.
- **T6–T8 Applied Design:** *Bio → Sport Fit* helps prospective athletes discover a matching Olympic discipline from free-text hobbies/bios; *Best Sport to Fund* and *Peak Age & Career* support national funding prioritization and multi-cycle athlete planning (`Paris 2024 → LA 2028 → Brisbane 2032`) and scale directly to multi-Olympics datasets.

> [!NOTE]
> **Honest Limitation:** Without pre-Games world-championship rankings, breakthrough athletes can score conservatively (e.g., Kaylia Nemour scores `4.9%` in T1). This confirms the absence of post-Games leakage.

---

## Weights & Biases (W&B) MLOps Suite

Project: **`paris-2024-olympics-analytics-ai`** (`W&B 0.32`) — [Open Project](https://forge.coreweave.com/wandb/habdeselam-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris-2024-olympics-analytics-ai) · [Executive Report](https://forge.coreweave.com/wandb/habdeselam-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris-2024-olympics-analytics-ai/reports/Paris-2024-Olympics-%E2%80%94-Multi-Task-ML-&-MLOps-Executive-Report--VmlldzoxODQ5NDA1Nw==)

| Pillar | Implementation |
| :--- | :--- |
| **Named Experiment Tracking** | `178` explicitly named runs across 9 `job_type` buckets (`dataset-build`, `baseline-cv`, `classification-cv`, `regression-cv`, `clustering-eval`, `hpo-sweep`, `model-promotion`, `ct-gate`, `live-inference`). Enforced via `init_named_run()` in `src/mlops/wandb_registry.py` (raises `ValueError` on blank names, groups, or tags). |
| **Custom Metric Axes** | `configure_wandb_metrics()` registers hidden step axes (`iter/step`, `fold/step`, `monitor/step`) with `summary="max"` / `"min"` so boosting trees, CV folds, and live telemetry never collide. |
| **Rich Media & Tables** | Logs `wandb.Image` (SHAP bar/beeswarm/waterfall, PR-ROC, calibration, confusion matrices), `wandb.Html` (interactive Plotly PR curve), and `wandb.Table` (leaderboards, legend audits, gate decisions, live PSI logs). |
| **Bayesian Sweeps + Hyperband** | `13` named Bayesian sweeps (`83` trials) across Tasks 1, 4, 5, 6, 7, 8 with `early_terminate: hyperband` (`min_iter=2, eta=2`), fold streaming, and `--sweep-id` multi-agent scaling (`sjuxqv28` lifted LightGBM CV PR-AUC `0.7730 → 0.7879`). |
| **Artifacts & Lineage DAG** | Immutable `paris-2024-clean-dataset:v3-step1-final` (`10` Parquet tables + `data_dictionary.md`, `4.4 MB`) + all 8 model artifacts with MD5 content-addressable deduplication linking `Dataset → Runs → Models → Live Monitor`. |
| **8-Model Registry & Gate** | Org-level collections with `:production`, `:rollback` (Tasks 1–5), and `:staging`/`:challenger` aliases. Two-condition promotion gate (`Δ ≥ +0.005` **and** `ECE ≤ 0.02`; run `t0ukxdsk` rejected `Δ = 0` to protect `v1`), 1-command rollback, and optional `WANDB_PULL_MODELS=1` atomic startup pulls. |
| **Live Drift & `wandb.alert`** | Dual-Sink logger (`<1 ms` local JSONL + async W&B thread linking all 8 `:production` models) tracking input **PSI/KS** drift and firing deduplicated `WARN`/`INFO` alerts at `PSI ≥ 0.25` (15-min cooldown). |
| **Reports (`wandb-workspaces`)** | Programmatic live Executive Report embedding project charts, sweeps, and governance tables at one shareable URL. |

> [!TIP]
> **Intentionally Omitted:** `W&B Launch` (all tabular/TF-IDF models train locally in seconds–minutes without GPU job queues) and `W&B Weave` (no LLM API calls).

### Registry CLI

```bash
python scripts/manage_registry_promotion.py inventory
python scripts/manage_registry_promotion.py pull --verify-only
python scripts/auto_retrain_pipeline.py --demo-challenger
python scripts/manage_registry_promotion.py rollback --task task1
```

---

## Quick Start

```bash
pip install -r requirements.txt
cp .env.example .env          # Set WANDB_API_KEY (optional for offline mode), WANDB_ENTITY, WANDB_PROJECT
python app.py                 # Opens http://127.0.0.1:7860 (override via GRADIO_SERVER_PORT)
```

| Environment Variable | Required | Default | Purpose |
| :--- | :---: | :--- | :--- |
| `WANDB_API_KEY` | No | `""` | Enables live W&B sync, Registry queries, and alerts (falls back to local JSONL buffer when absent). |
| `WANDB_ENTITY` | No | `""` | W&B organization/entity slug. |
| `WANDB_PROJECT` | No | `paris-2024-olympics-analytics-ai` | Target W&B project name. |
| `WANDB_PULL_MODELS` | No | `0` | Set to `1` to pull and atomically verify all 8 `:production` bundles from W&B on startup. |
| `GRADIO_SERVER_NAME` | No | `127.0.0.1` | Host interface (`0.0.0.0` in Docker / Render). |
| `GRADIO_SERVER_PORT` | No | `7860` | Listening port (`PORT` takes precedence on Render). |
| `RENDER` | No | `false` | When `true`, mounts Gradio on FastAPI + Uvicorn with `/healthz`. |

---

## Reproducing Pipelines & Tests

```bash
# 1. Data cleaning & Parquet conversion
python scripts/prepare_data.py

# 2. Task 1 training, Bayesian sweeps & Champion promotion
python scripts/train.py --log-wandb --models logreg,rf,xgb,lgbm,catboost
python scripts/sweep.py --model-family lgbm --count 10
python scripts/sweep.py --model-family catboost --count 8
python scripts/sweep.py --model-family xgb --count 6
python scripts/promote_task1_ensemble.py

# 3. Tasks 2–8 model training
python scripts/train_clustering.py --log-wandb
python scripts/train_delegation.py --log-wandb
python scripts/train_advancement.py --log-wandb
python scripts/train_matchup.py --log-wandb
python scripts/train_sport_nlp.py --log-wandb
python scripts/train_investment.py --log-wandb
python scripts/train_career_age.py --log-wandb

# 4. Seed live monitoring, generate W&B Executive Report & run test suite (40/40 passing)
python scripts/seed_monitoring.py
python scripts/create_wandb_report.py
python -m unittest discover -s tests -v
```

---

## Deployment

- **Render Free Docker (Primary App Host):** Blueprint configured in [render.yaml](render.yaml) with [Dockerfile](Dockerfile) (`autoDeploy: true`, `/healthz` health check, `RENDER=true` mounts Gradio on FastAPI + Uvicorn to satisfy Render's startup port probe). Add `WANDB_API_KEY` manually in Render's Environment settings (`sync: false`).
- **Hugging Face Static Space (Embed Wrapper):** Deployed via `python scripts/deploy_hf_static_space.py`, embedding the live Render app at [huggingface.co/spaces/habdeselam/paris-2024-olympics-analytics-ai](https://huggingface.co/spaces/habdeselam/paris-2024-olympics-analytics-ai) with zero paid compute tier required.
- **Direct HF Gradio Space Upload:** Available via `python scripts/deploy_hf_space.py` (`--dry-run` previews staged files) for accounts with Gradio Space compute enabled.

---

## Project Structure

```text
.
├── app.py                        # Gradio 6 entrypoint (FastAPI + /healthz when RENDER=true)
├── Dockerfile / render.yaml      # Render free Docker deployment config
├── requirements.txt / packages.txt
├── src/
│   ├── analytics/                # Overview, geography, athletes, sports, schedule & global filters
│   ├── data/                     # Cleaning, enrichment & 45-sport result unification
│   ├── ml/                       # All 8 model modules, TreeSHAP, counterfactuals & diagnostics
│   ├── mlops/                    # W&B registry wrapper, naming guards & Dual-Sink PSI monitor
│   └── ui/                       # Editorial theme, CSS, charts & Pages 1–7 tabs
├── scripts/                      # prepare_data, train*, sweep*, promote, registry CLI, report & deploy
├── models/                       # 8 .joblib bundles (9.12 MB), metadata JSONs & reports/
├── data/processed/parquet/       # 5 main + 5 secondary cleaned Parquet tables
├── tests/test_ml_and_app.py      # 40 automated unit, leakage, UI & MLOps tests
└── docs/                         # DEMO_SCRIPT.md & WANDB_DEFENSE_GUIDE.md
```

---

## Documentation

- [docs/WANDB_DEFENSE_GUIDE.md](docs/WANDB_DEFENSE_GUIDE.md) — Complete W&B architecture guide, 6-minute defense click order & 12 Q&As.
- [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) — Timed 4-minute app walkthrough & recording script.
