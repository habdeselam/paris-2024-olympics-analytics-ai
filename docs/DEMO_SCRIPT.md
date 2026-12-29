# Timed 4-Minute Project Demo & Screen Recording Script

**Title:** Paris 2024 Olympics — Executive Analytics, Multi-Task AI Studio & W&B MLOps
**Target Length:** 4 minutes (`0:00 – 4:00`) · **Recommended Resolution:** 1440×900 (browser zoom 100%)

---

## Pre-Recording Checklist (30 seconds before recording)
- Start `python app.py` and open `http://127.0.0.1:7860` (verify all 7 sidebar tabs show crisp charts).
- Keep a second browser tab open to your W&B project (`paris-2024-olympics-analytics-ai`).
- On Page 7, click **Reset Demo Buffer** if a prior drift burst is still active.

---

## 0:00 – 0:50 | Act 1: Executive Analytics & Global Slicers (Tabs 1–5)
- **Visual:** Start on **Executive Overview** (`100vh` locked Bento canvas).
- **Voiceover:**
  > "This is our end-to-end Paris 2024 Olympic Games platform built in Gradio 6 and tracked with Weights & Biases. It unifies 58 raw Kaggle CSVs into 10 cleaned Parquet tables covering 11,113 athletes, 206 NOCs, 1,044 event-level medals, and 21,316 stage results — with strict zero-leakage separation between analytics and machine learning."
- **Actions:**
  1. Point out the 5 KPI cards, Top 10 Medal Standings, Daily/Format chart, Donut, and Top Stars table.
  2. Filter **Country = Algeria (ALG)** in the top slicer bar — show instant cross-tab updates and scope pill.
  3. Rapid-click **Global & Delegation ROI → Athletes, Parity & Profiles → Sports, Teams & Results → Venues & Schedule Ops** (highlight `<5 ms` client-side tab switching).
  4. Click **Reset Filters**.

## 0:50 – 1:55 | Act 2: AI Predictor & Counterfactual Lab (Page 6, Sub-Tabs 6A & 6B)
- **Visual:** Click **AI Predictor & Studio** in the sidebar.
- **Voiceover:**
  > "Our Machine Learning Studio goes beyond a single binary classifier. Task 1 is a calibrated 3-GBDT ensemble — 90% CatBoost, 5% LightGBM, 5% XGBoost — trained on 48 strictly pre-Games features, achieving 0.8028 PR-AUC and 0.9225 ROC-AUC on our untouched sealed test set, with an ECE of just 0.0108 and 5.16× lift in the top decile."
- **Actions (6A — Podium Scout):**
  1. Show **Kaylia Nemour (ALG)** preset: point out her `4.9%` pre-Games probability vs actual `1G · 0S · 0B` — explain *why* honest zero-leakage tabular models miss breakthrough world-class phenoms without historical rankings.
  2. Click **Imane Khelif (ALG)**: show `21.9%` (`Confident Medallist`, actual `1G · 0S · 0B`), hover the **Local Exact TreeSHAP** chart (`additivity error < 10⁻⁶`).
  3. Click **Simone Biles (USA)** to contrast (`87.0%`, `Confident Medallist`).
  4. Click **Apply Lever 1** under *Counterfactual Path to Podium* (explain immutable traits like NOC/gender stay locked) and watch the gauge & SHAP chart re-score live.
  5. Click **Looks Accurate** to log reviewer feedback directly to the monitoring pipeline.
- **Actions (6B — Head-to-Head Duel):**
  1. Switch to **Head-to-Head Duel** and click **Marchand vs Duplantis**.
  2. Point out the Tug-of-War probability bar, Differential SHAP chart (`ΔSHAP`), and Tale-of-the-Tape comparison.

## 1:55 – 2:45 | Act 3: Olympic Twin Finder & Delegation Simulator (Page 6, Sub-Tabs 6C & 6D)
- **Actions (6C — Olympic Twin & 45-Sport Atlas):**
  1. Open **Olympic Twin & 45-Sport Atlas**. Show the 4 balanced K-Means sport archetypes built purely on 12 100%-coverage features (explicitly avoiding the 30/45 missing-height trap).
  2. Toggle **MDS Distance (45)** and **Biometric (14)**, then click **Find My Olympic Twin** to show the missing-height-safe match list and 6-axis Radar chart (*You vs #1 Twin vs Sport Median*).
- **Actions (6D — Delegation Simulator & Overperformance):**
  1. Open **Delegation Simulator & Overperformance**. Click **UZB** and **ALG** NOC presets.
  2. Highlight the **80% Conformal Forecast Band**, marginal sensitivity bars, and the *Punching Above Their Weight* leaderboard (out-of-fold Z-score led by `PRK`, `KEN`, `GEO`, `IRI`, and `CHN`; Blend `R² = 0.696`, `Spearman ρ = 0.823`).

## 2:45 – 3:45 | Act 4: W&B MLOps, Live Drift Burst & Governance (Page 7 + W&B Tab)
- **Visual:** Click **W&B MLOps & Monitor** in the sidebar.
- **Voiceover:**
  > "Finally, Page 7 closes the MLOps loop. Every model is registered in W&B Model Registry 0.32 with full Dataset → Run → Artifact → Live Monitor lineage. Live Gradio queries write immediately to a thread-safe local ledger and sync asynchronously to W&B so the UI never freezes."
- **Actions:**
  1. Show the 5 KPI cards and clickable 5-node **W&B Lineage Ribbon**.
  2. Inspect the **PSI Drift Bar Chart** (`max_psi ≈ 0.14`, smoothed for discrete tied quantiles).
  3. **Live Demo Moment:** Click **Simulate Drift Burst (15)** — watch the status badge flip to red **Drift Alert** and PSI surge past `0.56+` across age/events/sport!
  4. Click **Reset Demo Buffer** to restore baseline.
  5. Quick-check **Model Arena & Audits** (toggle Tasks 1 → 2 → 3) and **Live Inference Feed & Feedback** (show our live QA/demo rows + `Export Audit CSV`).
  6. Switch briefly to the open **W&B Project** browser tab showing the 3 registered collections (`athlete-medal-predictor`, `sport-archetype-atlas`, `delegation-medal-forecaster`), Bayesian sweep parallel-coordinates chart, and live `gradio-live-monitor` tables.

## 3:45 – 4:00 | Wrap-Up
> "Everything — cleaned Parquet data, zero-leakage multi-task ML, interactive Gradio 6 studio, W&B Model Registry lineage, live drift monitoring, and 14 passing automated tests — is reproducible in one command and Hugging Face Spaces-ready. Thank you!"
