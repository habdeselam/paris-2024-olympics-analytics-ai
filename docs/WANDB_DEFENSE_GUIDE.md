# Weights & Biases (W&B) Deep Guide & Teacher Defense Playbook

**Project:** Paris 2024 Olympics — Executive Analytics, 8-Model AI Studio & MLOps  
**W&B Entity:** `habdeselam-cole-sup-rieure-en-informatique-sidi-bel-abbes`  
**W&B Project:** `paris-2024-olympics-analytics-ai`  
**Open W&B Project:** https://forge.coreweave.com/wandb/habdeselam-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris-2024-olympics-analytics-ai  
**Live Executive Report:** https://forge.coreweave.com/wandb/habdeselam-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris-2024-olympics-analytics-ai/reports/Paris-2024-Olympics-%E2%80%94-Multi-Task-ML-&-MLOps-Executive-Report--VmlldzoxODQ5NDA1Nw==

---

## 1. What W&B Actually Is (Zero-Prerequisite Big Picture)

If you normally train models in a Jupyter notebook, you end up with `model_final_v2_REALLY_final.joblib`, forgotten hyperparameters, screenshots pasted into slides, and zero proof of which dataset created which score.

**Weights & Biases (W&B)** is the **flight recorder, laboratory notebook, app store, and monitoring radar** for a machine learning system. Our project uses **7 core pillars**:

| Pillar | Plain-Language Analogy | Why It Matters in Production |
| :--- | :--- | :--- |
| **1. Experiment Tracking** | Flight recorder for every training run | Saves hyperparameters, code/config, metrics, tables, SHAP charts, and exact runtime so every result is reproducible. |
| **2. Custom Metric Axes (`define_metric`)** | Separate clocks for different timelines | Prevents mixing boosting iterations (1–650), CV folds (1–5), and live traffic steps onto one messy x-axis. |
| **3. Sweeps (Bayesian HPO + Hyperband)** | Smart automatic tuner with a kill switch | Uses Bayesian probability to pick the next best hyperparameters automatically, and **Hyperband** kills weak trials early. |
| **4. Artifacts & Lineage DAG** | Git for datasets and `.joblib` models | Versions data & models with **immutable MD5 digests** (content-addressable deduplication) and draws the exact graph: `Dataset -> Run -> Model -> Monitor`. |
| **5. Model Registry & Aliases** | Release tags (`:production`, `:rollback`, `:staging`) | App code references logical tags instead of filenames. Promoting a new model or rolling back a bad one takes seconds with zero code edits. |
| **6. Live Monitoring & Alerts (`wandb.alert`)** | Smoke alarm for production traffic | Tracks inference latency, **PSI/KS data drift**, and human feedback. Fires deduplicated alerts when live inputs shift away from training data. |
| **7. Reports (`wandb-workspaces`)** | Live interactive defense paper | Embeds real workspace charts, parallel coordinates, tables, and governance notes into one shareable URL that updates automatically. |

> **Honest scope note (great to tell the teacher):** Two newer W&B products are intentionally *not* used here:
> - **W&B Launch** (cloud Kubernetes/GPU job queues) — unnecessary because all 8 tabular/TF-IDF models train locally in seconds to a few minutes.
> - **W&B Weave** (LLM prompt/agent tracing & evals) — unnecessary because none of the 8 predictors call an LLM API.

---

## 2. Everything We Built in This Project (Exact Code → W&B Map)

### 2.1 Central Governance Wrapper (`src/mlops/wandb_registry.py`)

Every W&B call flows through strict guardrails so random names like `vibrant-sky-42` are **impossible** (`require_non_empty` raises `ValueError` if any name, group, tag, alias, or alert title is blank):

| Function / Constant | What It Does | Trick to Highlight |
| :--- | :--- | :--- |
| `PRODUCTION_MODEL_SPECS` | Canonical registry map for all **8 models** (`task1`–`task8`) | Single source of truth linking artifact names, registry collections, `.joblib` filenames, and primary gate metrics. |
| `init_named_run(...)` | Starts runs with explicit `name`, `job_type`, `group`, `tags`, `notes` | Keeps **169+ runs** cleanly filterable across 9 `job_type` buckets. |
| `configure_wandb_metrics(run)` | Calls `run.define_metric(...)` for `iter/*`, `fold/*`, `monitor/*`, `drift/*`, `latency/*` | Sets explicit step axes (`hidden=True`) and `summary="max"` / `"min"` so W&B summary tables show each run's *best* metric, not merely its last step. |
| `use_named_dataset_artifact(...)` | Attaches `paris-2024-clean-dataset:v3-step1-final` | Draws the `Dataset -> Run` lineage edge automatically. |
| `register_model_artifact(...)` | Logs `.joblib` + metadata JSON and links to `wandb-registry-model/<collection>` | Uses W&B 0.32 native organization-level Model Registry API. |
| `register_challenger_artifact(...)` | Logs candidates strictly as `:staging`, `:challenger`, `<tag>` | Never touches `:production` directly — safe sandbox staging. |
| `decide_promotion_gate(...)` | Pure Champion–Challenger rule function | Checks **both** primary metric lift (`delta >= min_improvement`) **and** calibration safety (`test_ece <= max_ece`). |
| `evaluate_and_promote_model(...)` | Queries `:challenger` vs `:production` in W&B and swaps aliases only if gate passes | Moves old `:production` → `:rollback` automatically on promotion; emits `INFO` (promoted) or `WARN` (rejected) `wandb.alert`. |
| `rollback_registry_model(...)` | Swaps `:production` back to `:rollback` | Marks broken version `:reverted` without deleting any history. |
| `seed_rollback_aliases(...)` | Tags newest non-production version as `:rollback` | Already synced across all **5 multi-version collections** (`task1`–`task5`). |
| `pull_production_models_from_registry(...)` | Downloads `:production` bundles, verifies size & filename, copies atomically (`os.replace`) | Optional runtime pull via `WANDB_PULL_MODELS=1 python app.py`. Never overwrites local models if a download fails. |
| `send_wandb_alert(...)` | Wraps `run.alert(title, text, level, wait_duration)` | Validated levels (`INFO`/`WARN`/`ERROR`) + 15-minute cooldown to prevent alert spam. |
| `list_registry_inventory()` | Queries live W&B aliases for all 8 collections | Powers both CLI `inventory` and Gradio Page 7 with safe local-metadata fallback if offline. |

### 2.2 Per-Iteration Learning Curves & Fold Streaming (`src/ml/models.py`)

- `cross_validate_pipeline(..., fold_callback=...)`: Streams running mean `cv/pr_auc` after **each fold (1..5)** so **Hyperband** can judge a trial mid-CV instead of waiting for all 5 folds.
- `fit_with_learning_curves(...)`: Fits `catboost`, `lgbm`, or `xgb` with `eval_set` on strictly preprocessed folds (`prep.fit_transform(X_train, y_tr)` — note passing `y_tr` prevents `TargetEncoder` leakage/crash!) and logs real train vs. validation logloss every `log_every` trees.
  - **Live proof from `ct-challenger-gate-t1-v2` (`runs/t0ukxdsk`):**
    - **CatBoost:** `best_iter = 635 / 650` | `best_val_logloss = 0.25538` | `cal PR-AUC = 0.8091`
    - **LightGBM:** `best_iter = 446 / 450` | `best_val_logloss = 0.26411` | `cal PR-AUC = 0.8004`
    - **XGBoost:** `best_iter = 593 / 600` | `best_val_logloss = 0.26397` | `cal PR-AUC = 0.7938`
  - **Live proof from Hyperband sweep trial `0g0wnswq`:**
    - `n_estimators = 600`, **but `fold1/best_iteration = 295`** (`best_val_logloss = 0.2678`) — visual proof of overfitting after iteration ~295!

### 2.3 Bayesian Sweeps + Hyperband + Multi-Agent Support (`scripts/sweep.py`)

- Uses **`method: "bayes"`** + **`early_terminate: {"type": "hyperband", "min_iter": 2, "eta": 2}`** (`--early-terminate` default, override with `--no-early-terminate`).
- **How multi-agent scaling works:** Passing `--sweep-id <id>` lets multiple terminals/machines pull trials simultaneously from W&B's central Bayesian controller without duplicating work.
- **No-regression safety guard:** Default `models/best_params_<family>_v2.json` is never overwritten by a worse trial unless `--force-overwrite` is explicitly passed.
- **Live Hyperband sweep result (`sweep-t1-lgbm-hyperband-v3-clean`, ID `sjuxqv28`):**
  - URL: https://forge.coreweave.com/wandb/habdeselam-cole-sup-rieure-en-informatique-sidi-bel-abbes/paris-2024-olympics-analytics-ai/sweeps/sjuxqv28
  - Best trial `sweep-t1-lgbm-hyperband-v3-clean-trial-04` (`0g0wnswq`): **`CV PR-AUC = 0.7879`** (up from prior LightGBM best `0.7730`), `ROC-AUC = 0.8948`, `Brier = 0.0766`, `Lift@10% = 5.03x`. Saved safely to `models/best_params_lgbm_hyperband_v3.json`.

### 2.4 Continuous Training (CT) Gate (`scripts/auto_retrain_pipeline.py`)

- Checks live PSI drift (`compute_drift_report`). Exits quietly if traffic is healthy (`PSI < 0.25`) unless `--force` or `--demo-challenger` is passed.
- Logs full CatBoost, LightGBM, and XGBoost learning curves on Train vs Cal (`runs/t0ukxdsk`).
- Registers a `:staging`/`:challenger` artifact and runs `evaluate_and_promote_model(..., min_improvement=0.005, max_ece=0.02)`.
- **Live proof of content-addressable deduplication + gate rejection:** Because the bundle bytes matched `:production` (`v1`), W&B refused to store a duplicate copy (MD5 hash match!) and the gate **rejected** promotion (`delta = +0.0000 < +0.0050`, even though `ECE = 0.01075 <= 0.02` passed), emitting a `WARN` `wandb.alert` and leaving `:production` untouched.

### 2.5 Live Dual-Sink Monitoring & 8-Model Lineage (`src/mlops/monitoring.py`)

- **Dual-Sink Architecture (UI never freezes):**
  1. **Hot path (<1 ms):** writes immediately to local `logs/inference_events.jsonl` + in-memory ring buffer.
  2. **Cold path (daemon thread):** flushes tables (`live_predictions_log`, `user_feedback_log`, `drift_psi_report`), `monitor/step`, `drift/max_psi`, and `drift/mean_psi` asynchronously to W&B.
- **Full 8-Model Lineage:** On initialization, the live monitor attaches **all 8** `:production` artifacts via `use_artifact(...)`, not just Task 1.
- **Automatic Drift Alerts:** On every flush, `evaluate_and_send_alerts(...)` checks `overall_status == "Drift Alert"` (`PSI >= 0.25`). If triggered (and outside the 15-min cooldown), it emits a live `WARN` `wandb.alert` naming the top 3 drifted features and the CT retrain command.
  - **Live proof (`runs/4c2pbzer`):** `synced=True`, `max_psi=0.5416` (`entry_podium_exposure: 0.542`, `num_events: 0.351`, `continent: 0.273`), `sent=True` (`WARN`).

### 2.6 Current Live 8-Model Registry Inventory

| Task | Collection (`wandb-registry-model/...`) | `:production` | `:rollback` | Primary Metric |
| :--- | :--- | :---: | :---: | :--- |
| Task 1: Athlete Medal Ensemble | `athlete-medal-predictor` | `v1` | `v0` | `test_pr_auc = 0.8028` |
| Task 2: 45-Sport Archetype Atlas | `sport-archetype-atlas` | `v2` | `v1` | `silhouette = 0.2143` |
| Task 3: Delegation Medal Forecaster | `delegation-medal-forecaster` | `v1` | `v0` | `oof_spearman_rho = 0.8233` |
| Task 4: Road-to-Final Predictor | `road-to-final-predictor` | `v1` | `v0` | `test_roc_auc = 0.8200` |
| Task 5: Head-to-Head Match Winner | `match-win-predictor` | `v1` | `v0` | `test_roc_auc = 0.7011` |
| Task 6: NLP Bio-to-Sport Classifier | `nlp-sport-classifier` | `v0` | — | `test_top5_accuracy = 0.9258` |
| Task 7: Sport Investment Advisor | `sport-investment-advisor` | `v0` | — | `test_roc_auc = 0.9002` |
| Task 8: Peak Age & Career Forecaster | `peak-age-career-forecaster` | `v0` | — | `test_roc_auc = 0.8631` |

*(Tasks 6–8 currently have a single logged version `v0`; once a second version is trained, `seed-rollback` tags `v0` as `:rollback` automatically.)*

### 2.7 Other Scripts in `scripts/`

| Script | Role in W&B Lifecycle |
| :--- | :--- |
| `scripts/prepare_data.py` | Cleans 58 raw CSVs → 10 Parquet tables, logs `paris-2024-clean-dataset:v3-step1-final`. |
| `scripts/train*.py` | Runs CV baselines, logs metrics, plots (`wandb.Image`), Plotly (`wandb.Html`), and `wandb.Table`. |
| `scripts/sweep*.py` | 12 named Bayesian sweeps across Tasks 1, 4, 5, 6, 7, 8 (80+ named trial runs). |
| `scripts/promote_task1_ensemble.py` | Trains 90/5/5 ensemble, isotonic calibration, Mondrian conformal, TreeSHAP audit, promotes `:production`. |
| `scripts/manage_registry_promotion.py` | CLI for `inventory`, `seed-rollback`, `gate`, `rollback`, and `pull [--verify-only]`. |
| `scripts/create_wandb_report.py` | Programmatically generates & saves the live W&B Executive Report into `models/wandb_report.json`. |

---

## 3. Step-by-Step 6-Minute Live Teacher Demo ("Click Here, Say This")

Keep **two tabs** open: (1) Gradio at `http://127.0.0.1:7860`, (2) W&B Project workspace.

1. **0:00 – 0:45 | Open W&B Report (The Executive Hook)**
   - **Click:** In Gradio → **MLOps & Monitoring** → **Registry, Alerts & Reports** → **Open Live W&B Report**.
   - **Say:** *"Everything in our 8-model pipeline is live-linked inside this W&B Report — not static screenshots. You can see per-iteration loss curves, Bayesian hyperparameter importance, our 8-model registry table, and live drift right here."*

2. **0:45 – 1:45 | Experiment Tracking & Learning Curves (`define_metric`)**
   - **Click:** W&B → **Runs** → filter `job_type = ct-gate` → open `ct-challenger-gate-t1-v2` (`t0ukxdsk`).
   - **Point at:** `iter/catboost_val_logloss`, `iter/lgbm_val_logloss`, `iter/xgb_val_logloss` plus the `eval/ct_learning_curves_summary` and `governance/promotion_gate_decision` tables.
   - **Say:** *"We register custom step axes with `define_metric` so boosting iterations, CV folds, and live traffic never collide. Notice LightGBM trial `0g0wnswq` hits best validation logloss at tree 295 out of 600 — proving why iteration curves expose overfitting."*

3. **1:45 – 2:45 | Bayesian Sweeps + Hyperband**
   - **Click:** W&B → **Sweeps** → open `sweep-t1-lgbm-hyperband-v3-clean` (`sjuxqv28`).
   - **Point at:** **Parameter Importance** bar chart and **Parallel Coordinates** plot (drag a box over high `cv/pr_auc`).
   - **Say:** *"Instead of slow Grid Search, W&B runs Bayesian optimization (`method: bayes`) guided by `cv/pr_auc` strictly on the 5-fold Train split — the sealed Test split is never touched. We stream running PR-AUC after every fold so Hyperband can kill weak trials early. Trial 4 beat our previous LightGBM best: `0.7879` vs `0.7730`."*

4. **2:45 – 3:45 | Artifacts, Lineage Graph & Registry Rollback**
   - **Click:** W&B → **Artifacts** → `paris-2024-clean-dataset:v3-step1-final` → **Graph / Lineage** tab, then **Registry** (`model`).
   - **Point at:** `v1` (`:production`) vs `v0` (`:rollback`) across Tasks 1–5, then click back to Gradio **Registry, Alerts & Reports** → click **Refresh Registry Status** and **Verify & Pull `:production` from W&B**.
   - **Say:** *"Every model traces back to one immutable dataset version with MD5 content deduplication. App startup can pull `:production` straight from W&B using `WANDB_PULL_MODELS=1`. If a release regresses, one command swaps `:production` back to `:rollback` in seconds."*

5. **3:45 – 5:15 | Live PSI Drift → `wandb.alert` → Continuous Training Gate**
   - **Click:** Gradio → **Live Drift & Telemetry** → **Simulate Drift Burst (15)** → watch status flip red (**Drift Alert**, `PSI > 0.25`) → switch to **Registry, Alerts & Reports** → **Test Drift Alert → W&B**.
   - **Say:** *"Live predictions write locally in under 1 ms and sync asynchronously to W&B so users never wait. All 8 production models are linked to the monitor run. When PSI crosses 0.25, `wandb.alert` fires with a 15-minute cooldown, naming the top drifted features and pointing to `auto_retrain_pipeline.py`. In production, a W&B Automation webhook triggers CI/CD to re-sweep, evaluate a `:challenger`, and promote only if both metric lift and ECE guardrails pass."*

6. **5:15 – 6:00 | Wrap-Up (Unit Tests & Governance)**
   - **Click:** **Model Arena & Audits** (briefly toggle T1→T8 and point at Sealed Test + Conformal table) and return to **Live Drift & Telemetry** → **Reset Demo Buffer**.
   - **Say:** *"All naming guards, promotion gates, Hyperband configs, learning curves, and alert cooldowns are covered by automated unit tests, and zero secrets or random W&B names are ever allowed."*

---

## 4. 12 Tough Professor Questions & Sharp Answers

1. **Q: How does a W&B Sweep actually find the best hyperparameters — manual or automatic?**  
   *A:* **Automatic** via **Bayesian optimization** (Gaussian-process-like surrogate modeling the mapping `hyperparameters -> cv/pr_auc`). After each trial finishes, W&B proposes the next point that balances *exploration* (uncertain regions) and *exploitation* (near current winners). It beats Grid Search (exponential cost) and Random Search (blind sampling).

2. **Q: Doesn't running 80+ sweep trials overfit the test set?**  
   *A:* **No**, because of our **strict 3-way split** (`68% Train / 16% Cal / 16% Sealed Test`). Sweeps optimize **5-fold CV strictly inside Train**, calibration & conformal quantiles fit strictly on **Cal**, and **Sealed Test** is evaluated once after promotion.

3. **Q: What does Hyperband early termination actually do?**  
   *A:* With `min_iter=2, eta=2`, after fold 2 completes, Hyperband compares a trial's running `cv/pr_auc` against previously finished trials at the same step and terminates the bottom half (`1/eta`) early, saving compute for stronger regions.

4. **Q: If new Olympic data arrives or drift happens, does W&B automatically retrain and adapt hyperparameters?**  
   *A:* **Detection and alerting are automatic** (`monitoring.py` + `wandb.alert`), **but W&B itself does not automatically execute training scripts on your laptop**. In full production Continuous Training (CT), you connect a **W&B Automation / Webhook** (on a `wandb.alert` or new dataset artifact event) to **GitHub Actions / Airflow / W&B Launch**, which executes `prepare_data.py -> sweep.py -> auto_retrain_pipeline.py` and promotes only if the Champion–Challenger gate approves.

5. **Q: Why use PSI instead of accuracy to monitor live predictions?**  
   *A:* In production you usually **lack ground-truth labels** immediately (you don't know who won a medal before the Games end). **PSI** and **KS** detect *input distribution shift* right away (`< 0.10` Stable, `0.10–0.25` Watch, `>= 0.25` Drift Alert). We explicitly warn users that PSI signals shift, *not* confirmed accuracy drop, so human feedback is collected alongside it.

6. **Q: Why did W&B say "already exists with the same content" when running `auto_retrain_pipeline.py --demo-challenger`?**  
   *A:* **Content-addressable hashing (MD5 digest).** W&B hashes every file before uploading; if bytes match `v1`, it skips duplicating storage and attaches the new alias (`:staging`, `:challenger`) to the same immutable object — huge storage savings and tamper-evidence.

7. **Q: What prevents a slightly overfitted or miscalibrated model from replacing `:production`?**  
   *A:* Our **two-condition Champion–Challenger gate** in `decide_promotion_gate()`: the `:challenger` must (a) beat `:production` by at least `min_improvement` (e.g. `+0.005` PR-AUC) **AND** (b) pass a calibration ceiling (`test_ece <= 0.02`). If either fails, `:production` stays untouched and a `WARN` alert fires.

8. **Q: Why did you set `define_metric("iter/step", hidden=True)` and `summary="max"`?**  
   *A:* Logging iterations (`1..650`), CV folds (`1..5`), and monitoring steps on W&B's default global `_step` creates stretched, incomparable charts. Explicit hidden axes let W&B align curves properly across runs, and `summary="max"` / `"min"` ensures leaderboard tables display each run's *peak* metric rather than a noisy final log.

9. **Q: What happens if your laptop loses internet during a live Gradio demo?**  
   *A:* Zero crash and zero UI freeze. Inference writes synchronously to `logs/inference_events.jsonl` in `<1 ms`, the background W&B thread degrades gracefully to `"Local Buffer (Offline)"`, and the Registry tab falls back to local `models/*metadata*.json`.

10. **Q: How do you deploy without committing huge `.joblib` binaries inside Docker images?**  
    *A:* Run `WANDB_PULL_MODELS=1 python app.py`. On startup, `pull_production_models_from_registry()` downloads all 8 `:production` artifacts from W&B, verifies non-empty files, and swaps them into `models/` atomically using `os.replace()`.

11. **Q: What is the difference between a W&B Project Artifact and a W&B Registry Collection?**  
    *A:* A **Project Artifact** belongs to one workspace/project (`paris-2024-olympics-analytics-ai/athlete-medal-ensemble:v1`). The **Model Registry** (`wandb-registry-model/athlete-medal-predictor`) is an **organization-wide curated catalog** linking the best versions across projects for deployment teams and governance audits.

12. **Q: Why didn't you include random names or print `WANDB_API_KEY`?**  
    *A:* Project hygiene rules in `AGENTS.md` enforce explicit descriptive names across all W&B objects (`require_non_empty` guards in `wandb_registry.py`) and strictly isolate credentials inside gitignored `.env`.
