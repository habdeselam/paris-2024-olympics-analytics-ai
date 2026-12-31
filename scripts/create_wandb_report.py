"""Create and save a shareable live W&B Executive Report covering all 8 models & MLOps."""

import datetime as dt
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import wandb_workspaces.reports.v2 as wr

from src.config import WANDB_ENTITY, WANDB_PROJECT
from src.mlops.wandb_registry import list_registry_inventory

MODELS_DIR = ROOT_DIR / "models"


def _build_registry_markdown() -> str:
    rows = list_registry_inventory()
    lines = [
        "| Task | Registry Collection | `:production` | `:rollback` | `:staging` | Primary Metric | Versions |",
        "| :--- | :--- | :---: | :---: | :---: | :--- | :---: |",
    ]
    for r in rows:
        mv = r.get("metric_value")
        mv_s = f"{float(mv):.4f}" if isinstance(mv, (int, float)) else "—"
        lines.append(
            f"| {r['label']} | `{r['registry_collection']}` | `{r['production_version']}` "
            f"| `{r['rollback_versions']}` | `{r['staging_versions']}` "
            f"| `{r['metric_key']}` = **{mv_s}** | {r['n_versions']} |"
        )
    return "\n".join(lines)


def main() -> None:
    entity = WANDB_ENTITY.strip()
    project = WANDB_PROJECT
    if not entity:
        raise RuntimeError("WANDB_ENTITY must be set in .env before creating a W&B Report.")

    title = "Paris 2024 Olympics — Multi-Task ML & MLOps Executive Report"
    description = (
        "End-to-end MLOps showcase: 8 production models, Bayesian Sweeps + Hyperband, "
        "per-iteration boosting learning curves, artifact lineage, Champion-Challenger gates, "
        "rollback aliases, and live PSI drift monitoring with wandb.alert."
    )

    registry_md = _build_registry_markdown()
    proj_url = f"https://forge.coreweave.com/wandb/{entity}/{project}"

    report = wr.Report(
        entity=entity,
        project=project,
        title=title,
        description=description,
        width="fluid",
        blocks=[
            wr.TableOfContents(),
            wr.H1("1. Executive Architecture & Zero-Leakage Guarantee"),
            wr.MarkdownBlock(
                "This platform turns **58 raw Paris 2024 Olympic CSVs** (11,113 athletes · 206 NOCs · "
                "45 sports · 1,044 official medals) into a versioned **10-table Parquet artifact** "
                "(`paris-2024-clean-dataset:v3-step1-final`), powering **8 specialized ML tasks** "
                "inside a Gradio 6 executive monitor.\n\n"
                "- **Strict zero-leakage:** every predictive model trains exclusively on pre-Games signals.\n"
                "- **Deterministic 3-way split (Task 1):** 68% Train (7,556) / 16% Cal (1,778) / 16% Sealed Test (1,779).\n"
                "- **Naming hygiene:** every W&B run, sweep, artifact, table, and alert carries explicit descriptive names.\n"
                f"- **Project workspace:** [{project}]({proj_url})"
            ),
            wr.CalloutBlock(
                text=(
                    "Full Lineage DAG: 58 Raw CSVs -> paris-2024-clean-dataset:v3-step1-final -> "
                    "Bayesian Sweeps (+ Hyperband) -> 8 Model Registry Collections (:production / :rollback / :staging) -> "
                    "gradio-live-monitor (PSI/KS Drift + wandb.alert)."
                )
            ),
            wr.H1("2. Boosting Learning Curves & Convergence (define_metric)"),
            wr.MarkdownBlock(
                "Custom `run.define_metric()` step axes (`iter/step`, `fold/step`, `monitor/step`) keep "
                "per-iteration boosting curves, 5-fold CV progressions, and live drift telemetry cleanly separated."
            ),
            wr.PanelGrid(
                runsets=[
                    wr.Runset(
                        entity=entity,
                        project=project,
                        name="CT Gate & Hyperband Sweeps",
                        filters="config.model_family != ''",
                    )
                ],
                panels=[
                    wr.LinePlot(
                        title="CT Gate — Validation Logloss per Boosting Iteration",
                        x="iter/step",
                        y=[
                            "iter/catboost_val_logloss",
                            "iter/lgbm_val_logloss",
                            "iter/xgb_val_logloss",
                        ],
                        title_x="Boosting Iteration",
                        title_y="Validation Logloss (lower is better)",
                        layout=wr.Layout(x=0, y=0, w=12, h=7),
                    ),
                    wr.LinePlot(
                        title="Sweep Trial — Fold-1 Validation Logloss",
                        x="iter/step",
                        y=["iter/val_logloss", "iter/train_logloss"],
                        title_x="Boosting Iteration",
                        title_y="Logloss",
                        layout=wr.Layout(x=12, y=0, w=12, h=7),
                    ),
                ],
            ),
            wr.H1("3. Bayesian HPO Sweeps & Hyperband Early Termination"),
            wr.MarkdownBlock(
                "Bayesian sweeps (`method: bayes`) automatically model the hyperparameter-to-CV surface. "
                "Adding **Hyperband** (`min_iter: 2, eta: 2`) while streaming fold-by-fold running PR-AUC "
                "terminates weak trials early without touching the sealed test split."
            ),
            wr.PanelGrid(
                runsets=[
                    wr.Runset(
                        entity=entity,
                        project=project,
                        name="All HPO Sweep Trials",
                        filters="",
                    )
                ],
                panels=[
                    wr.ParameterImportancePlot(
                        with_respect_to="cv/pr_auc",
                        layout=wr.Layout(x=0, y=0, w=12, h=8),
                    ),
                    wr.ParallelCoordinatesPlot(
                        title="Task 1 Hyperparameter Search Space vs CV PR-AUC",
                        columns=[
                            wr.ParallelCoordinatesPlotColumn(metric="c::learning_rate", display_name="Learning Rate", log=True),
                            wr.ParallelCoordinatesPlotColumn(metric="c::num_leaves", display_name="Num Leaves"),
                            wr.ParallelCoordinatesPlotColumn(metric="c::max_depth", display_name="Max Depth"),
                            wr.ParallelCoordinatesPlotColumn(metric="c::n_estimators", display_name="Trees"),
                            wr.ParallelCoordinatesPlotColumn(metric="cv/pr_auc", display_name="CV PR-AUC"),
                        ],
                        layout=wr.Layout(x=12, y=0, w=12, h=8),
                    ),
                    wr.LinePlot(
                        title="Fold-by-Fold Running CV PR-AUC (Hyperband Signal)",
                        x="fold/step",
                        y=["fold/running_pr_auc", "fold/pr_auc"],
                        title_x="CV Fold (1..5)",
                        title_y="PR-AUC",
                        layout=wr.Layout(x=0, y=8, w=12, h=7),
                    ),
                    wr.RunComparer(
                        diff_only="split",
                        layout=wr.Layout(x=12, y=8, w=12, h=7),
                    ),
                ],
            ),
            wr.H1("4. 8-Model Registry, Rollback Aliases & Live Drift"),
            wr.MarkdownBlock(registry_md),
            wr.PanelGrid(
                runsets=[
                    wr.Runset(
                        entity=entity,
                        project=project,
                        name="Live Gradio Monitoring Runs",
                        filters="",
                    )
                ],
                panels=[
                    wr.LinePlot(
                        title="Live Input Drift (Max PSI over Time)",
                        x="monitor/step",
                        y=["drift/max_psi", "drift/mean_psi"],
                        title_x="Monitor Step",
                        title_y="PSI (Watch >= 0.10, Alert >= 0.25)",
                        layout=wr.Layout(x=0, y=0, w=12, h=7),
                    ),
                    wr.BarPlot(
                        title="Best Sealed-Test / CV Metrics Snapshot",
                        metrics=["cv/pr_auc", "cv/roc_auc"],
                        orientation="h",
                        max_bars_to_show=15,
                        layout=wr.Layout(x=12, y=0, w=12, h=7),
                    ),
                ],
            ),
            wr.H2("5. Governance & Continuous Training (CT) Playbook"),
            wr.MarkdownBlock(
                "- **Champion-Challenger Gate:** New runs register as `:staging` / `:challenger` via "
                "`scripts/auto_retrain_pipeline.py` and never overwrite `:production` unless primary metric "
                "improves **and** ECE guardrail passes.\n"
                "- **Instant Rollback:** Historical versions carry `:rollback`; `scripts/manage_registry_promotion.py rollback --task task1` swaps `:production` in seconds.\n"
                "- **Pull from Registry on Startup:** `WANDB_PULL_MODELS=1 python app.py` downloads & verifies all 8 `:production` bundles atomically.\n"
                "- **Live Drift Alerts:** `wandb.alert` fires automatically (15-min cooldown) whenever live PSI >= 0.25 (`Drift Alert`), ready to connect to Slack, email, or GitHub Actions webhooks.\n"
                "- **Honest Boundaries:** W&B **Launch** (cloud job queues) and **Weave** (LLM tracing) are intentionally omitted for this local tabular ML stack."
            ),
        ],
    )
    report.save()
    out = {
        "report_url": str(report.url),
        "title": title,
        "entity": entity,
        "project": project,
        "created_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = MODELS_DIR / "wandb_report.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved live W&B Report -> {report.url}")
    print(f"Saved metadata -> {out_path}")


if __name__ == "__main__":
    main()
