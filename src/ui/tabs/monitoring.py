"""Page 7: W&B MLOps & Monitor Command Center (semantic tokens, unclipped tables, full live feed)."""

import html
import json
from typing import Any

import gradio as gr

from src.config import ROOT_DIR, WANDB_ENTITY, WANDB_PROJECT
from src.ml.predict import MedalPredictor
from src.mlops.monitoring import (
    DRIFT_CAT_FEATURES,
    DRIFT_NUMERIC_FEATURES,
    get_monitor,
    plot_feature_distribution_overlay,
    plot_latency_and_pred_shift,
    plot_model_arena_comparison,
    plot_psi_drift_bar,
)

MODELS_DIR = ROOT_DIR / "models"


def _load_json(name: str) -> dict[str, Any]:
    path = MODELS_DIR / name
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def _human_feat_label(raw: str) -> str:
    return raw.replace("_", " ").title().replace("Noc ", "NOC ")


def _render_mlops_kpis_html(
    kpi: dict[str, Any],
    meta: dict[str, Any],
    cl_meta: dict[str, Any],
    dl_meta: dict[str, Any],
    adv_meta: dict[str, Any] | None = None,
    mat_meta: dict[str, Any] | None = None,
    nlp_meta: dict[str, Any] | None = None,
    inv_meta: dict[str, Any] | None = None,
    car_meta: dict[str, Any] | None = None,
) -> str:
    pr = float(meta.get("test_metrics_calibrated", {}).get("pr_auc", 0.0))
    rho = float(dl_meta.get("metrics_oof", {}).get("spearman_rho", 0.0))
    t6_top5 = float((nlp_meta or {}).get("test_metrics", {}).get("top5_accuracy", 0.0)) * 100.0
    t7_auc = float((inv_meta or {}).get("test_metrics", {}).get("roc_auc", 0.0))
    drift_status = kpi["drift_status"]
    drift_tone = "alert" if drift_status == "Drift Alert" else ("gold" if drift_status == "Watch" else "teal")
    sync_tone = "teal" if "Synced" in kpi["sync_mode"] else "neutral"
    sync_short = "Synced" if "Synced" in kpi["sync_mode"] else "Buffered"
    sub_parts = [f"T1 PR {pr:.2f}", f"T3 &rho; {rho:.2f}"]
    if t6_top5 > 0:
        sub_parts.append(f"T6 Top-5 {t6_top5:.0f}%")
    if t7_auc > 0:
        sub_parts.append(f"T7 AUC {t7_auc:.2f}")
    return f"""
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-head"><span class="kpi-label">Production Suite</span><span class="kpi-chip kpi-chip--teal">8 Models</span></div>
        <div class="kpi-value">v3-suite</div>
        <div class="kpi-sub">{" &middot; ".join(sub_parts)}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-head"><span class="kpi-label">Live Queries</span><span class="kpi-chip kpi-chip--{sync_tone}">{sync_short}</span></div>
        <div class="kpi-value">{kpi['total_queries']:,}</div>
        <div class="kpi-sub">{kpi['unsynced_count']} pending buffer sync</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-head"><span class="kpi-label">Latency (p95)</span><span class="kpi-chip kpi-chip--neutral">{kpi['error_count']} err</span></div>
        <div class="kpi-value">{kpi['p95_latency_ms']:.0f} ms</div>
        <div class="kpi-sub">Median {kpi['p50_latency_ms']:.0f} ms end-to-end</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-head"><span class="kpi-label">Input Drift (Max PSI)</span><span class="kpi-chip kpi-chip--{drift_tone}">{html.escape(drift_status)}</span></div>
        <div class="kpi-value">{kpi['max_psi']:.3f}</div>
        <div class="kpi-sub">Watch &ge;0.10 &middot; Alert &ge;0.25</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-head"><span class="kpi-label">Reviewer Agreement</span><span class="kpi-chip kpi-chip--gold">{kpi['total_feedback']} votes</span></div>
        <div class="kpi-value">{kpi['feedback_approval_pct']:.0f}%</div>
        <div class="kpi-sub">Rated accurate by reviewers</div>
      </div>
    </div>
    """


def _render_lineage_ribbon_html(
    meta: dict[str, Any],
    cl_meta: dict[str, Any],
    dl_meta: dict[str, Any],
    kpi: dict[str, Any],
    adv_meta: dict[str, Any] | None = None,
    mat_meta: dict[str, Any] | None = None,
    nlp_meta: dict[str, Any] | None = None,
    inv_meta: dict[str, Any] | None = None,
    car_meta: dict[str, Any] | None = None,
) -> str:
    base_url = f"https://wandb.ai/{WANDB_ENTITY}/{WANDB_PROJECT}" if WANDB_ENTITY else "https://wandb.ai"
    t1_url = meta.get("wandb_promotion_run_url") or base_url
    t2_url = cl_meta.get("wandb_promotion_run_url") or base_url
    t3_url = dl_meta.get("wandb_promotion_run_url") or base_url
    t4_url = (adv_meta or {}).get("wandb_promotion_run_url") or base_url
    t5_url = (mat_meta or {}).get("wandb_promotion_run_url") or base_url
    t6_url = (nlp_meta or {}).get("wandb_promotion_run_url") or base_url
    t7_url = (inv_meta or {}).get("wandb_promotion_run_url") or base_url
    t8_url = (car_meta or {}).get("wandb_promotion_run_url") or base_url
    mon_url = kpi.get("wandb_url") or base_url
    return f"""
    <div class="lineage-ribbon">
      <div class="lineage-node">
        <div class="lineage-step">1. Source Data</div>
        <div class="lineage-title">58 Raw Kaggle CSVs</div>
        <div class="lineage-sub">11,113 athletes &middot; 206 NOCs</div>
        <span style="font-size:10.5px;color:#64748B;">Untouched bronze layer</span>
      </div>
      <div class="lineage-node">
        <div class="lineage-step">2. Dataset Artifact</div>
        <div class="lineage-title">Clean &amp; Enriched</div>
        <div class="lineage-sub">paris-2024-clean-dataset:v3</div>
        <a class="lineage-link" href="{html.escape(base_url)}" target="_blank" rel="noopener">Open W&amp;B Project &nearr;</a>
      </div>
      <div class="lineage-node gold">
        <div class="lineage-step">3. Task 1 Classifier</div>
        <div class="lineage-title">Ensemble v2 + SHAP</div>
        <div class="lineage-sub">athlete-medal-ensemble:prod</div>
        <a class="lineage-link" href="{html.escape(t1_url)}" target="_blank" rel="noopener">Promotion Run &nearr;</a>
      </div>
      <div class="lineage-node">
        <div class="lineage-step">4. Tasks 2&ndash;8 Models</div>
        <div class="lineage-title">Full 8-Model Studio Suite</div>
        <div class="lineage-sub">atlas &middot; deleg &middot; final &middot; h2h &middot; nlp &middot; roi &middot; age</div>
        <div style="display:flex;gap:7px;flex-wrap:wrap;">
          <a class="lineage-link" href="{html.escape(t2_url)}" target="_blank" rel="noopener">T2&nearr;</a>
          <a class="lineage-link" href="{html.escape(t3_url)}" target="_blank" rel="noopener">T3&nearr;</a>
          <a class="lineage-link" href="{html.escape(t4_url)}" target="_blank" rel="noopener">T4&nearr;</a>
          <a class="lineage-link" href="{html.escape(t5_url)}" target="_blank" rel="noopener">T5&nearr;</a>
          <a class="lineage-link" href="{html.escape(t6_url)}" target="_blank" rel="noopener">T6&nearr;</a>
          <a class="lineage-link" href="{html.escape(t7_url)}" target="_blank" rel="noopener">T7&nearr;</a>
          <a class="lineage-link" href="{html.escape(t8_url)}" target="_blank" rel="noopener">T8&nearr;</a>
        </div>
      </div>
      <div class="lineage-node gold">
        <div class="lineage-step">5. Live Monitor</div>
        <div class="lineage-title">PSI Drift &amp; Feedback</div>
        <div class="lineage-sub">gradio-live-monitor</div>
        <a class="lineage-link" href="{html.escape(mon_url)}" target="_blank" rel="noopener">Live Telemetry &nearr;</a>
      </div>
    </div>
    """


def _render_shap_global_card_html() -> str:
    data = _load_json("shap_global_summary.json")
    feats = data.get("top_features", [])[:10]
    audit = data.get("audit_metadata", {})
    if not feats:
        return '<div class="table-empty">SHAP global summary unavailable.</div>'
    rows = "".join(
        f"<tr><td class='num cell-muted'>{i}</td><td class='col-pin cell-strong'>{html.escape(f['label'])}</td>"
        f"<td class='num'>{float(f['mean_abs_shap']):.4f}</td><td class='num'>{float(f['mean_signed_shap']):+.4f}</td></tr>"
        for i, f in enumerate(feats, start=1)
    )
    err = float(audit.get("max_additivity_error", 0.0))
    return (
        f'<div style="font-size:11px;color:#64748B;margin-bottom:6px;">'
        f'Explainer: <code>{html.escape(str(audit.get("explainer_type", "TreeExplainer")))}</code> &middot; '
        f'Max additivity error: <code>{err:.2e}</code> &middot; Space: <code>{html.escape(str(audit.get("output_space", "raw_log_odds")))}</code></div>'
        '<div class="exec-table-scroll" style="max-height:320px;">'
        '<table class="exec-table">'
        '<thead><tr><th class="num">#</th><th class="col-pin">Pre-Games Feature</th><th class="num">Mean |SHAP|</th><th class="num">Mean Signed</th></tr></thead>'
        f"<tbody>{rows}</tbody></table></div>"
    )


def build_ml_monitoring_tab() -> dict[str, Any]:
    """Build Page 7: W&B MLOps & Monitor Command Center."""
    predictor = MedalPredictor.load_default()
    mon = get_monitor()
    baseline_json = _load_json("baseline_comparison.json")
    metadata_json = _load_json("metadata.json")
    clustering_json = _load_json("clustering_metadata.json")
    delegation_json = _load_json("delegation_metadata.json")
    advancement_json = _load_json("advancement_metadata.json")
    matchup_json = _load_json("matchup_metadata.json")
    nlp_json = _load_json("sport_nlp_metadata.json")
    investment_json = _load_json("investment_metadata.json")
    career_json = _load_json("career_age_metadata.json")

    kpi = mon.get_kpi_summary(predictor.train_feature_stats)
    with gr.Column(elem_classes=["light-form"]):
        mlops_kpi_html = gr.HTML(
            value=_render_mlops_kpis_html(kpi, metadata_json, clustering_json, delegation_json, advancement_json, matchup_json, nlp_json, investment_json, career_json),
            elem_classes=["kpi-row-wrap"],
        )
        with gr.Column(elem_classes=["viz-card"]):
            gr.HTML('<div class="card-title">End-to-End W&amp;B Lineage: Dataset &rarr; Experiments &rarr; Production Artifacts &rarr; Live Monitor</div>')
            lineage_html = gr.HTML(value=_render_lineage_ribbon_html(metadata_json, clustering_json, delegation_json, kpi, advancement_json, matchup_json, nlp_json, investment_json, career_json))

        drift_choices = [(_human_feat_label(f), f) for f in (list(DRIFT_NUMERIC_FEATURES) + list(DRIFT_CAT_FEATURES))]

        with gr.Tabs(elem_classes=["ml-subtabs"]):
            with gr.Tab("Live Drift & Telemetry"):
                with gr.Row(elem_classes=["legend-bar"]):
                    gr.HTML('<span class="legend-bar-label">Telemetry Controls:</span>')
                    ref_btn = gr.Button("Refresh Telemetry", size="sm", elem_classes=["ml-sec-btn"], scale=0)
                    burst_btn = gr.Button("Simulate Drift Burst (15)", size="sm", elem_classes=["ml-alert-btn"], scale=0)
                    reset_btn = gr.Button("Reset Demo Buffer", size="sm", elem_classes=["ml-sec-btn"], scale=0)
                    flush_btn = gr.Button("Flush to W&B Now", size="sm", elem_classes=["ml-cta-btn"], scale=0)
                    mon_status = gr.HTML(f'<span class="status-pill-ok">{html.escape(kpi["sync_mode"])}</span>')

                with gr.Row(elem_classes=["ml-grid-6-6"]):
                    with gr.Column(elem_classes=["viz-card"]):
                        gr.HTML('<div class="card-title">Feature Drift PSI (Live vs Paris 2024 Train)</div>')
                        psi_plot = gr.Plot(value=plot_psi_drift_bar(kpi["drift_report"]), show_label=False, container=False, elem_classes=["ml-plot-box"])
                    with gr.Column(elem_classes=["viz-card"]):
                        with gr.Row(elem_classes=["card-header"]):
                            gr.HTML('<div class="card-title">Distribution Overlay: Live vs Train</div>', elem_classes=["card-title-wrap"])
                            feat_dd = gr.Dropdown(choices=drift_choices, value="age", show_label=False, container=False, elem_classes=["ml-feat-dd"])
                        dist_plot = gr.Plot(
                            value=plot_feature_distribution_overlay("age", mon.get_events(), predictor.train_feature_stats),
                            show_label=False, container=False, elem_classes=["ml-plot-box"],
                        )

                with gr.Column(elem_classes=["viz-card"]):
                    gr.HTML('<div class="card-title">Prediction Probability Shift (Live Queries vs Sealed Test)</div>')
                    shift_plot = gr.Plot(value=plot_latency_and_pred_shift(mon.get_events(), predictor.test_probabilities_sample), show_label=False, container=False, elem_classes=["ml-plot-box"])
                    gr.HTML('<div class="shap-note">PSI tracks input distribution shift, not direct accuracy loss. Combine Watch (&ge;0.10) / Alert (&ge;0.25) flags with human feedback before retraining.</div>')

            with gr.Tab("Model Arena & Audits"):
                with gr.Column(elem_classes=["viz-card"]):
                    with gr.Row(elem_classes=["card-header"]):
                        gr.HTML('<div class="card-title">Cross-Task Benchmark Arena (CV / OOF / Sealed Test)</div>', elem_classes=["card-title-wrap"])
                        arena_toggle = gr.Radio(
                            choices=[
                                ("T1: Medal", "task1"),
                                ("T2: Atlas", "task2"),
                                ("T3: NOC", "task3"),
                                ("T4: Final", "task4"),
                                ("T5: H2H", "task5"),
                                ("T6: NLP", "task6"),
                                ("T7: ROI", "task7"),
                                ("T8: Age", "task8"),
                            ],
                            value="task1", show_label=False, container=False, elem_classes=["card-toggle"], scale=0,
                        )
                    arena_plot = gr.Plot(
                        value=plot_model_arena_comparison(baseline_json, metadata_json, clustering_json, delegation_json, "task1", advancement_json, matchup_json, nlp_json, investment_json, career_json),
                        show_label=False, container=False, elem_classes=["ml-plot-tall"],
                    )

                with gr.Row(elem_classes=["ml-grid-6-6"]):
                    with gr.Column(elem_classes=["viz-card"]):
                        gr.HTML('<div class="card-title">Global SHAP Feature Importance (Task 1 Champion)</div>')
                        gr.HTML(value=_render_shap_global_card_html())
                    with gr.Column(elem_classes=["viz-card"]):
                        gr.HTML('<div class="card-title">Sealed Test Audit &amp; Conformal Coverage</div>')
                        tm = metadata_json.get("test_metrics_calibrated", {})
                        ga = metadata_json.get("group_stratified_audit", {})
                        cf = metadata_json.get("conformal", {})
                        adv_tm = advancement_json.get("test_metrics", {})
                        mat_tm = matchup_json.get("test_metrics", {})
                        nlp_tm = nlp_json.get("test_metrics", {})
                        inv_tm = investment_json.get("test_metrics", {})
                        car_tm = career_json.get("test_metrics", {})
                        car_ea = career_json.get("engine_a_metrics", {})
                        gr.HTML(
                            f'<div class="exec-table-scroll">'
                            f'<table class="exec-table audit-table">'
                            f'<thead><tr><th class="col-pin">Governance Metric</th><th class="num">Value</th><th>Policy / Notes</th></tr></thead>'
                            f'<tbody>'
                            f'<tr><td class="col-pin">T1 Sealed Test PR / ROC</td><td class="num"><strong>{tm.get("pr_auc", 0):.3f} / {tm.get("roc_auc", 0):.3f}</strong></td><td>Brier {tm.get("brier_score", 0):.3f} &middot; {html.escape(str(metadata_json.get("calibration_method", "none")))}</td></tr>'
                            f'<tr><td class="col-pin">T1 Conformal (&alpha;=0.10)</td><td class="num"><strong>Cal {cf.get("empirical_cal_coverage", 0)*100:.1f}% / Test {cf.get("empirical_test_coverage", 0)*100:.1f}%</strong></td><td>Mondrian</td></tr>'
                            f'<tr><td class="col-pin">T2 Silhouette (k={clustering_json.get("k", 5)})</td><td class="num">{clustering_json.get("silhouette", 0):.4f}</td><td>45 sports &middot; 12 cols</td></tr>'
                            f'<tr><td class="col-pin">T3 OOF &rho; / RMSLE</td><td class="num">{delegation_json.get("metrics_oof", {}).get("spearman_rho", 0):.3f} / {delegation_json.get("metrics_oof", {}).get("rmsle", 0):.3f}</td><td>206 NOCs &middot; no leak</td></tr>'
                            f'<tr><td class="col-pin">T4 Road-to-Final</td><td class="num">AUC {adv_tm.get("roc_auc", 0):.3f} / PR {adv_tm.get("pr_auc", 0):.3f}</td><td>Brier {adv_tm.get("brier_score", 0):.3f} &middot; grouped</td></tr>'
                            f'<tr><td class="col-pin">T5 Match Win</td><td class="num">AUC {mat_tm.get("roc_auc", 0):.3f} / Acc {mat_tm.get("accuracy", 0)*100:.1f}%</td><td>Brier {mat_tm.get("brier_score", 0):.3f} &middot; sym</td></tr>'
                            f'<tr><td class="col-pin">T6 NLP Bio&rarr;Sport</td><td class="num">T1 {nlp_tm.get("top1_accuracy", 0)*100:.1f}% / T5 {nlp_tm.get("top5_accuracy", 0)*100:.1f}%</td><td>45 sports &middot; TF-IDF</td></tr>'
                            f'<tr><td class="col-pin">T7 Sport Inv. ROI</td><td class="num">AUC {inv_tm.get("roc_auc", 0):.3f} / PR {inv_tm.get("pr_auc", 0):.3f}</td><td>Unseen NOCs</td></tr>'
                            f'<tr><td class="col-pin">T8 Peak Age &amp; Curve</td><td class="num">MAE {car_ea.get("median_mae_years", 0):.2f}y / AUC {car_tm.get("roc_auc", 0):.3f}</td><td>Quantile + Curve</td></tr>'
                            f'</tbody></table></div>'
                        )

            with gr.Tab("Live Inference Feed & Feedback"):
                with gr.Column(elem_classes=["viz-card"]):
                    with gr.Row(elem_classes=["card-header"]):
                        gr.HTML('<div class="card-title">Recent Live Predictions &amp; User Feedback Stream (Last 50)</div>', elem_classes=["card-title-wrap"])
                        feed_refresh_btn = gr.Button("Refresh Feed", size="sm", elem_classes=["ml-sec-btn"], scale=0)
                        csv_btn = gr.DownloadButton("Export Audit CSV", value=str(mon.export_audit_csv()), size="sm", elem_classes=["ml-sec-btn"], scale=0)
                    feed_df = gr.Dataframe(value=mon.get_recent_events_df(50), interactive=False, wrap=True)

    def _refresh_all(feat_name: str):
        k = mon.get_kpi_summary(predictor.train_feature_stats)
        evs = mon.get_events()
        csv_path = str(mon.export_audit_csv())
        return (
            _render_mlops_kpis_html(k, metadata_json, clustering_json, delegation_json, advancement_json, matchup_json, nlp_json, investment_json, career_json),
            _render_lineage_ribbon_html(metadata_json, clustering_json, delegation_json, k, advancement_json, matchup_json, nlp_json, investment_json, career_json),
            plot_psi_drift_bar(k["drift_report"]),
            plot_feature_distribution_overlay(feat_name, evs, predictor.train_feature_stats),
            plot_latency_and_pred_shift(evs, predictor.test_probabilities_sample),
            mon.get_recent_events_df(50),
            csv_path,
            f'<span class="status-pill-ok">{html.escape(k["sync_mode"])} &middot; Max PSI {k["max_psi"]:.3f}</span>',
        )

    def _trigger_burst(feat_name: str):
        n = mon.simulate_drift_burst(predictor, n=15)
        out = list(_refresh_all(feat_name))
        out[-1] = f'<span class="status-pill-alert">Injected {n} extreme profiles — check PSI Alert!</span>'
        return out

    def _reset_demo(feat_name: str):
        rm = mon.reset_demo_buffer()
        out = list(_refresh_all(feat_name))
        out[-1] = f'<span class="status-pill-ok">Removed {rm} demo burst rows</span>'
        return out

    def _flush(feat_name: str):
        res = mon.flush_now(predictor.train_feature_stats)
        out = list(_refresh_all(feat_name))
        pill = "status-pill-ok" if res["synced"] else "status-pill-warn"
        msg = "Flushed tables & drift metrics to W&B!" if res["synced"] else f"Local buffer retained ({res['sync_mode']})"
        out[-1] = f'<span class="{pill}">{html.escape(msg)}</span>'
        return out

    mon_outs = [mlops_kpi_html, lineage_html, psi_plot, dist_plot, shift_plot, feed_df, csv_btn, mon_status]
    ref_btn.click(fn=_refresh_all, inputs=[feat_dd], outputs=mon_outs)
    burst_btn.click(fn=_trigger_burst, inputs=[feat_dd], outputs=mon_outs)
    reset_btn.click(fn=_reset_demo, inputs=[feat_dd], outputs=mon_outs)
    flush_btn.click(fn=_flush, inputs=[feat_dd], outputs=mon_outs)
    feed_refresh_btn.click(fn=_refresh_all, inputs=[feat_dd], outputs=mon_outs)
    feat_dd.change(
        fn=lambda fn: plot_feature_distribution_overlay(fn, mon.get_events(), predictor.train_feature_stats),
        inputs=[feat_dd], outputs=[dist_plot], show_progress="hidden",
    )
    arena_toggle.change(
        fn=lambda tv: plot_model_arena_comparison(baseline_json, metadata_json, clustering_json, delegation_json, tv, advancement_json, matchup_json, nlp_json, investment_json, career_json),
        inputs=[arena_toggle], outputs=[arena_plot], show_progress="hidden",
    )
    return {"kpi_html": mlops_kpi_html}
