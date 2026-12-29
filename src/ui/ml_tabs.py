"""Page 6 (AI Predictor & Studio) & Page 7 (W&B MLOps & Monitor) — Editorial Gradio 6 UI."""

import html
import json
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.config import ROOT_DIR, WANDB_ENTITY, WANDB_PROJECT
from src.ml.clustering import OlympicTwinMatcher
from src.ml.counterfactual import generate_counterfactuals
from src.ml.delegation import NOC_PRESETS, DelegationForecaster
from src.ml.features import OCCUPATION_CATEGORIES
from src.ml.predict import LEGEND_PRESETS, MedalPredictor
from src.mlops.monitoring import (
    DRIFT_CAT_FEATURES,
    DRIFT_NUMERIC_FEATURES,
    get_monitor,
    plot_feature_distribution_overlay,
    plot_latency_and_pred_shift,
    plot_model_arena_comparison,
    plot_psi_drift_bar,
)
from src.ui.chart_theme import apply_editorial_layout

MODELS_DIR = ROOT_DIR / "models"


def _load_json(name: str) -> dict[str, Any]:
    path = MODELS_DIR / name
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


class _MLServices:
    """Lazy singleton cache so Gradio app construction stays snappy."""

    def __init__(self) -> None:
        self.predictor: MedalPredictor | None = None
        self.matcher: OlympicTwinMatcher | None = None
        self.forecaster: DelegationForecaster | None = None

    def get_predictor(self) -> MedalPredictor:
        if self.predictor is None:
            self.predictor = MedalPredictor.load_default()
        return self.predictor

    def get_matcher(self) -> OlympicTwinMatcher:
        if self.matcher is None:
            self.matcher = OlympicTwinMatcher.from_local()
        return self.matcher

    def get_forecaster(self) -> DelegationForecaster:
        if self.forecaster is None:
            self.forecaster = DelegationForecaster.from_local()
        return self.forecaster


_SVC = _MLServices()


# ---------- HTML Rendering Helpers ----------

def _render_gauge_svg(prob: float, threshold: float, band: list[float]) -> str:
    """Semi-circular editorial SVG Podium Gauge with threshold tick & epistemic arc."""
    p = float(np.clip(prob, 0.0, 1.0))
    lo = float(np.clip(band[0], 0.0, 1.0))
    hi = float(np.clip(band[1], 0.0, 1.0))
    thr = float(np.clip(threshold, 0.0, 1.0))

    def _pt(frac: float, r: float = 68.0) -> tuple[float, float]:
        ang = np.pi * (1.0 - frac)
        return 95.0 + r * np.cos(ang), 90.0 - r * np.sin(ang)

    def _arc(f0: float, f1: float, r: float = 68.0) -> str:
        x0, y0 = _pt(f0, r)
        x1, y1 = _pt(f1, r)
        return f"M {x0:.1f} {y0:.1f} A {r:.1f} {r:.1f} 0 0 1 {x1:.1f} {y1:.1f}"

    tx0, ty0 = _pt(thr, 56.0)
    tx1, ty1 = _pt(thr, 79.0)
    color = "#C59B27" if p >= 0.55 else ("#0F5C6E" if p >= thr else "#64748B")
    return f"""
    <svg viewBox="0 0 190 108" width="190" height="108" role="img" aria-label="Medal probability gauge {p*100:.1f} percent">
      <path d="{_arc(0.0, 1.0)}" fill="none" stroke="#E2E8F0" stroke-width="14" stroke-linecap="round"/>
      <path d="{_arc(lo, hi)}" fill="none" stroke="rgba(15,92,110,0.22)" stroke-width="14" stroke-linecap="butt"/>
      <path d="{_arc(0.0, max(p, 0.005))}" fill="none" stroke="{color}" stroke-width="14" stroke-linecap="round"/>
      <line x1="{tx0:.1f}" y1="{ty0:.1f}" x2="{tx1:.1f}" y2="{ty1:.1f}" stroke="#0F172A" stroke-width="2.2"/>
      <text x="95" y="76" text-anchor="middle" font-family="JetBrains Mono, monospace" font-size="24" font-weight="700" fill="#0F172A">{p*100:.1f}%</text>
      <text x="95" y="95" text-anchor="middle" font-family="Inter, sans-serif" font-size="10" font-weight="600" fill="#64748B">90% band {lo*100:.0f}%–{hi*100:.0f}%</text>
      <text x="16" y="106" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#94A3B8">0%</text>
      <text x="155" y="106" font-family="JetBrains Mono, monospace" font-size="8.5" fill="#94A3B8">100%</text>
    </svg>
    """


def _render_verdict_html(
    pred: dict[str, Any],
    profile_name: str,
    user_inputs: dict[str, Any],
    actual_meta: dict[str, Any] | None,
    reveal_actual: bool,
) -> str:
    prob = float(pred["calibrated_probability"])
    thr = float(pred["decision_threshold"])
    band = pred.get("epistemic_band", [max(0.0, prob - 0.05), min(1.0, prob + 0.05)])
    conf = pred.get("conformal", {"label": "Uncertain", "tier": "uncertain"})
    tier_cls = (
        "status-pill-gold"
        if conf["tier"] == "medallist"
        else ("status-pill-ok" if conf["tier"] == "non_medallist" else "status-pill-warn")
    )
    members = pred.get("member_probabilities", {})
    member_pills = "".join(
        f'<span class="member-pill">{html.escape(k.upper())} {float(v)*100:.1f}%</span>'
        for k, v in members.items()
    )
    actual_html = ""
    if reveal_actual and actual_meta:
        m_cls = "status-pill-gold" if actual_meta["actual_is_medallist"] else "status-pill-warn"
        actual_html = (
            f'<span class="{m_cls}">Actual Paris 2024: {html.escape(actual_meta["medal_summary"])}</span>'
        )
    elif actual_meta:
        actual_html = '<span class="member-pill">Actual hidden (toggle Reveal below)</span>'

    verdict_txt = "Predicted Medallist" if pred["predicted_medallist"] else "Below Podium Threshold"
    sub_line = (
        f"{html.escape(str(user_inputs.get('country_code', '')))} · "
        f"{html.escape(str(user_inputs.get('primary_discipline', '')))} · "
        f"{float(user_inputs.get('age', 25)):.1f} yrs · "
        f"{int(user_inputs.get('num_events', 1))} event(s) · "
        f"thr {thr:.2f} · {float(pred.get('latency_ms', 0)):.1f} ms"
    )
    return f"""
    <div class="verdict-hero">
      <div class="verdict-gauge-wrap">{_render_gauge_svg(prob, thr, band)}</div>
      <div class="verdict-details">
        <div class="verdict-title-row">
          <span class="verdict-athlete-name">{html.escape(profile_name)}</span>
          <span class="{tier_cls}">Conformal: {html.escape(conf['label'])}</span>
          {actual_html}
        </div>
        <div class="verdict-sub">{sub_line} &middot; <strong>{verdict_txt}</strong></div>
        <div class="verdict-pills">
          <span style="font-size:10px;font-weight:600;color:#64748B;">Members:</span>
          {member_pills}
        </div>
        <div class="verdict-sub" style="font-size:10.5px;">
          Decision cut-off marker on arc = <strong>{thr*100:.0f}%</strong> (F1-optimal on calibration split). Calibration: <code>{html.escape(str(pred.get('calibration_method', 'none')))}</code>.
        </div>
      </div>
    </div>
    """


def _render_counterfactual_cards_html(cf: dict[str, Any]) -> str:
    levers = cf.get("levers", [])
    if not levers:
        return '<div class="table-empty">No actionable lever improvements found above current profile.</div>'
    cards = []
    for i, lv in enumerate(levers[:3], start=1):
        sign = "+" if lv["delta_pp"] >= 0 else ""
        neg_cls = " neg" if lv["delta_pp"] < 0 else ""
        cards.append(
            f"""
            <div class="cf-card">
              <div class="cf-cat">Lever {i} &middot; {html.escape(lv['category'])}</div>
              <div class="cf-title">{html.escape(lv['title'])}</div>
              <div class="cf-delta{neg_cls}">{sign}{lv['delta_pp']:.2f} pp &rarr; {lv['new_probability']*100:.1f}%</div>
              <div class="cf-detail">{html.escape(lv['detail'])}</div>
            </div>
            """
        )
    return f'<div class="cf-grid">{"".join(cards)}</div>'


def _render_duel_banner_html(duel: dict[str, Any]) -> str:
    pa = float(duel["pred_a"]["calibrated_probability"]) * 100.0
    pb = float(duel["pred_b"]["calibrated_probability"]) * 100.0
    edge = float(duel["edge_pp_a_minus_b"])
    share_a = (pa / max(pa + pb, 1e-3)) * 100.0
    edge_lbl = f"{duel['name_a'].split('(')[0].strip()} +{abs(edge):.1f} pp" if edge >= 0 else f"{duel['name_b'].split('(')[0].strip()} +{abs(edge):.1f} pp"
    return f"""
    <div class="duel-banner">
      <div class="duel-side side-a">
        <div style="font-size:11px;font-weight:700;color:#0F5C6E;">ATHLETE A</div>
        <div style="font-size:15px;font-weight:700;color:#0F172A;">{html.escape(duel['name_a'])}</div>
        <div class="duel-prob">{pa:.1f}%</div>
        <div style="font-size:10.5px;color:#64748B;">{html.escape(duel['pred_a']['conformal']['label'])}</div>
      </div>
      <div class="duel-vs">VS<br><span style="color:#0F172A;">{html.escape(edge_lbl)}</span></div>
      <div class="duel-side side-b">
        <div style="font-size:11px;font-weight:700;color:#85630D;">ATHLETE B</div>
        <div style="font-size:15px;font-weight:700;color:#0F172A;">{html.escape(duel['name_b'])}</div>
        <div class="duel-prob">{pb:.1f}%</div>
        <div style="font-size:10.5px;color:#64748B;">{html.escape(duel['pred_b']['conformal']['label'])}</div>
      </div>
      <div class="duel-bar-track"><div class="duel-bar-fill-a" style="width:{share_a:.1f}%;"></div></div>
    </div>
    """


def _render_duel_table_html(duel: dict[str, Any]) -> str:
    ra = duel["pred_a"]["input_row"]
    rb = duel["pred_b"]["input_row"]
    metrics = [
        ("Country (NOC)", ra.get("country_code", ""), rb.get("country_code", "")),
        ("Sport", ra.get("primary_discipline", ""), rb.get("primary_discipline", "")),
        ("Age (yrs)", f"{float(ra.get('age', 0)):.1f}", f"{float(rb.get('age', 0)):.1f}"),
        ("Events Entered", int(float(ra.get("num_events", 0))), int(float(rb.get("num_events", 0)))),
        ("Team Entries", int(float(ra.get("team_count", 0))), int(float(rb.get("team_count", 0)))),
        ("Podium Exposure", f"{float(ra.get('entry_podium_exposure', 0)):.3f}", f"{float(rb.get('entry_podium_exposure', 0)):.3f}"),
        ("NOC Field Share", f"{float(ra.get('noc_sport_field_share', 0))*100:.1f}%", f"{float(rb.get('noc_sport_field_share', 0))*100:.1f}%"),
        ("Coach Origin", ra.get("coach_nationality_match", ""), rb.get("coach_nationality_match", "")),
        ("NOC Tech Officials", int(float(ra.get("noc_tech_officials_count", 0))), int(float(rb.get("noc_tech_officials_count", 0)))),
    ]
    rows_html = "".join(
        f"<tr><td style='font-weight:600;color:#475569;'>{html.escape(str(lbl))}</td>"
        f"<td class='num' style='color:#0F5C6E;font-weight:600;'>{html.escape(str(va))}</td>"
        f"<td class='num' style='color:#85630D;font-weight:600;'>{html.escape(str(vb))}</td></tr>"
        for lbl, va, vb in metrics
    )
    return f"""
    <div class="stars-scroll" style="max-height:330px;width:100%;">
      <table class="results-table" style="width:100%;table-layout:fixed;">
        <thead><tr><th style="width:44%;">Pre-Games Signal</th><th class="num" style="width:28%;">{html.escape(duel['name_a'].split('(')[0].strip()[:18])}</th><th class="num" style="width:28%;">{html.escape(duel['name_b'].split('(')[0].strip()[:18])}</th></tr></thead>
        <tbody>{rows_html}</tbody>
      </table>
    </div>
    """


def _render_twins_html(match: dict[str, Any]) -> str:
    twins = match["top_twins"]
    rec_pills = "".join(
        f'<span class="member-pill" style="border-color:{r["color"]}55;color:#0F172A;">{html.escape(r["sport"])} ({r["affinity"]:.0f}%)</span>'
        for r in match["recommended_sports"]
    )
    items = []
    for i, t in enumerate(twins, start=1):
        cls = "twin-row top" if i == 1 else "twin-row"
        h_txt = f"{t['height_cm']:.0f} cm" if t["height_cm"] else "Height N/R"
        med_badge = f" · <span class='r-pill r-g'>{html.escape(t['medals_str'])}</span>" if t["is_medallist"] else ""
        items.append(
            f"""
            <div class="{cls}">
              <div class="twin-rank">#{i}</div>
              <div class="twin-info">
                <div class="twin-name">{html.escape(t['name'])} ({html.escape(t['country_code'])})</div>
                <div class="twin-meta">{html.escape(t['primary_discipline'])} &middot; {t['age']:.1f}y &middot; {h_txt} &middot; {html.escape(t['archetype'])}{med_badge}</div>
              </div>
              <div class="twin-sim">{t['similarity_pct']:.1f}%</div>
            </div>
            """
        )
    h_note = "Height-matched" if match.get("height_used") else "Height omitted (missing-safe masked distance)"
    return f"""
    <div style="margin-bottom:8px;">
      <div style="font-size:10px;font-weight:700;color:#64748B;text-transform:uppercase;margin-bottom:4px;">Top-3 Recommended Sports ({h_note})</div>
      <div style="display:flex;flex-wrap:wrap;gap:5px;">{rec_pills}</div>
    </div>
    <div class="twin-list">{"".join(items)}</div>
    """


def _render_twin_bio_html(match: dict[str, Any]) -> str:
    t = match["top_twins"][0]
    snippet = t["bio_snippet"].strip() or "No optional OIS bio snippet recorded for this Olympian."
    return f"""
    <div class="ath-bio" style="margin-top:8px;">
      <span class="ath-bio-lbl">#1 Olympic Twin &mdash; {html.escape(t['name'])} ({html.escape(t['country'])}):</span>
      {html.escape(t['primary_discipline'])} &middot; {html.escape(t['archetype'])} &middot; {t['num_events']} event(s) &middot; {html.escape(t['medals_str'])}.
      <br><span style="color:#475569;">&ldquo;{html.escape(snippet)}&rdquo;</span>
    </div>
    """


def _render_delegation_hero_html(noc_label: str, sim: dict[str, Any], actual_medals: int | None = None) -> str:
    actual_badge = (
        f'<span class="status-pill-gold">Actual Paris 2024: {actual_medals} medals</span>'
        if actual_medals is not None
        else ""
    )
    return f"""
    <div class="kpi-grid" style="grid-template-columns:repeat(4,minmax(0,1fr));margin-bottom:8px;">
      <div class="kpi-card">
        <div class="kpi-head"><span class="kpi-label">Expected</span><span class="kpi-chip kpi-chip--teal">Forecast</span></div>
        <div class="kpi-value">{sim['expected_medals']:.1f}</div>
        <div class="kpi-sub">{html.escape(noc_label)}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-head"><span class="kpi-label">80% Band</span><span class="kpi-chip kpi-chip--gold">OOF-Cal</span></div>
        <div class="kpi-value">{sim['conformal_low']:.0f}&ndash;{sim['conformal_high']:.0f}</div>
        <div class="kpi-sub">Conformal log residual</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-head"><span class="kpi-label">Proj. Rank</span><span class="kpi-chip kpi-chip--neutral">/ 206</span></div>
        <div class="kpi-value">#{sim['projected_rank']}</div>
        <div class="kpi-sub">vs 2024 medal table</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-head"><span class="kpi-label">Closest Peer</span><span class="kpi-chip kpi-chip--neutral">{html.escape(sim['closest_peer_noc'])}</span></div>
        <div class="kpi-value" style="font-size:17px;">{html.escape(sim['closest_peer_country'][:14])}</div>
        <div class="kpi-sub">Won {sim['closest_peer_actual']} medals</div>
      </div>
    </div>
    <div style="display:flex;align-items:center;gap:8px;margin-bottom:4px;">{actual_badge}</div>
    """


def _render_overperf_table_html(df: pd.DataFrame) -> str:
    rows = []
    for i, r in enumerate(df.itertuples(index=False), start=1):
        z = float(r.overperformance_z)
        pill_cls = "r-g" if z >= 0.8 else ("r-irm" if z <= -0.8 else "r-w")
        rows.append(
            f"<tr>"
            f"<td class='num r-muted'>{i}</td>"
            f"<td class='r-part'>{html.escape(str(r.country))} <span class='r-noc'>{html.escape(str(r.country_code))}</span></td>"
            f"<td class='num'>{int(r.total_athletes)}</td>"
            f"<td class='num' style='font-weight:700;'>{int(r.actual_medals)}</td>"
            f"<td class='num'>{float(r.expected_medals_oof):.1f}</td>"
            f"<td class='num'>{float(r.overperformance_delta):+.1f}</td>"
            f"<td class='badge-col'><span class='r-pill {pill_cls}'>{z:+.2f}&sigma;</span></td>"
            f"</tr>"
        )
    return f"""
    <div class="stars-scroll" style="max-height:335px;">
      <table class="results-table" style="table-layout:auto;">
        <thead><tr><th class="num">#</th><th>Country</th><th class="num">Ath.</th><th class="num">Act.</th><th class="num">Exp.</th><th class="num">&Delta;</th><th class="badge-col">Z-Score</th></tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table>
    </div>
    """


def _render_mlops_kpis_html(kpi: dict[str, Any], meta: dict[str, Any], cl_meta: dict[str, Any], dl_meta: dict[str, Any]) -> str:
    pr = float(meta.get("test_metrics_calibrated", {}).get("pr_auc", 0.0))
    rho = float(dl_meta.get("metrics_oof", {}).get("spearman_rho", 0.0))
    k_arch = int(cl_meta.get("k", 5))
    drift_status = kpi["drift_status"]
    drift_tone = "alert" if drift_status == "Drift Alert" else ("gold" if drift_status == "Watch" else "teal")
    sync_tone = "teal" if "Synced" in kpi["sync_mode"] else "neutral"
    sync_short = "Synced" if "Synced" in kpi["sync_mode"] else "Buffered"
    return f"""
    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-head"><span class="kpi-label">Production Suite</span><span class="kpi-chip kpi-chip--teal">3 Models</span></div>
        <div class="kpi-value">v2-final</div>
        <div class="kpi-sub">PR-AUC {pr:.3f} &middot; &rho; {rho:.3f} &middot; {k_arch} clusters</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-head"><span class="kpi-label">Live Queries</span><span class="kpi-chip kpi-chip--{sync_tone}">{sync_short}</span></div>
        <div class="kpi-value">{kpi['total_queries']:,}</div>
        <div class="kpi-sub">{kpi['unsynced_count']} pending buffer sync</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-head"><span class="kpi-label">Latency (p95)</span><span class="kpi-chip kpi-chip--neutral">{kpi['error_count']} err</span></div>
        <div class="kpi-value">{kpi['p95_latency_ms']:.1f} ms</div>
        <div class="kpi-sub">p50 {kpi['p50_latency_ms']:.1f} ms end-to-end</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-head"><span class="kpi-label">Input Drift (Max PSI)</span><span class="kpi-chip kpi-chip--{drift_tone}">{html.escape(drift_status)}</span></div>
        <div class="kpi-value">{kpi['max_psi']:.3f}</div>
        <div class="kpi-sub">Watch &ge;0.10 &middot; Alert &ge;0.25</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-head"><span class="kpi-label">User Feedback</span><span class="kpi-chip kpi-chip--gold">{kpi['total_feedback']} votes</span></div>
        <div class="kpi-value">{kpi['feedback_approval_pct']:.0f}%</div>
        <div class="kpi-sub">Rated accurate by reviewers</div>
      </div>
    </div>
    """


def _render_lineage_ribbon_html(meta: dict[str, Any], cl_meta: dict[str, Any], dl_meta: dict[str, Any], kpi: dict[str, Any]) -> str:
    base_url = f"https://wandb.ai/{WANDB_ENTITY}/{WANDB_PROJECT}" if WANDB_ENTITY else "https://wandb.ai"
    t1_url = meta.get("wandb_promotion_run_url") or base_url
    t2_url = cl_meta.get("wandb_promotion_run_url") or base_url
    t3_url = dl_meta.get("wandb_promotion_run_url") or base_url
    mon_url = kpi.get("wandb_url") or base_url
    return f"""
    <div class="lineage-ribbon">
      <div class="lineage-node">
        <div class="lineage-step">1. Source Data</div>
        <div class="lineage-title">58 Raw Kaggle CSVs</div>
        <div class="lineage-sub">11,113 ath &middot; 206 NOCs</div>
        <span style="font-size:10px;color:#64748B;">Untouched bronze layer</span>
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
        <div class="lineage-step">4. Tasks 2 &amp; 3 Models</div>
        <div class="lineage-title">Atlas &amp; Forecaster</div>
        <div class="lineage-sub">clusterer + deleg-forecaster</div>
        <div style="display:flex;gap:8px;">
          <a class="lineage-link" href="{html.escape(t2_url)}" target="_blank" rel="noopener">T2 &nearr;</a>
          <a class="lineage-link" href="{html.escape(t3_url)}" target="_blank" rel="noopener">T3 &nearr;</a>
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
        f"<tr><td class='num r-muted'>{i}</td><td class='r-part'>{html.escape(f['label'])}</td>"
        f"<td class='num'>{float(f['mean_abs_shap']):.4f}</td><td class='num'>{float(f['mean_signed_shap']):+.4f}</td></tr>"
        for i, f in enumerate(feats, start=1)
    )
    err = float(audit.get("max_additivity_error", 0.0))
    return f"""
    <div style="font-size:10.5px;color:#64748B;margin-bottom:6px;">
      Explainer: <code>{html.escape(str(audit.get('explainer_type', 'TreeExplainer')))}</code> &middot;
      Max additivity error: <code>{err:.2e}</code> &middot; Space: <code>{html.escape(str(audit.get('output_space', 'raw_log_odds')))}</code>
    </div>
    <div class="stars-scroll" style="max-height:290px;">
      <table class="results-table" style="table-layout:auto;">
        <thead><tr><th class="num">#</th><th>Pre-Games Feature</th><th class="num">Mean |SHAP|</th><th class="num">Mean Signed</th></tr></thead>
        <tbody>{rows}</tbody>
      </table>
    </div>
    """


# ---------- Page 6 Builder ----------

def build_ml_predictor_tab(athletes_df: pd.DataFrame) -> dict[str, Any]:
    """Build Page 6: 4-mode AI Predictor & Studio."""
    predictor = _SVC.get_predictor()
    matcher = _SVC.get_matcher()
    forecaster = _SVC.get_forecaster()
    refs = predictor.reference_tables

    country_choices = [(lbl, cc) for cc, lbl in sorted(refs["country_labels"].items(), key=lambda kv: kv[1])]
    sport_choices = list(refs["valid_sports"])
    gender_choices = list(refs["valid_genders"])
    coach_choices = ["Domestic", "Foreign", "Unknown", "None"]
    occ_choices = list(OCCUPATION_CATEGORIES)

    # Searchable real athlete list (top 300 medallists + legends first)
    top_ath = (
        athletes_df.sort_values(["gold_count", "total_medals", "num_events"], ascending=[False, False, False])
        .head(300)
    )
    ath_choices = [(f"{r.name} ({r.country_code} · {r.primary_discipline})", str(r.code)) for r in top_ath.itertuples(index=False)]
    default_code = LEGEND_PRESETS[0]["code"]  # Kaylia Nemour (ALG)
    init_inputs, init_actual = predictor.extract_athlete_inputs(default_code, athletes_df)
    init_pred = predictor.predict_athlete(init_inputs, include_shap=True, top_k=15)
    init_cf = generate_counterfactuals(predictor, init_inputs, init_pred["calibrated_probability"], top_k=3)

    # Keep lightweight dict state per browser session for feedback event_id & levers
    last_event_id_state = gr.State(value="")
    last_cf_levers_state = gr.State(value=init_cf["levers"])
    last_actual_state = gr.State(value=init_actual)

    with gr.Tabs(elem_classes=["ml-subtabs"]):
        # ==================== SUB-TAB 6A ====================
        with gr.Tab("Podium Scout & Counterfactual Lab"):
            with gr.Row(elem_classes=["legend-bar"]):
                gr.HTML('<span class="legend-bar-label">Olympic Legends:</span>')
                preset_btns: dict[str, gr.Button] = {}
                for preset in LEGEND_PRESETS:
                    preset_btns[preset["key"]] = gr.Button(
                        preset["label"], size="sm", elem_classes=["legend-chip-btn"], scale=0, min_width=60
                    )

            with gr.Row(elem_classes=["ml-grid-4-8"]):
                with gr.Column(scale=4, elem_classes=["viz-card"]):
                    gr.HTML('<div class="card-title" style="margin-bottom:6px;">Athlete Profile (Pre-Games)</div>')
                    real_picker = gr.Dropdown(
                        label="Load Real Paris 2024 Olympian",
                        choices=ath_choices,
                        value=default_code,
                        filterable=True,
                        allow_custom_value=False,
                    )
                    with gr.Row():
                        in_country = gr.Dropdown(label="Country (NOC)", choices=country_choices, value=init_inputs["country_code"])
                        in_sport = gr.Dropdown(label="Sport / Discipline", choices=sport_choices, value=init_inputs["primary_discipline"])
                    with gr.Row():
                        in_gender = gr.Radio(label="Gender", choices=gender_choices, value=init_inputs["gender"])
                        in_age = gr.Slider(label="Age (yrs)", minimum=12, maximum=65, step=0.5, value=init_inputs["age"])
                    with gr.Row():
                        in_height = gr.Slider(label="Height cm (0 = N/R)", minimum=0, maximum=222, step=1, value=float(init_inputs["height_cm"] or 0))
                        in_events = gr.Slider(label="Events Entered", minimum=1, maximum=8, step=1, value=int(init_inputs["num_events"]))
                    with gr.Row():
                        in_team = gr.Checkbox(label="Team / Relay Athlete", value=bool(init_inputs["is_team_athlete"]))
                        in_team_cnt = gr.Slider(label="Team Entries", minimum=0, maximum=3, step=1, value=int(init_inputs["team_count"]))
                    with gr.Row():
                        in_coach_match = gr.Dropdown(label="Coach Origin", choices=coach_choices, value=init_inputs["coach_nationality_match"])
                        in_langs = gr.Slider(label="Languages", minimum=0, maximum=7, step=1, value=int(init_inputs["num_languages"]))

                    with gr.Accordion("Advanced Pre-Games Context", open=False):
                        in_disc = gr.Slider(label="Disciplines Entered", minimum=1, maximum=3, step=1, value=int(init_inputs["num_disciplines"]))
                        in_occ = gr.Dropdown(label="Occupation Bucket", choices=occ_choices, value=init_inputs["occupation_category"])
                        in_bio_rich = gr.Slider(label="Bio Richness (0–8)", minimum=0, maximum=8, step=1, value=float(init_inputs["bio_richness_score"]))
                        with gr.Row():
                            in_rel = gr.Checkbox(label="Sporting Family", value=bool(init_inputs["has_sporting_relatives"]))
                            in_other = gr.Checkbox(label="Multi-Sport Bio", value=bool(init_inputs["has_other_sports"]))
                        with gr.Row():
                            in_mig_b = gr.Dropdown(label="Foreign-Born", choices=["No", "Yes", "Unknown"], value=str(init_inputs["is_migrant_birth"]) if init_inputs["is_migrant_birth"] in ("Yes", "No", "Unknown") else ("Yes" if init_inputs["is_migrant_birth"] else "No"))
                            in_mig_r = gr.Dropdown(label="Foreign-Resident", choices=["No", "Yes", "Unknown"], value=str(init_inputs["is_migrant_residence"]) if init_inputs["is_migrant_residence"] in ("Yes", "No", "Unknown") else ("Yes" if init_inputs["is_migrant_residence"] else "No"))

                    score_btn = gr.Button("Score Athlete & Explain", variant="primary", elem_classes=["ml-cta-btn"])
                    reveal_chk = gr.Checkbox(label="Reveal actual Paris 2024 result (for loaded athletes)", value=True)

                # Right Output Workspace
                with gr.Column(scale=8):
                    with gr.Column(elem_classes=["viz-card"]):
                        verdict_html = gr.HTML(
                            value=_render_verdict_html(init_pred, init_actual["name"], init_inputs, init_actual, True)
                        )

                    with gr.Column(elem_classes=["viz-card"]):
                        with gr.Row(elem_classes=["card-header"]):
                            gr.HTML('<div class="card-title">Local Exact TreeSHAP Explanation (Weighted Ensemble)</div>', elem_classes=["card-title-wrap"])
                            shap_k_radio = gr.Radio(choices=[("Top 10", 10), ("Top 15", 15)], value=10, show_label=False, container=False, elem_classes=["card-toggle"], scale=0)
                        shap_plot = gr.Plot(value=predictor.build_local_shap_figure(init_pred, top_k=10), show_label=False, container=False, elem_classes=["ml-plot-box"])
                        gr.HTML(
                            '<div class="shap-note">SHAP values show how this predictive model allocates log-odds credit relative to the training background; they do not establish causality or fairness.</div>'
                        )

                    with gr.Column(elem_classes=["viz-card"]):
                        gr.HTML('<div class="card-title" style="margin-bottom:8px;">Counterfactual &ldquo;Path to Podium&rdquo; (Immutable traits locked)</div>')
                        cf_html = gr.HTML(value=_render_counterfactual_cards_html(init_cf))
                        with gr.Row(elem_classes=["cf-btn-row"]):
                            apply_cf_1 = gr.Button("Apply Lever 1", size="sm", elem_classes=["ml-sec-btn"], scale=1, min_width=80)
                            apply_cf_2 = gr.Button("Apply Lever 2", size="sm", elem_classes=["ml-sec-btn"], scale=1, min_width=80)
                            apply_cf_3 = gr.Button("Apply Lever 3", size="sm", elem_classes=["ml-sec-btn"], scale=1, min_width=80)

                    with gr.Row(elem_classes=["feedback-strip"]):
                        gr.HTML('<span style="font-size:11px;font-weight:600;color:#334155;white-space:nowrap;">W&amp;B Feedback:</span>')
                        fb_note = gr.Textbox(placeholder="Optional note (injury, form, upset)…", show_label=False, container=False)
                        fb_up = gr.Button("Looks Accurate", size="sm", elem_classes=["ml-sec-btn"], scale=0)
                        fb_down = gr.Button("Surprising / Off", size="sm", elem_classes=["ml-alert-btn"], scale=0)
                        fb_status = gr.HTML('<span style="font-size:10.5px;color:#64748B;white-space:nowrap;">Ready</span>')

        # ==================== SUB-TAB 6B ====================
        with gr.Tab("Head-to-Head Duel"):
            with gr.Row(elem_classes=["legend-bar"]):
                gr.HTML('<span class="legend-bar-label">Quick Matchups:</span>')
                duel_p1 = gr.Button("Nemour vs Biles", size="sm", elem_classes=["legend-chip-btn"], scale=0)
                duel_p2 = gr.Button("Marchand vs Duplantis", size="sm", elem_classes=["legend-chip-btn"], scale=0)
                duel_p3 = gr.Button("Khelif vs Djokovic", size="sm", elem_classes=["legend-chip-btn"], scale=0)

            with gr.Column(elem_classes=["viz-card"]):
                with gr.Row():
                    duel_a = gr.Dropdown(label="Athlete A (Teal)", choices=ath_choices, value="1545688", filterable=True)
                    duel_b = gr.Dropdown(label="Athlete B (Gold)", choices=ath_choices, value="1959861", filterable=True)
                    duel_btn = gr.Button("Run Duel", variant="primary", elem_classes=["ml-cta-btn"], scale=0)

            init_ua, init_ma = predictor.extract_athlete_inputs("1545688", athletes_df)
            init_ub, init_mb = predictor.extract_athlete_inputs("1959861", athletes_df)
            init_duel = predictor.predict_duel(init_ua, init_ub, f"{init_ma['name']} ({init_ma['country_code']})", f"{init_mb['name']} ({init_mb['country_code']})")

            with gr.Column(elem_classes=["viz-card"]):
                duel_banner_html = gr.HTML(value=_render_duel_banner_html(init_duel))
            with gr.Row(elem_classes=["ml-grid-7-5"]):
                with gr.Column(scale=7, elem_classes=["viz-card"]):
                    gr.HTML('<div class="card-title" style="margin-bottom:4px;">Differential SHAP Tug-of-War (&Delta;SHAP = A &minus; B)</div>')
                    duel_plot = gr.Plot(value=init_duel["duel_shap_fig"], show_label=False, container=False, elem_classes=["ml-plot-box"])
                with gr.Column(scale=5, elem_classes=["viz-card"]):
                    gr.HTML('<div class="card-title" style="margin-bottom:4px;">Pre-Games Tale of the Tape</div>')
                    duel_table_html = gr.HTML(value=_render_duel_table_html(init_duel))

        # ==================== SUB-TAB 6C ====================
        with gr.Tab("Olympic Twin & 45-Sport Atlas"):
            with gr.Column(elem_classes=["viz-card"]):
                with gr.Row(elem_classes=["card-header"]):
                    gr.HTML('<div class="card-title">45-Discipline Archetype Atlas (100%-Coverage Pre-Games Features)</div>', elem_classes=["card-title-wrap"])
                    atlas_mode = gr.Radio(
                        choices=[("PCA Biplot (45)", "pca"), ("MDS Distance (45)", "mds"), ("Biometric (14)", "biometric")],
                        value="pca",
                        show_label=False,
                        container=False,
                        elem_classes=["card-toggle"],
                        scale=0,
                    )
                init_twin = matcher.find_twins({"age": 24, "height_cm": 175, "gender": "Female", "num_events": 2, "is_team_athlete": False})
                atlas_plot = gr.Plot(
                    value=matcher.plot_sport_atlas_plotly(view_mode="pca", user_xy=init_twin["user_pca_xy"], highlight_sport=init_twin["highlight_sport"]),
                    show_label=False,
                    container=False,
                    elem_classes=["ml-plot-tall"],
                )

            with gr.Row(elem_classes=["ml-grid-5-7"]):
                with gr.Column(scale=5, elem_classes=["viz-card"]):
                    gr.HTML('<div class="card-title" style="margin-bottom:6px;">Find Your Olympic Twin (11,113 Indexed)</div>')
                    with gr.Row():
                        tw_age = gr.Slider(label="Your Age", minimum=14, maximum=60, step=1, value=24)
                        tw_height = gr.Slider(label="Height cm (0 = Skip)", minimum=0, maximum=220, step=1, value=175)
                    with gr.Row():
                        tw_gender = gr.Radio(label="Gender", choices=["Female", "Male"], value="Female")
                        tw_team = gr.Checkbox(label="Prefer Team Sports", value=False)
                    with gr.Row():
                        tw_events = gr.Slider(label="Events / Variety", minimum=1, maximum=6, step=1, value=2)
                        tw_langs = gr.Slider(label="Languages", minimum=1, maximum=6, step=1, value=2)
                    tw_btn = gr.Button("Find My Olympic Twin", variant="primary", elem_classes=["ml-cta-btn"])
                    tw_list_html = gr.HTML(value=_render_twins_html(init_twin))

                with gr.Column(scale=7, elem_classes=["viz-card"]):
                    gr.HTML('<div class="card-title" style="margin-bottom:4px;">You vs #1 Olympic Twin vs Sport Median</div>')
                    tw_radar_plot = gr.Plot(value=matcher.plot_twin_radar_plotly(init_twin), show_label=False, container=False, elem_classes=["ml-plot-box"])
                    tw_bio_html = gr.HTML(value=_render_twin_bio_html(init_twin))

        # ==================== SUB-TAB 6D ====================
        with gr.Tab("Delegation Simulator & Overperformance"):
            with gr.Row(elem_classes=["legend-bar"]):
                gr.HTML('<span class="legend-bar-label">NOC Presets:</span>')
                noc_btns: dict[str, gr.Button] = {}
                for cc in NOC_PRESETS:
                    noc_btns[cc] = gr.Button(cc, size="sm", elem_classes=["legend-chip-btn"], scale=0, min_width=46)

            init_alg = forecaster.noc_profiles.get("ALG", list(forecaster.noc_profiles.values())[0])
            init_sim = forecaster.simulate_delegation(init_alg)

            with gr.Row(elem_classes=["ml-grid-5-7"]):
                with gr.Column(scale=5, elem_classes=["viz-card"]):
                    gr.HTML('<div class="card-title" style="margin-bottom:6px;">Build Your Delegation (Pre-Games Levers)</div>')
                    with gr.Row():
                        dl_ath = gr.Slider(label="Total Athletes", minimum=1, maximum=650, step=1, value=int(init_alg["total_athletes"]))
                        dl_sports = gr.Slider(label="Sports Breadth", minimum=1, maximum=45, step=1, value=int(init_alg["num_sports"]))
                    with gr.Row():
                        dl_teams = gr.Slider(label="Teams Entered", minimum=0, maximum=85, step=1, value=int(init_alg["total_teams"]))
                        dl_coaches = gr.Slider(label="Coaches", minimum=0, maximum=90, step=1, value=int(init_alg["total_coaches"]))
                    with gr.Row():
                        dl_off = gr.Slider(label="Tech Officials", minimum=0, maximum=80, step=1, value=int(init_alg["noc_tech_officials_count"]))
                        dl_fem = gr.Slider(label="Female Share (%)", minimum=0, maximum=100, step=1, value=float(round(init_alg["female_pct"])))
                    with gr.Row():
                        dl_multi = gr.Slider(label="Multi-Event (%)", minimum=0, maximum=100, step=1, value=float(round(init_alg["multi_event_pct"])))
                        dl_age = gr.Slider(label="Avg Age (yrs)", minimum=18, maximum=38, step=0.5, value=float(round(init_alg["avg_age"], 1)))
                    with gr.Row():
                        dl_cont = gr.Dropdown(label="Continent", choices=forecaster.valid_continents, value=init_alg["continent"])
                        dl_host = gr.Checkbox(label="Host Nation Boost", value=bool(init_alg["is_host_country"] > 0.5))
                    dl_btn = gr.Button("Simulate Delegation", variant="primary", elem_classes=["ml-cta-btn"])

                with gr.Column(scale=7, elem_classes=["viz-card"]):
                    dl_hero_html = gr.HTML(value=_render_delegation_hero_html(f"{init_alg['country']} (ALG)", init_sim, int(init_alg["actual_medals"])))
                    gr.HTML('<div class="card-title" style="margin-bottom:2px;">Marginal Lever Sensitivity (&Delta; Expected Medals)</div>')
                    dl_sens_plot = gr.Plot(value=forecaster.plot_sensitivity_bar(init_sim), show_label=False, container=False, elem_classes=["ml-plot-compact"])

            with gr.Row(elem_classes=["ml-grid-6-6"]):
                with gr.Column(scale=6, elem_classes=["viz-card"]):
                    with gr.Row(elem_classes=["card-header"]):
                        gr.HTML('<div class="card-title">Actual vs Expected Medals (206 NOCs, Out-of-Fold)</div>', elem_classes=["card-title-wrap"])
                        dl_scope = gr.Radio(choices=[("All 206", "all"), ("Medalling", "medalling"), ("Small <50", "small")], value="all", show_label=False, container=False, elem_classes=["card-toggle"], scale=0)
                    dl_scatter_plot = gr.Plot(value=forecaster.plot_overperformance_scatter(scope="all", highlight_noc="ALG"), show_label=False, container=False, elem_classes=["ml-plot-box"])

                with gr.Column(scale=6, elem_classes=["viz-card"]):
                    with gr.Row(elem_classes=["card-header"]):
                        gr.HTML('<div class="card-title">Punching Above Their Weight Index</div>', elem_classes=["card-title-wrap"])
                        dl_rank_mode = gr.Radio(choices=[("Top Over.", "overperformers"), ("Small <50", "small"), ("Below Exp.", "underperformers")], value="overperformers", show_label=False, container=False, elem_classes=["card-toggle"], scale=0)
                    dl_table_html = gr.HTML(value=_render_overperf_table_html(forecaster.get_overperformance_table("overperformers")))

    # ---------- Callbacks for Page 6 ----------
    pred_inputs = [
        in_country, in_sport, in_gender, in_age, in_height, in_events,
        in_team, in_team_cnt, in_coach_match, in_langs, in_disc, in_occ,
        in_bio_rich, in_rel, in_other, in_mig_b, in_mig_r, shap_k_radio, reveal_chk,
    ]

    def _pack_inputs(cc, sp, gen, age, ht, ev, tm, tc, cm, lng, disc, occ, br, rel, oth, mb, mr) -> dict[str, Any]:
        return {
            "country_code": cc,
            "primary_discipline": sp,
            "gender": gen,
            "age": float(age),
            "height_cm": None if float(ht or 0) <= 0 else float(ht),
            "has_height": float(ht or 0) > 0,
            "num_events": int(ev),
            "is_team_athlete": bool(tm),
            "team_count": int(tc),
            "has_coach": cm != "None",
            "coach_nationality_match": cm,
            "num_languages": int(lng),
            "num_disciplines": int(disc),
            "occupation_category": occ,
            "bio_richness_score": float(br),
            "has_sporting_relatives": bool(rel),
            "has_other_sports": bool(oth),
            "is_migrant_birth": mb,
            "is_migrant_residence": mr,
        }

    def _run_score(cc, sp, gen, age, ht, ev, tm, tc, cm, lng, disc, occ, br, rel, oth, mb, mr, top_k, reveal, actual_meta):
        u_in = _pack_inputs(cc, sp, gen, age, ht, ev, tm, tc, cm, lng, disc, occ, br, rel, oth, mb, mr)
        res = predictor.predict_athlete(u_in, include_shap=True, top_k=15)
        cf = generate_counterfactuals(predictor, u_in, res["calibrated_probability"], top_k=3)
        name = actual_meta["name"] if (actual_meta and actual_meta.get("country_code") == cc and actual_meta.get("primary_discipline") == sp) else f"Custom Profile ({cc})"
        meta_show = actual_meta if (actual_meta and actual_meta.get("country_code") == cc and actual_meta.get("primary_discipline") == sp) else None
        eid = get_monitor().log_prediction(
            task="predictor",
            profile_summary=f"{name} · {sp}",
            prediction_value=res["calibrated_probability"],
            conformal_label=res["conformal"]["label"],
            latency_ms=res["latency_ms"],
            features=res["input_row"],
            model_version="ensemble_v2",
            train_feature_stats=predictor.train_feature_stats,
        )
        return (
            _render_verdict_html(res, name, u_in, meta_show, bool(reveal)),
            predictor.build_local_shap_figure(res, top_k=int(top_k)),
            _render_counterfactual_cards_html(cf),
            eid,
            cf["levers"],
            f'<span style="font-size:10.5px;color:#0F5C6E;">Logged #{html.escape(eid)}</span>',
        )

    def _load_real_and_score(code: str, top_k: int, reveal: bool):
        if not code:
            return [gr.skip()] * 24
        u_in, actual_meta = predictor.extract_athlete_inputs(str(code), athletes_df)
        res = predictor.predict_athlete(u_in, include_shap=True, top_k=15)
        cf = generate_counterfactuals(predictor, u_in, res["calibrated_probability"], top_k=3)
        eid = get_monitor().log_prediction(
            task="predictor",
            profile_summary=f"{actual_meta['name']} ({actual_meta['country_code']})",
            prediction_value=res["calibrated_probability"],
            conformal_label=res["conformal"]["label"],
            latency_ms=res["latency_ms"],
            features=res["input_row"],
            model_version="ensemble_v2",
            train_feature_stats=predictor.train_feature_stats,
        )
        mb = u_in["is_migrant_birth"]
        mb_s = mb if mb in ("Yes", "No", "Unknown") else ("Yes" if mb else "No")
        mr = u_in["is_migrant_residence"]
        mr_s = mr if mr in ("Yes", "No", "Unknown") else ("Yes" if mr else "No")
        return (
            u_in["country_code"], u_in["primary_discipline"], u_in["gender"], float(u_in["age"]),
            float(u_in["height_cm"] or 0), int(u_in["num_events"]), bool(u_in["is_team_athlete"]),
            int(u_in["team_count"]), u_in["coach_nationality_match"], int(u_in["num_languages"]),
            int(u_in["num_disciplines"]), u_in["occupation_category"], float(u_in["bio_richness_score"]),
            bool(u_in["has_sporting_relatives"]), bool(u_in["has_other_sports"]), mb_s, mr_s,
            _render_verdict_html(res, actual_meta["name"], u_in, actual_meta, bool(reveal)),
            predictor.build_local_shap_figure(res, top_k=int(top_k)),
            _render_counterfactual_cards_html(cf),
            eid, cf["levers"], actual_meta,
            f'<span style="font-size:10.5px;color:#0F5C6E;">Logged #{html.escape(eid)}</span>',
        )

    score_outputs = [verdict_html, shap_plot, cf_html, last_event_id_state, last_cf_levers_state, fb_status]
    load_outputs = [
        in_country, in_sport, in_gender, in_age, in_height, in_events,
        in_team, in_team_cnt, in_coach_match, in_langs, in_disc, in_occ,
        in_bio_rich, in_rel, in_other, in_mig_b, in_mig_r,
        verdict_html, shap_plot, cf_html, last_event_id_state, last_cf_levers_state, last_actual_state, fb_status,
    ]

    score_btn.click(fn=_run_score, inputs=[*pred_inputs, last_actual_state], outputs=score_outputs)
    shap_k_radio.change(fn=_run_score, inputs=[*pred_inputs, last_actual_state], outputs=score_outputs, show_progress="hidden")
    reveal_chk.change(fn=_run_score, inputs=[*pred_inputs, last_actual_state], outputs=score_outputs, show_progress="hidden")
    real_picker.change(fn=_load_real_and_score, inputs=[real_picker, shap_k_radio, reveal_chk], outputs=load_outputs)

    for preset in LEGEND_PRESETS:
        def _make_preset_fn(pcode: str):
            def _fn(top_k: int, reveal: bool):
                out = list(_load_real_and_score(pcode, top_k, reveal))
                return [pcode, *out]
            return _fn
        preset_btns[preset["key"]].click(
            fn=_make_preset_fn(preset["code"]),
            inputs=[shap_k_radio, reveal_chk],
            outputs=[real_picker, *load_outputs],
        )

    # Apply counterfactual levers
    def _make_apply_lever(idx: int):
        def _apply(levers, cc, sp, gen, age, ht, ev, tm, tc, cm, lng, disc, occ, br, rel, oth, mb, mr, top_k, reveal, actual_meta):
            if not levers or idx >= len(levers):
                return [gr.skip()] * 23
            patch = levers[idx].get("patch", {})
            u_in = _pack_inputs(cc, sp, gen, age, ht, ev, tm, tc, cm, lng, disc, occ, br, rel, oth, mb, mr)
            for k, v in patch.items():
                u_in[k] = v
            res = predictor.predict_athlete(u_in, include_shap=True, top_k=15)
            cf = generate_counterfactuals(predictor, u_in, res["calibrated_probability"], top_k=3)
            eid = get_monitor().log_prediction(
                task="predictor",
                profile_summary=f"[Lever {idx+1}] {u_in['country_code']} · {u_in['primary_discipline']}",
                prediction_value=res["calibrated_probability"],
                conformal_label=res["conformal"]["label"],
                latency_ms=res["latency_ms"],
                features=res["input_row"],
                model_version="ensemble_v2",
                train_feature_stats=predictor.train_feature_stats,
            )
            return (
                float(u_in["age"]), int(u_in["num_events"]), bool(u_in["is_team_athlete"]),
                int(u_in["team_count"]), str(u_in["coach_nationality_match"]), int(u_in["num_disciplines"]),
                float(u_in["bio_richness_score"]),
                _render_verdict_html(res, f"Simulated Lever ({u_in['country_code']})", u_in, None, False),
                predictor.build_local_shap_figure(res, top_k=int(top_k)),
                _render_counterfactual_cards_html(cf),
                eid, cf["levers"],
                f'<span style="font-size:10.5px;color:#0F5C6E;">Applied lever &amp; logged #{html.escape(eid)}</span>',
            )
        return _apply

    for i, btn in enumerate((apply_cf_1, apply_cf_2, apply_cf_3)):
        btn.click(
            fn=_make_apply_lever(i),
            inputs=[last_cf_levers_state, *pred_inputs, last_actual_state],
            outputs=[in_age, in_events, in_team, in_team_cnt, in_coach_match, in_disc, in_bio_rich, *score_outputs],
        )

    # Feedback buttons
    def _send_fb(eid: str, note: str, rating: str) -> str:
        info = get_monitor().log_feedback(eid or "current", rating=rating, note=note)
        return f'<span class="status-pill-ok">Saved to W&amp;B (#{info["total_feedback"]} &middot; {info["approval_rate"]:.0f}% agree)</span>'

    fb_up.click(fn=lambda e, n: _send_fb(e, n, "accurate"), inputs=[last_event_id_state, fb_note], outputs=[fb_status])
    fb_down.click(fn=lambda e, n: _send_fb(e, n, "off"), inputs=[last_event_id_state, fb_note], outputs=[fb_status])

    # Duel callbacks
    def _run_duel(code_a: str, code_b: str):
        ua, ma = predictor.extract_athlete_inputs(str(code_a), athletes_df)
        ub, mb = predictor.extract_athlete_inputs(str(code_b), athletes_df)
        na = f"{ma['name']} ({ma['country_code']})"
        nb = f"{mb['name']} ({mb['country_code']})"
        duel = predictor.predict_duel(ua, ub, na, nb, top_k=10)
        get_monitor().log_prediction(
            task="duel",
            profile_summary=f"{ma['name'][:14]} vs {mb['name'][:14]}",
            prediction_value=f"{duel['winner_name'].split('(')[0].strip()} +{abs(duel['edge_pp_a_minus_b']):.1f}pp",
            conformal_label="Duel ΔSHAP",
            latency_ms=duel["pred_a"]["latency_ms"] + duel["pred_b"]["latency_ms"],
            features=duel["pred_a"]["input_row"],
        )
        return _render_duel_banner_html(duel), duel["duel_shap_fig"], _render_duel_table_html(duel)

    duel_btn.click(fn=_run_duel, inputs=[duel_a, duel_b], outputs=[duel_banner_html, duel_plot, duel_table_html])
    for dbtn, ca, cb in ((duel_p1, "1545688", "1959861"), (duel_p2, "1909294", "1569203"), (duel_p3, "1540353", "1956398")):
        dbtn.click(fn=lambda a=ca, b=cb: (a, b, *_run_duel(a, b)), inputs=[], outputs=[duel_a, duel_b, duel_banner_html, duel_plot, duel_table_html])

    # Twin & Atlas callbacks
    def _run_twin(age, ht, gen, tm, ev, lng, mode):
        prof = {
            "age": float(age),
            "height_cm": None if float(ht or 0) <= 0 else float(ht),
            "gender": gen,
            "is_team_athlete": bool(tm),
            "num_events": int(ev),
            "num_languages": int(lng),
        }
        m = matcher.find_twins(prof, top_k=5)
        get_monitor().log_prediction(
            task="twin",
            profile_summary=f"{age:.0f}y {gen[0]} · {'Team' if tm else 'Solo'}",
            prediction_value=f"{m['top_twins'][0]['name']} ({m['top_twins'][0]['similarity_pct']}%)",
            conformal_label=m["top_twins"][0]["archetype"],
            latency_ms=4.1,
        )
        return (
            matcher.plot_sport_atlas_plotly(view_mode=mode, user_xy=m["user_pca_xy"], highlight_sport=m["highlight_sport"]),
            _render_twins_html(m),
            matcher.plot_twin_radar_plotly(m),
            _render_twin_bio_html(m),
        )

    tw_btn.click(fn=_run_twin, inputs=[tw_age, tw_height, tw_gender, tw_team, tw_events, tw_langs, atlas_mode], outputs=[atlas_plot, tw_list_html, tw_radar_plot, tw_bio_html])
    atlas_mode.change(fn=_run_twin, inputs=[tw_age, tw_height, tw_gender, tw_team, tw_events, tw_langs, atlas_mode], outputs=[atlas_plot, tw_list_html, tw_radar_plot, tw_bio_html], show_progress="hidden")

    # Delegation callbacks
    def _run_deleg(n_ath, n_sp, n_tm, n_co, n_off, fem, multi, age, cont, host, scope, rmode):
        inp = {
            "total_athletes": n_ath, "num_sports": n_sp, "total_teams": n_tm,
            "total_coaches": n_co, "noc_tech_officials_count": n_off, "female_pct": fem,
            "multi_event_pct": multi, "avg_age": age, "continent": cont, "is_host_country": host,
        }
        sim = forecaster.simulate_delegation(inp)
        get_monitor().log_prediction(
            task="delegation",
            profile_summary=f"Sim {int(n_ath)} ath · {int(n_sp)} sports",
            prediction_value=f"{sim['expected_medals']:.1f} medals",
            conformal_label=f"80% [{sim['conformal_low']:.0f}–{sim['conformal_high']:.0f}]",
            latency_ms=5.0,
        )
        return (
            _render_delegation_hero_html(f"Custom ({cont})", sim, None),
            forecaster.plot_sensitivity_bar(sim),
            forecaster.plot_overperformance_scatter(scope=scope),
            _render_overperf_table_html(forecaster.get_overperformance_table(rmode)),
        )

    dl_btn.click(fn=_run_deleg, inputs=[dl_ath, dl_sports, dl_teams, dl_coaches, dl_off, dl_fem, dl_multi, dl_age, dl_cont, dl_host, dl_scope, dl_rank_mode], outputs=[dl_hero_html, dl_sens_plot, dl_scatter_plot, dl_table_html])
    dl_scope.change(fn=lambda s: forecaster.plot_overperformance_scatter(scope=s), inputs=[dl_scope], outputs=[dl_scatter_plot], show_progress="hidden")
    dl_rank_mode.change(fn=lambda m: _render_overperf_table_html(forecaster.get_overperformance_table(m)), inputs=[dl_rank_mode], outputs=[dl_table_html], show_progress="hidden")

    for cc in NOC_PRESETS:
        def _make_noc_fn(code: str):
            def _fn(scope, rmode):
                prof = forecaster.noc_profiles[code]
                sim = forecaster.simulate_delegation(prof)
                return (
                    int(prof["total_athletes"]), int(prof["num_sports"]), int(prof["total_teams"]),
                    int(prof["total_coaches"]), int(prof["noc_tech_officials_count"]),
                    float(round(prof["female_pct"])), float(round(prof["multi_event_pct"])),
                    float(round(prof["avg_age"], 1)), prof["continent"], bool(prof["is_host_country"] > 0.5),
                    _render_delegation_hero_html(f"{prof['country']} ({code})", sim, int(prof["actual_medals"])),
                    forecaster.plot_sensitivity_bar(sim),
                    forecaster.plot_overperformance_scatter(scope=scope, highlight_noc=code),
                    _render_overperf_table_html(forecaster.get_overperformance_table(rmode)),
                )
            return _fn
        noc_btns[cc].click(
            fn=_make_noc_fn(cc),
            inputs=[dl_scope, dl_rank_mode],
            outputs=[dl_ath, dl_sports, dl_teams, dl_coaches, dl_off, dl_fem, dl_multi, dl_age, dl_cont, dl_host, dl_hero_html, dl_sens_plot, dl_scatter_plot, dl_table_html],
        )

    return {"verdict_html": verdict_html}


# ---------- Page 7 Builder ----------

def build_ml_monitoring_tab() -> dict[str, Any]:
    """Build Page 7: W&B MLOps & Monitor Command Center."""
    predictor = _SVC.get_predictor()
    mon = get_monitor()
    baseline_json = _load_json("baseline_comparison.json")
    metadata_json = _load_json("metadata.json")
    clustering_json = _load_json("clustering_metadata.json")
    delegation_json = _load_json("delegation_metadata.json")

    kpi = mon.get_kpi_summary(predictor.train_feature_stats)
    mlops_kpi_html = gr.HTML(
        value=_render_mlops_kpis_html(kpi, metadata_json, clustering_json, delegation_json),
        elem_classes=["kpi-row-wrap"],
    )
    with gr.Column(elem_classes=["viz-card"]):
        gr.HTML('<div class="card-title" style="margin-bottom:8px;">End-to-End W&amp;B Lineage: Dataset &rarr; Experiments &rarr; Production Artifacts &rarr; Live Monitor</div>')
        lineage_html = gr.HTML(value=_render_lineage_ribbon_html(metadata_json, clustering_json, delegation_json, kpi))

    drift_features = list(DRIFT_NUMERIC_FEATURES) + list(DRIFT_CAT_FEATURES)

    with gr.Tabs(elem_classes=["ml-subtabs"]):
        # ==================== SUB-TAB 7A ====================
        with gr.Tab("Live Drift & Telemetry"):
            with gr.Row(elem_classes=["legend-bar"]):
                gr.HTML('<span class="legend-bar-label">Telemetry Controls:</span>')
                ref_btn = gr.Button("Refresh Telemetry", size="sm", elem_classes=["ml-sec-btn"], scale=0)
                burst_btn = gr.Button("Simulate Drift Burst (15)", size="sm", elem_classes=["ml-alert-btn"], scale=0)
                reset_btn = gr.Button("Reset Demo Buffer", size="sm", elem_classes=["ml-sec-btn"], scale=0)
                flush_btn = gr.Button("Flush to W&B Now", size="sm", elem_classes=["ml-cta-btn"], scale=0)
                mon_status = gr.HTML(f'<span class="status-pill-ok">{html.escape(kpi["sync_mode"])}</span>')

            with gr.Row(elem_classes=["ml-grid-6-6"]):
                with gr.Column(scale=6, elem_classes=["viz-card"]):
                    gr.HTML('<div class="card-title" style="margin-bottom:4px;">Feature Drift PSI (Live vs Paris 2024 Train)</div>')
                    psi_plot = gr.Plot(value=plot_psi_drift_bar(kpi["drift_report"]), show_label=False, container=False, elem_classes=["ml-plot-box"])
                with gr.Column(scale=6, elem_classes=["viz-card"]):
                    with gr.Row(elem_classes=["card-header"]):
                        gr.HTML('<div class="card-title">Distribution Overlay: Live vs Train</div>', elem_classes=["card-title-wrap"])
                        feat_dd = gr.Dropdown(choices=drift_features, value="age", show_label=False, container=False, scale=0, min_width=150)
                    dist_plot = gr.Plot(
                        value=plot_feature_distribution_overlay("age", mon.get_events(), predictor.train_feature_stats),
                        show_label=False, container=False, elem_classes=["ml-plot-box"],
                    )

            with gr.Column(elem_classes=["viz-card"]):
                gr.HTML('<div class="card-title" style="margin-bottom:4px;">Prediction Probability Shift (Live Queries vs Sealed Test)</div>')
                shift_plot = gr.Plot(
                    value=plot_latency_and_pred_shift(mon.get_events(), predictor.test_probabilities_sample),
                    show_label=False, container=False, elem_classes=["ml-plot-box"],
                )
                gr.HTML('<div class="shap-note">PSI measures input distribution shift, not accuracy loss directly. Combine Watch (&ge;0.10) / Alert (&ge;0.25) flags with human feedback and periodic relabeled audits before retraining.</div>')

        # ==================== SUB-TAB 7B ====================
        with gr.Tab("Model Arena & Audits"):
            with gr.Column(elem_classes=["viz-card"]):
                with gr.Row(elem_classes=["card-header"]):
                    gr.HTML('<div class="card-title">Cross-Task Benchmark Arena (CV / OOF / Sealed Test)</div>', elem_classes=["card-title-wrap"])
                    arena_toggle = gr.Radio(
                        choices=[("Task 1: Medal Classifier", "task1"), ("Task 2: Sport Clustering", "task2"), ("Task 3: Delegation Reg.", "task3")],
                        value="task1", show_label=False, container=False, elem_classes=["card-toggle"], scale=0,
                    )
                arena_plot = gr.Plot(
                    value=plot_model_arena_comparison(baseline_json, metadata_json, clustering_json, delegation_json, "task1"),
                    show_label=False, container=False, elem_classes=["ml-plot-tall"],
                )

            with gr.Row(elem_classes=["ml-grid-6-6"]):
                with gr.Column(scale=6, elem_classes=["viz-card"]):
                    gr.HTML('<div class="card-title" style="margin-bottom:6px;">Global SHAP Feature Importance (Task 1 Champion)</div>')
                    gr.HTML(value=_render_shap_global_card_html())
                with gr.Column(scale=6, elem_classes=["viz-card"]):
                    gr.HTML('<div class="card-title" style="margin-bottom:6px;">Sealed Test Audit &amp; Conformal Coverage</div>')
                    tm = metadata_json.get("test_metrics_calibrated", {})
                    ga = metadata_json.get("group_stratified_audit", {})
                    cf = metadata_json.get("conformal", {})
                    gr.HTML(
                        f"""
                        <div class="stars-scroll">
                          <table class="results-table" style="table-layout:auto;">
                            <thead><tr><th>Governance Metric</th><th class="num">Value</th><th>Policy / Notes</th></tr></thead>
                            <tbody>
                              <tr><td>Sealed Test PR-AUC</td><td class="num"><b>{tm.get('pr_auc', 0):.4f}</b></td><td>Stepwise AP (base {tm.get('base_rate', 0):.3f})</td></tr>
                              <tr><td>Sealed Test ROC-AUC</td><td class="num">{tm.get('roc_auc', 0):.4f}</td><td>Ranking discrimination</td></tr>
                              <tr><td>Brier Score / ECE</td><td class="num">{tm.get('brier_score', 0):.4f} / {tm.get('ece', 0):.4f}</td><td>Calibration ({html.escape(str(metadata_json.get('calibration_method', 'none')))})</td></tr>
                              <tr><td>Lift @ Top 10%</td><td class="num">{tm.get('lift_at_10pct', 0):.2f}x</td><td>Precision {tm.get('precision_at_10pct', 0)*100:.1f}%</td></tr>
                              <tr><td>Unseen Cohort PR-AUC</td><td class="num">{ga.get('pr_auc_mean', 0):.4f}</td><td>StratifiedGroupKFold audit</td></tr>
                              <tr><td>Conformal Coverage (&alpha;=0.10)</td><td class="num"><b>Cal {cf.get('empirical_cal_coverage', 0)*100:.1f}% / Test {cf.get('empirical_test_coverage', 0)*100:.1f}%</b></td><td>Mondrian split conformal (&alpha;=0.10)</td></tr>
                              <tr><td>Task 2 Silhouette (k={clustering_json.get('k', 5)})</td><td class="num">{clustering_json.get('silhouette', 0):.4f}</td><td>45 sports &middot; 12 100%-cov cols</td></tr>
                              <tr><td>Task 3 OOF Spearman &rho; / RMSLE</td><td class="num">{delegation_json.get('metrics_oof', {}).get('spearman_rho', 0):.3f} / {delegation_json.get('metrics_oof', {}).get('rmsle', 0):.3f}</td><td>206 NOCs &middot; zero medal leakage</td></tr>
                            </tbody>
                          </table>
                        </div>
                        """
                    )

        # ==================== SUB-TAB 7C ====================
        with gr.Tab("Live Inference Feed & Feedback"):
            with gr.Column(elem_classes=["viz-card"]):
                with gr.Row(elem_classes=["card-header"]):
                    gr.HTML('<div class="card-title">Recent Live Predictions &amp; User Feedback Stream</div>', elem_classes=["card-title-wrap"])
                    feed_refresh_btn = gr.Button("Refresh Feed", size="sm", elem_classes=["ml-sec-btn"], scale=0)
                    csv_btn = gr.DownloadButton("Export Audit CSV", value=str(mon.export_audit_csv()), size="sm", elem_classes=["ml-sec-btn"], scale=0)
                feed_df = gr.Dataframe(
                    value=mon.get_recent_events_df(50),
                    interactive=False,
                    wrap=True,
                )

    # ---------- Callbacks for Page 7 ----------
    def _refresh_all(feat_name: str):
        k = mon.get_kpi_summary(predictor.train_feature_stats)
        evs = mon.get_events()
        csv_path = str(mon.export_audit_csv())
        return (
            _render_mlops_kpis_html(k, metadata_json, clustering_json, delegation_json),
            _render_lineage_ribbon_html(metadata_json, clustering_json, delegation_json, k),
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
        fn=lambda tv: plot_model_arena_comparison(baseline_json, metadata_json, clustering_json, delegation_json, tv),
        inputs=[arena_toggle], outputs=[arena_plot], show_progress="hidden",
    )

    return {"kpi_html": mlops_kpi_html}
