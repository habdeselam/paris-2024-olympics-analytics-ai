"""Page 6: Consumer-first 'Simple Predict' default + progressive 'Analyst Lab (Advanced)'."""

import html
import json
from typing import Any

import gradio as gr
import numpy as np
import pandas as pd

from src.config import ROOT_DIR
from src.ml.advancement import RoadToFinalPredictor
from src.ml.career_age import PeakAgeCareerForecaster
from src.ml.clustering import OlympicTwinMatcher
from src.ml.counterfactual import generate_counterfactuals
from src.ml.delegation import NOC_PRESETS, DelegationForecaster
from src.ml.features import OCCUPATION_CATEGORIES
from src.ml.investment import SportInvestmentAdvisor
from src.ml.matchup import MatchWinPredictor
from src.ml.predict import LEGEND_PRESETS, MedalPredictor
from src.ml.sport_nlp import BioSportClassifier
from src.mlops.monitoring import get_monitor
from src.ui.charts import format_human_sensitivity_chart, humanize_lever_label

MODELS_DIR = ROOT_DIR / "models"

COUNTRY_PRESET_LABELS: list[tuple[str, str]] = [
    ("ALG", "Algeria (ALG)"),
    ("FRA", "France (FRA)"),
    ("USA", "United States (USA)"),
    ("UZB", "Uzbekistan (UZB)"),
    ("KEN", "Kenya (KEN)"),
    ("LCA", "Saint Lucia (LCA)"),
    ("GEO", "Georgia (GEO)"),
]

SCENARIO_CHOICES: list[str] = [
    "Actual 2024 Baseline",
    "Send +20% Athletes",
    "Focus on Top Sports",
    "Boost Coaching & Support",
    "Host-Nation Effect",
]

PREDICTOR_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "country_medals": {
        "predicts": "Expected total Olympic medals, 80% uncertainty range, and projected world rank (out of 206 NOCs) for a delegation.",
        "based_on": "19 pre-Games delegation signals: squad size, sports & team entries, coaches, technical officials, gender mix, avg age, multi-event share, region, and host status.",
        "model_badge": "CatBoost + Random Forest",
        "model_detail": "60/40 log-space blend with conformal intervals (5×5 CV Spearman ρ = 0.823).",
    },
    "road_to_final": {
        "predicts": "Probability (%) that an athlete or team advances from a heat, pool, quarterfinal, or semifinal to the medal Final.",
        "based_on": "31 pre-round context signals across 10,433 entries: sport, current round, field size, draw/start position, format, age, events entered, coaching, and NOC depth.",
        "model_badge": "CatBoost + LightGBM",
        "model_detail": "60/40 Platt-calibrated blend (event-grouped CV; test ROC-AUC = 0.820).",
    },
    "match_winner": {
        "predicts": "Symmetric head-to-head win probability for Side A vs. Side B (A% + B% = 100%) across 21 direct-bout Olympic sports.",
        "based_on": "23 anti-symmetric A − B feature gaps across 2,935 bouts: sport, match round, gender, country sport strength, delegation scale, squad age, events, and coaching.",
        "model_badge": "CatBoost + Random Forest",
        "model_detail": "60/40 mirror-augmented blend with temperature calibration (test ROC-AUC = 0.701).",
    },
    "bio_sport": {
        "predicts": "Top-5 best-matching Olympic disciplines out of all 45 Paris 2024 sports for a biography and athlete profile.",
        "based_on": "Free-text hobbies, background & inspiration combined with age, height, gender, region, languages, and team preference (11,113 athletes).",
        "model_badge": "TF-IDF + Calibrated LinearSVC",
        "model_detail": "Multiclass text + profile classifier (test Top-1 = 70.8%, Top-5 = 92.6%).",
    },
    "sport_investment": {
        "predicts": "Ranked sports where adding athletes, coaches, or teams produces the highest lift in a nation's chance of winning ≥1 medal.",
        "based_on": "Pre-Games country × sport roster size, coaches, teams, specialization, sport competitiveness, and delegation capacity (2,056 entries; generalized to unseen NOCs).",
        "model_badge": "CatBoost + LightGBM",
        "model_detail": "60/40 Platt-calibrated blend (country-grouped CV; test ROC-AUC = 0.900).",
    },
    "peak_age_career": {
        "predicts": "Each sport's medallist prime age window (25th–75th pct) and an athlete's 8-year medal trajectory across Paris 2024, LA 2028, and Brisbane 2032.",
        "based_on": "Sport discipline, current age, gender, country depth, events entered, team format, and coaching (2,054 medallists + 11,113 athletes).",
        "model_badge": "Quantile LightGBM + CatBoost",
        "model_detail": "P25/P50/P75 peak-age regressors (MAE = 3.17 yrs) + calibrated age-curve classifier (test ROC-AUC = 0.863).",
    },
    "podium_scout": {
        "predicts": "Individual athlete probability of winning ≥1 medal, conformal certainty tier, exact local SHAP drivers, and actionable counterfactual levers.",
        "based_on": "48 strictly pre-Games features across 11,113 Olympians: demographics, event/team load, podium exposure, coaching origin, bio richness, and NOC/sport context.",
        "model_badge": "CatBoost + LightGBM + XGBoost",
        "model_detail": "90/5/5 isotonic-calibrated ensemble + split-conformal bands & exact TreeSHAP (test ROC-AUC = 0.923, PR-AUC = 0.803).",
    },
    "head_to_head_duel": {
        "predicts": "Side-by-side individual medal probabilities for Athlete A vs. Athlete B plus the exact feature-level edge gap (ΔSHAP = A − B).",
        "based_on": "Both athletes' aligned 48 pre-Games profile, event exposure, coaching, and national sport-depth signals compared directly.",
        "model_badge": "CatBoost + LightGBM + XGBoost",
        "model_detail": "Same 90/5/5 isotonic-calibrated athlete ensemble paired with Differential TreeSHAP.",
    },
    "olympic_twin": {
        "predicts": "Sport archetype cluster membership (4 Olympic clusters), Top-5 closest Paris 2024 athlete twins, and Top-3 matching sports.",
        "based_on": "12 full-coverage sport structure metrics (age, parity, team share, event load, global reach, schedule span, judged format) + your profile inputs.",
        "model_badge": "K-Means (k=4) + PCA/MDS + k-NN",
        "model_detail": "Unsupervised 45-sport clustering with standardized nearest-neighbor matching across 11,113 indexed Olympians.",
    },
    "overperformance_diag": {
        "predicts": "Which of 206 delegations over- or under-performed expectations (Actual vs. Out-of-Fold Expected medals & Z-score) plus cross-task model health.",
        "based_on": "19 pre-Games delegation capacity features evaluated out-of-fold across all 206 NOCs, alongside sealed-test metrics for Tasks 1–8.",
        "model_badge": "CatBoost + Random Forest (OOF)",
        "model_detail": "60/40 log-space delegation ensemble (Spearman ρ = 0.823, conformal q80 = 0.6062) + W&B Model Registry audit.",
    },
}


def render_predictor_about_html(key: str) -> str:
    """Render compact Predicting / Based on / Model description strip for a predictor."""
    info = PREDICTOR_DESCRIPTIONS[key]
    return (
        '<div class="pred-about-bar">'
        '<div class="pred-about-item">'
        '<div class="pred-about-kicker">Predicting</div>'
        f'<div class="pred-about-text">{html.escape(info["predicts"])}</div>'
        "</div>"
        '<div class="pred-about-item pred-about-item--muted">'
        '<div class="pred-about-kicker">Based on</div>'
        f'<div class="pred-about-text">{html.escape(info["based_on"])}</div>'
        "</div>"
        '<div class="pred-about-item pred-about-item--muted">'
        '<div class="pred-about-kicker">Model</div>'
        f'<div class="pred-about-text"><span class="pred-model-badge">{html.escape(info["model_badge"])}</span>'
        f'{html.escape(info["model_detail"])}</div>'
        "</div>"
        "</div>"
    )


def _load_json(name: str) -> dict[str, Any]:
    path = MODELS_DIR / name
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


class _MLServices:
    def __init__(self) -> None:
        self.predictor: MedalPredictor | None = None
        self.matcher: OlympicTwinMatcher | None = None
        self.forecaster: DelegationForecaster | None = None
        self.advancement: RoadToFinalPredictor | None = None
        self.matchup: MatchWinPredictor | None = None
        self.sport_nlp: BioSportClassifier | None = None
        self.investment: SportInvestmentAdvisor | None = None
        self.career_age: PeakAgeCareerForecaster | None = None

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

    def get_advancement(self) -> RoadToFinalPredictor:
        if self.advancement is None:
            self.advancement = RoadToFinalPredictor.from_local()
        return self.advancement

    def get_matchup(self) -> MatchWinPredictor:
        if self.matchup is None:
            self.matchup = MatchWinPredictor.from_local()
        return self.matchup

    def get_sport_nlp(self) -> BioSportClassifier:
        if self.sport_nlp is None:
            self.sport_nlp = BioSportClassifier.from_local()
        return self.sport_nlp

    def get_investment(self) -> SportInvestmentAdvisor:
        if self.investment is None:
            self.investment = SportInvestmentAdvisor.from_local()
        return self.investment

    def get_career_age(self) -> PeakAgeCareerForecaster:
        if self.career_age is None:
            self.career_age = PeakAgeCareerForecaster.from_local()
        return self.career_age


_SVC = _MLServices()


# ---------- Consumer-First "Simple Predict" Pure Helpers ----------

def apply_scenario_to_profile(base_prof: dict[str, Any], scenario: str) -> dict[str, Any]:
    """Return a modified delegation profile for the chosen plain-English Quick Scenario."""
    p = dict(base_prof)
    ath = float(p.get("total_athletes", 46))
    sp = float(p.get("num_sports", 15))
    co = float(p.get("total_coaches", 3))
    off = float(p.get("noc_tech_officials_count", 2))
    multi = float(p.get("multi_event_pct", 15.0))

    if scenario == "Send +20% Athletes":
        p["total_athletes"] = min(650.0, max(ath + 1.0, round(ath * 1.20)))
    elif scenario == "Focus on Top Sports":
        p["num_sports"] = max(1.0, round(sp * 0.70))
        p["multi_event_pct"] = min(100.0, multi + 10.0)
    elif scenario == "Boost Coaching & Support":
        p["total_coaches"] = min(90.0, max(co + 5.0, round(co * 1.50)))
        p["noc_tech_officials_count"] = min(80.0, off + 2.0)
    elif scenario == "Host-Nation Effect":
        p["is_host_country"] = 1.0
    return p


def compute_simple_confidence(lo: float, hi: float, exp_m: float) -> tuple[str, str, str]:
    """Translate forecast uncertainty band into plain English (ZERO statistical jargon!)."""
    width = max(0.0, float(hi) - float(lo))
    if exp_m >= 25.0:
        if width / max(exp_m, 1.0) <= 0.35:
            return (
                "High confidence",
                "",
                "Narrow expected range based on similar Olympic teams",
            )
        return (
            "Medium confidence",
            "gold",
            "Top contenders vary with gold-medal surges and finals momentum",
        )
    if width <= 3.0:
        return (
            "High confidence",
            "",
            "Narrow expected range based on similar Olympic teams",
        )
    if width <= 8.0 or (exp_m >= 8.0 and width / max(exp_m, 1.0) <= 0.55):
        return (
            "Medium confidence",
            "gold",
            "Typical range for a squad of this size and sports mix",
        )
    return (
        "Wider range",
        "warn",
        "Mid-sized or specialized squads can swing sharply with breakthrough events",
    )


def _format_medal_range(lo: float, hi: float) -> str:
    lo_i = max(0, int(round(lo)))
    hi_i = max(lo_i, int(round(hi)))
    if lo_i == hi_i:
        return f"{lo_i} medal{'s' if lo_i != 1 else ''}"
    return f"{lo_i}–{hi_i} medals"


def render_simple_result_cards_html(
    country_label: str,
    sim: dict[str, Any],
    actual_medals: int | None = None,
    scenario_name: str = "Actual 2024 Baseline",
) -> str:
    """Render the 3 big, plain-English result cards (ZERO ML jargon!)."""
    exp_m = float(sim["expected_medals"])
    lo = float(sim["conformal_low"])
    hi = float(sim["conformal_high"])
    rank = int(sim["projected_rank"])
    top_pct = max(1, min(100, int(round((rank / 206.0) * 100))))
    conf_label, conf_tone, conf_desc = compute_simple_confidence(lo, hi, exp_m)
    range_str = _format_medal_range(lo, hi)

    actual_badge = ""
    if actual_medals is not None and scenario_name == "Actual 2024 Baseline":
        actual_badge = f'<span class="sp-baseline-tag">Actual Paris 2024: {actual_medals} medal{"s" if actual_medals != 1 else ""}</span>'

    peer_name = str(sim.get("closest_peer_country", ""))
    if peer_name.upper() == "EOR":
        peer_name = "Refugee Olympic Team"
    elif peer_name == "UA Emirates":
        peer_name = "United Arab Emirates"

    return f"""
    <div class="sp-result-grid">
      <div class="sp-result-card">
        <div class="sp-card-kicker">Expected Medals</div>
        <div class="sp-card-val">{html.escape(range_str)}</div>
        <div class="sp-card-sub">Best estimate: <strong>{exp_m:.1f} medals</strong> for {html.escape(country_label)}</div>
        {actual_badge}
      </div>
      <div class="sp-result-card slate">
        <div class="sp-card-kicker">Projected World Rank</div>
        <div class="sp-card-val">#{rank} <span style="font-size:17px;font-weight:500;color:#64748B;">of 206</span></div>
        <div class="sp-card-sub">Top {top_pct}% of nations &middot; closest size to {html.escape(peer_name)} ({int(sim['closest_peer_actual'])} medals)</div>
      </div>
      <div class="sp-result-card {conf_tone}">
        <div class="sp-card-kicker">Confidence Level</div>
        <div class="sp-card-val md">{html.escape(conf_label)}</div>
        <div class="sp-card-sub">{html.escape(conf_desc)}</div>
      </div>
    </div>
    """


def render_simple_takeaway_html(
    country_label: str,
    profile: dict[str, Any],
    sim: dict[str, Any],
    scenario_name: str,
    baseline_exp: float | None = None,
) -> str:
    """Plain-English 1-sentence explanation of *why* the forecast landed there."""
    n_ath = int(round(float(profile.get("total_athletes", 46))))
    n_sp = int(round(float(profile.get("num_sports", 15))))
    exp_m = float(sim["expected_medals"])
    sens = sim.get("sensitivities", [])
    best_lever = max(sens, key=lambda d: float(d["delta_medals"])) if sens else None

    if scenario_name != "Actual 2024 Baseline" and scenario_name != "Custom" and baseline_exp is not None:
        diff = exp_m - baseline_exp
        dir_txt = f"+{diff:.1f}" if diff >= 0 else f"{diff:.1f}"
        verb = "raises" if diff >= 0 else "lowers"
        return (
            f'<div class="sp-takeaway-banner">'
            f'<strong>Takeaway:</strong> With the <em>{html.escape(scenario_name)}</em> scenario '
            f"({n_ath:,} athletes across {n_sp} sport{'s' if n_sp != 1 else ''}), the forecast "
            f"{verb} {html.escape(country_label)} to <strong>{exp_m:.1f} medals</strong> "
            f"({dir_txt} vs. the 2024 baseline of {baseline_exp:.1f})."
            f"</div>"
        )

    lever_tail = ""
    if best_lever and float(best_lever["delta_medals"]) > 0.01:
        nice = humanize_lever_label(best_lever["lever"]).lower()
        lever_tail = f" The biggest realistic boost comes from <strong>{html.escape(nice)}</strong> (+{float(best_lever['delta_medals']):.2f} medals)."

    return (
        f'<div class="sp-takeaway-banner">'
        f"<strong>Takeaway:</strong> Based on sending <strong>{n_ath:,} athletes</strong> across "
        f"<strong>{n_sp} sport{'s' if n_sp != 1 else ''}</strong>, teams with a similar profile "
        f"typically finish around <strong>{exp_m:.1f} medals</strong>."
        f"{lever_tail}"
        f"</div>"
    )


def render_adv_result_cards_html(
    subject_label: str,
    sport: str,
    stage_bucket: str,
    res: dict[str, Any],
    actual_reached_final: int | None = None,
) -> str:
    """Render 3 plain-English Road-to-Final result cards (ZERO ML jargon!)."""
    pct = float(res["pct"])
    base_pct = float(res["base_rate_pct"])
    diff = pct - base_pct
    diff_str = f"+{diff:.0f} pts vs. average" if diff >= 0 else f"{diff:.0f} pts vs. average"
    actual_tag = ""
    if actual_reached_final is not None:
        txt = "Actual Paris 2024: Reached Final" if actual_reached_final == 1 else "Actual Paris 2024: Eliminated before Final"
        actual_tag = f'<span class="sp-baseline-tag">{html.escape(txt)}</span>'

    return f"""
    <div class="sp-result-grid">
      <div class="sp-result-card">
        <div class="sp-card-kicker">Chance to Reach Final</div>
        <div class="sp-card-val">{pct:.0f}%</div>
        <div class="sp-card-sub">{html.escape(subject_label)} &middot; {html.escape(sport)} ({html.escape(stage_bucket)})</div>
        {actual_tag}
      </div>
      <div class="sp-result-card slate">
        <div class="sp-card-kicker">Qualification Outlook</div>
        <div class="sp-card-val md">{html.escape(str(res['verdict_tier']))}</div>
        <div class="sp-card-sub">Typical round pass rate: <strong>{base_pct:.0f}%</strong> ({html.escape(diff_str)})</div>
      </div>
      <div class="sp-result-card {html.escape(str(res['confidence_tone']))}">
        <div class="sp-card-kicker">Confidence Level</div>
        <div class="sp-card-val md">{html.escape(str(res['confidence_label']))}</div>
        <div class="sp-card-sub">{html.escape(str(res['confidence_desc']))}</div>
      </div>
    </div>
    """


def render_adv_takeaway_html(
    subject_label: str,
    sport: str,
    stage_bucket: str,
    field_size: int,
    res: dict[str, Any],
) -> str:
    """Plain-English 1-sentence Road-to-Final takeaway."""
    pct = float(res["pct"])
    base_pct = float(res["base_rate_pct"])
    rel = "above" if pct >= base_pct else "below"
    factors = res.get("factors", [])
    best = max(factors, key=lambda d: float(d["delta_pp"])) if factors else None
    tail = ""
    if best and float(best["delta_pp"]) > 0.5:
        tail = f" Biggest boost: <strong>{html.escape(best['factor'])}</strong> (+{float(best['delta_pp']):.1f} pts)."
    return (
        f'<div class="sp-takeaway-banner">'
        f"<strong>Takeaway:</strong> From the <em>{html.escape(stage_bucket)}</em> in "
        f"<strong>{html.escape(sport)}</strong> ({int(field_size)} competitors), "
        f"{html.escape(subject_label)} has a <strong>{pct:.0f}% chance</strong> to reach the Final "
        f"&mdash; {abs(pct - base_pct):.0f} points {rel} the typical {base_pct:.0f}% rate for this round."
        f"{tail}</div>"
    )


def render_match_hero_html(res: dict[str, Any]) -> str:
    """Render clean split Win-Probability Tug-of-War banner summing to 100%."""
    pa = float(res["pct_a"])
    pb = round(100.0 - pa, 1)
    fav_badge = (
        "Even Matchup"
        if res["favorite_side"] == "Even"
        else f"{res['noc_a'] if res['favorite_side'] == 'A' else res['noc_b']} +{float(res['edge_pp']):.1f} pts"
    )
    return f"""
    <div class="sp-match-hero">
      <div class="sp-match-side side-a">
        <div class="sp-match-tag">Side A &middot; {html.escape(str(res['sport']))}</div>
        <div class="sp-match-name">{html.escape(str(res['label_a']))}</div>
        <div class="sp-match-pct" style="color:#0F766E;">{pa:.1f}%</div>
      </div>
      <div class="sp-match-center">
        <div>VS</div>
        <div style="margin-top:4px;font-size:12px;color:#0F172A;">{html.escape(fav_badge)}</div>
        <div style="margin-top:2px;font-size:10px;color:#64748B;">{html.escape(str(res['stage_tier']))}</div>
      </div>
      <div class="sp-match-side side-b">
        <div class="sp-match-tag">Side B &middot; {html.escape(str(res['gender_label']))}</div>
        <div class="sp-match-name">{html.escape(str(res['label_b']))}</div>
        <div class="sp-match-pct" style="color:#B45309;">{pb:.1f}%</div>
      </div>
      <div class="sp-match-track" aria-label="Win probability split">
        <div class="sp-match-fill-a" style="width:{pa:.1f}%;"></div>
      </div>
    </div>
    """


def render_match_result_cards_html(res: dict[str, Any]) -> str:
    """Render 3 plain-English Match Winner result cards (ZERO ML jargon!)."""
    fav_pct = max(float(res["pct_a"]), float(res["pct_b"]))
    return f"""
    <div class="sp-result-grid">
      <div class="sp-result-card">
        <div class="sp-card-kicker">Projected Winner</div>
        <div class="sp-card-val md">{html.escape(str(res['favorite_name']))}</div>
        <div class="sp-card-sub">Estimated win chance: <strong>{fav_pct:.1f}%</strong></div>
      </div>
      <div class="sp-result-card slate">
        <div class="sp-card-kicker">Matchup Tightness</div>
        <div class="sp-card-val md">{html.escape(str(res['tightness_label']))}</div>
        <div class="sp-card-sub">Gap of <strong>{float(res['edge_pp']):.1f} percentage points</strong> between sides</div>
      </div>
      <div class="sp-result-card {html.escape(str(res['confidence_tone']))}">
        <div class="sp-card-kicker">Confidence Level</div>
        <div class="sp-card-val md">{html.escape(str(res['confidence_label']))}</div>
        <div class="sp-card-sub">{html.escape(str(res['confidence_desc']))}</div>
      </div>
    </div>
    """


def render_match_takeaway_html(res: dict[str, Any]) -> str:
    """Plain-English 1-sentence Match Winner takeaway."""
    factors = res.get("edge_factors", [])
    top_f = max(factors, key=lambda d: abs(float(d["delta_pp"]))) if factors else None
    if res["favorite_side"] == "Even":
        lead = f"<strong>{html.escape(str(res['label_a']))}</strong> and <strong>{html.escape(str(res['label_b']))}</strong> project as an even coin flip in {html.escape(str(res['sport']))}."
    else:
        fav = res["label_a"] if res["favorite_side"] == "A" else res["label_b"]
        fav_p = max(float(res["pct_a"]), float(res["pct_b"]))
        lead = f"<strong>{html.escape(str(fav))}</strong> projects ahead at <strong>{fav_p:.1f}%</strong> in a {html.escape(str(res['sport']))} {html.escape(str(res['stage_tier']).lower())}."
    tail = ""
    if top_f and abs(float(top_f["delta_pp"])) >= 0.5:
        helper = res["noc_a"] if float(top_f["delta_pp"]) > 0 else res["noc_b"]
        tail = f" Biggest driver: <strong>{html.escape(str(top_f['factor']))}</strong> (+{abs(float(top_f['delta_pp'])):.1f} pts for {html.escape(helper)})."
    return f'<div class="sp-takeaway-banner"><strong>Takeaway:</strong> {lead}{tail}</div>'


def render_nlp_result_cards_html(res: dict[str, Any]) -> str:
    """Render 3 plain-English Bio -> Sport cards (ZERO ML jargon!)."""
    clues = res.get("matched_clues", [])
    clue_html = (
        '<div class="sp-clue-chips">' + "".join(f'<span class="sp-clue-pill">{html.escape(c)}</span>' for c in clues) + "</div>"
        if clues
        else '<div class="sp-card-sub">Driven mostly by age, height &amp; team preference</div>'
    )
    return f"""
    <div class="sp-result-grid">
      <div class="sp-result-card">
        <div class="sp-card-kicker">Best Sport Match</div>
        <div class="sp-card-val md">{html.escape(str(res['top_sport']))}</div>
        <div class="sp-card-sub">Estimated fit score: <strong>{float(res['top_pct']):.1f}%</strong> among 45 sports</div>
      </div>
      <div class="sp-result-card slate">
        <div class="sp-card-kicker">Top-5 Confidence</div>
        <div class="sp-card-val">{float(res['top5_cumulative_pct']):.0f}%</div>
        <div class="sp-card-sub">Combined score across your Top 5 sports &middot; {html.escape(str(res['confidence_label']))}</div>
      </div>
      <div class="sp-result-card {html.escape(str(res['confidence_tone']))}">
        <div class="sp-card-kicker">Key Bio Clues</div>
        {clue_html}
      </div>
    </div>
    """


def render_nlp_takeaway_html(res: dict[str, Any]) -> str:
    top2 = res.get("top_sports", [])[:2]
    runner = f" (followed by <strong>{html.escape(top2[1]['sport'])}</strong> at {float(top2[1]['pct']):.1f}%)" if len(top2) > 1 else ""
    return (
        f'<div class="sp-takeaway-banner">'
        f"<strong>Takeaway:</strong> Based on your story and profile, <strong>{html.escape(str(res['top_sport']))}</strong> "
        f"stands out as the closest Olympic match at <strong>{float(res['top_pct']):.1f}%</strong>{runner}."
        f"</div>"
    )


def render_inv_result_cards_html(rec: dict[str, Any]) -> str:
    """Render 3 plain-English Country Sport Investment ROI cards."""
    if not rec.get("recommendations"):
        return '<div class="sp-takeaway-banner">No sports match the selected scope.</div>'
    top = rec["recommendations"][0]
    return f"""
    <div class="sp-result-grid">
      <div class="sp-result-card">
        <div class="sp-card-kicker">#1 Sport to Fund</div>
        <div class="sp-card-val md">{html.escape(str(top['sport']))}</div>
        <div class="sp-card-sub">{html.escape(str(rec['country_label']))} &middot; {html.escape(str(top['status']))} ({int(top['current_athletes'])} athletes now)</div>
      </div>
      <div class="sp-result-card slate">
        <div class="sp-card-kicker">Estimated Medal Boost</div>
        <div class="sp-card-val">{float(top['uplift_pp']):+.1f} pts</div>
        <div class="sp-card-sub">From adding +{int(rec['add_athletes'])} athletes &amp; +{int(rec['add_coaches'])} coach(es)</div>
      </div>
      <div class="sp-result-card gold">
        <div class="sp-card-kicker">Projected New Chance</div>
        <div class="sp-card-val">{float(top['funded_pct']):.0f}%</div>
        <div class="sp-card-sub">Up from {float(top['baseline_pct']):.0f}% baseline ({int(top['actual_medals_2024'])} medal(s) in 2024)</div>
      </div>
    </div>
    """


def render_inv_takeaway_html(rec: dict[str, Any]) -> str:
    if not rec.get("recommendations"):
        return ""
    top = rec["recommendations"][0]
    return (
        f'<div class="sp-takeaway-banner">'
        f"<strong>Takeaway:</strong> For <strong>{html.escape(str(rec['country_label']))}</strong>, investing "
        f"+{int(rec['add_athletes'])} athletes and +{int(rec['add_coaches'])} coach(es) in "
        f"<strong>{html.escape(str(top['sport']))}</strong> yields the strongest estimated lift "
        f"(<strong>{float(top['uplift_pp']):+.1f} pts</strong> to {float(top['funded_pct']):.0f}% medal odds)."
        f"</div>"
    )


def render_inv_table_html(rec: dict[str, Any]) -> str:
    recs = rec.get("recommendations", [])
    if not recs:
        return '<div class="table-empty">No sports found for this filter.</div>'
    rows = "".join(
        f"<tr><td class='num cell-muted'>{i}</td>"
        f"<td class='col-pin cell-strong'>{html.escape(str(r['sport']))}</td>"
        f"<td class='badge-col'><span class='r-pill {'r-w' if r['status']=='Active' else 'r-q'}'>{html.escape(str(r['status']))}</span></td>"
        f"<td class='num'>{int(r['current_athletes'])}</td>"
        f"<td class='num'>{float(r['baseline_pct']):.1f}%</td>"
        f"<td class='num'><strong>{float(r['funded_pct']):.1f}%</strong></td>"
        f"<td class='num' style='color:#0F766E;font-weight:700;'>{float(r['uplift_pp']):+.1f} pts</td>"
        f"<td class='num'>{int(r['actual_medals_2024'])}</td></tr>"
        for i, r in enumerate(recs, start=1)
    )
    return (
        '<div class="exec-table-scroll" style="max-height:460px;">'
        '<table class="exec-table"><thead><tr>'
        '<th class="num">#</th><th class="col-pin">Sport</th><th class="badge-col">Status</th>'
        '<th class="num">2024 Squad</th><th class="num">Baseline</th><th class="num">Funded</th>'
        '<th class="num">Boost</th><th class="num">2024 Medals</th>'
        f'</tr></thead><tbody>{rows}</tbody></table></div>'
    )


def render_career_result_cards_html(name_label: str, res: dict[str, Any]) -> str:
    """Render 3 plain-English Peak Age & Career Window cards."""
    return f"""
    <div class="sp-result-grid">
      <div class="sp-result-card">
        <div class="sp-card-kicker">Sport Prime Window</div>
        <div class="sp-card-val">{float(res['prime_low']):.0f}&ndash;{float(res['prime_high']):.0f} yrs</div>
        <div class="sp-card-sub">Typical peak: <strong>{float(res['prime_peak']):.1f} yrs</strong> in {html.escape(str(res['sport']))}</div>
      </div>
      <div class="sp-result-card {html.escape(str(res['phase_tone']))}">
        <div class="sp-card-kicker">Current Career Phase</div>
        <div class="sp-card-val md">{html.escape(str(res['career_phase']))}</div>
        <div class="sp-card-sub">{html.escape(str(res['phase_desc']))}</div>
      </div>
      <div class="sp-result-card slate">
        <div class="sp-card-kicker">Best Olympic Games</div>
        <div class="sp-card-val md">{html.escape(str(res['best_games']))}</div>
        <div class="sp-card-sub">2024: <strong>{float(res['prob_now']):.1f}%</strong> &middot; 2028: <strong>{float(res['prob_2028']):.1f}%</strong> &middot; 2032: <strong>{float(res['prob_2032']):.1f}%</strong></div>
      </div>
    </div>
    """


def render_career_takeaway_html(name_label: str, res: dict[str, Any]) -> str:
    return (
        f'<div class="sp-takeaway-banner">'
        f"<strong>Takeaway:</strong> At <strong>{float(res['current_age']):.1f} yrs</strong> in "
        f"<strong>{html.escape(str(res['sport']))}</strong>, {html.escape(name_label)} is rated "
        f"<em>{html.escape(str(res['career_phase']))}</em> with peak window "
        f"<strong>{float(res['prime_low']):.0f}&ndash;{float(res['prime_high']):.0f} yrs</strong> "
        f"and strongest projected Games at <strong>{html.escape(str(res['best_games']))}</strong>."
        f"</div>"
    )


# ---------- Analyst Lab HTML Helpers ----------

def _render_gauge_svg(prob: float, threshold: float, band: list[float]) -> str:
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
    color = "#D97706" if p >= 0.55 else ("#0F766E" if p >= thr else "#64748B")
    return f"""
    <svg viewBox="0 0 190 108" width="190" height="108" role="img" aria-label="Medal probability gauge {p*100:.1f} percent">
      <path d="{_arc(0.0, 1.0)}" fill="none" stroke="#E2E8F0" stroke-width="14" stroke-linecap="round"/>
      <path d="{_arc(lo, hi)}" fill="none" stroke="rgba(15,118,110,0.22)" stroke-width="14" stroke-linecap="butt"/>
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
    tier_cls = "status-pill-gold" if conf["tier"] == "medallist" else ("status-pill-ok" if conf["tier"] == "non_medallist" else "status-pill-warn")
    member_pills = "".join(
        f'<span class="member-pill">{html.escape(k.upper())} {float(v)*100:.1f}%</span>'
        for k, v in pred.get("member_probabilities", {}).items()
    )
    actual_html = ""
    if reveal_actual and actual_meta:
        m_cls = "status-pill-gold" if actual_meta["actual_is_medallist"] else "status-pill-warn"
        actual_html = f'<span class="{m_cls}">Actual Paris 2024: {html.escape(actual_meta["medal_summary"])}</span>'
    elif actual_meta:
        actual_html = '<span class="member-pill">Actual hidden</span>'

    verdict_txt = "Predicted Medallist" if pred["predicted_medallist"] else "Below Podium Threshold"
    cal_method = html.escape(str(pred.get("calibration_method", "none")).strip())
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
        <div class="verdict-pills"><span style="font-size:10.5px;font-weight:600;color:#64748B;">Members:</span>{member_pills}</div>
        <div class="verdict-sub" style="font-size:11px;">
          Decision cut-off marker = <strong>{thr*100:.0f}%</strong> (F1-optimal on calibration split). Calibration: <code>{cal_method}</code>.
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
            f'<div class="cf-card">'
            f'<div class="cf-cat">Lever {i} &middot; {html.escape(lv["category"])}</div>'
            f'<div class="cf-title">{html.escape(lv["title"])}</div>'
            f'<div class="cf-delta{neg_cls}">{sign}{lv["delta_pp"]:.2f} pp &rarr; {lv["new_probability"]*100:.1f}%</div>'
            f'<div class="cf-detail">{html.escape(lv["detail"])}</div>'
            f"</div>"
        )
    return f'<div class="cf-grid">{"".join(cards)}</div>'


def _render_duel_banner_html(duel: dict[str, Any]) -> str:
    pa = round(float(duel["pred_a"]["calibrated_probability"]) * 100.0, 1)
    pb = round(float(duel["pred_b"]["calibrated_probability"]) * 100.0, 1)
    edge = round(pa - pb, 1)
    share_a = (pa / max(pa + pb, 1e-3)) * 100.0
    winner = duel["name_a"].split("(")[0].strip() if edge >= 0 else duel["name_b"].split("(")[0].strip()
    edge_lbl = f"{winner} +{abs(edge):.1f} pp"
    return f"""
    <div class="duel-banner">
      <div class="duel-side side-a">
        <div style="font-size:11px;font-weight:700;color:#0F766E;">ATHLETE A</div>
        <div style="font-size:15px;font-weight:700;color:#0F172A;">{html.escape(duel['name_a'])}</div>
        <div class="duel-prob">{pa:.1f}%</div>
        <div style="font-size:11px;color:#64748B;">{html.escape(duel['pred_a']['conformal']['label'])}</div>
      </div>
      <div class="duel-vs">VS<br><span style="color:#0F172A;">{html.escape(edge_lbl)}</span></div>
      <div class="duel-side side-b">
        <div style="font-size:11px;font-weight:700;color:#92400E;">ATHLETE B</div>
        <div style="font-size:15px;font-weight:700;color:#0F172A;">{html.escape(duel['name_b'])}</div>
        <div class="duel-prob">{pb:.1f}%</div>
        <div style="font-size:11px;color:#64748B;">{html.escape(duel['pred_b']['conformal']['label'])}</div>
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
        f"<tr><td class='cell-muted'>{html.escape(str(lbl))}</td>"
        f"<td class='num' style='color:#0F766E;font-weight:600;'>{html.escape(str(va))}</td>"
        f"<td class='num' style='color:#92400E;font-weight:600;'>{html.escape(str(vb))}</td></tr>"
        for lbl, va, vb in metrics
    )
    ha = duel["name_a"].split("(")[0].strip()
    hb = duel["name_b"].split("(")[0].strip()
    return (
        '<div class="exec-table-scroll" style="max-height:360px;">'
        '<table class="exec-table">'
        f'<thead><tr><th class="col-pin">Pre-Games Signal</th><th class="num">{html.escape(ha)}</th><th class="num">{html.escape(hb)}</th></tr></thead>'
        f"<tbody>{rows_html}</tbody></table></div>"
    )


def _render_twins_html(match: dict[str, Any]) -> str:
    twins = match["top_twins"]
    rec_pills = "".join(
        f'<span class="member-pill" style="border-color:{r["color"]}66;color:#0F172A;">{html.escape(r["sport"])} ({r["affinity"]:.0f}%)</span>'
        for r in match["recommended_sports"]
    )
    items = []
    any_has_height = any(bool(t["height_cm"]) for t in twins)
    for i, t in enumerate(twins, start=1):
        cls = "twin-row top" if i == 1 else "twin-row"
        h_txt = f"{t['height_cm']:.0f} cm" if t["height_cm"] else "Height not reported"
        med_badge = f" · <span class='r-pill r-g'>{html.escape(t['medals_str'])}</span>" if t["is_medallist"] else ""
        items.append(
            f'<div class="{cls}"><div class="twin-rank">#{i}</div>'
            f'<div class="twin-info"><div class="twin-name">{html.escape(t["name"])} ({html.escape(t["country_code"])})</div>'
            f'<div class="twin-meta">{html.escape(t["primary_discipline"])} &middot; {t["age"]:.1f} yrs &middot; {h_txt} &middot; {html.escape(t["archetype"])}{med_badge}</div></div>'
            f'<div class="twin-sim">{t["similarity_pct"]:.1f}%</div></div>'
        )
    if match.get("height_used") and any_has_height:
        h_note = "Height-matched where reported"
    elif match.get("height_used") and not any_has_height:
        h_note = "Height not recorded for matched athletes — ranked on age, events & format"
    else:
        h_note = "Height skipped — ranked on age, events & format"
    return (
        f'<div style="margin-bottom:8px;">'
        f'<div style="font-size:10.5px;font-weight:700;color:#64748B;text-transform:uppercase;margin-bottom:5px;">Top-3 Recommended Sports ({h_note})</div>'
        f'<div style="display:flex;flex-wrap:wrap;gap:6px;">{rec_pills}</div></div>'
        f'<div class="twin-list">{"".join(items)}</div>'
    )


def _render_twin_bio_html(match: dict[str, Any]) -> str:
    t = match["top_twins"][0]
    snippet = t["bio_snippet"].strip() or "No optional bio snippet recorded for this Olympian."
    return (
        f'<div class="ath-bio" style="margin-top:8px;">'
        f'<span class="ath-bio-lbl">#1 Olympic Twin &mdash; {html.escape(t["name"])} ({html.escape(t["country"])}):</span> '
        f'{html.escape(t["primary_discipline"])} &middot; {html.escape(t["archetype"])} &middot; {t["num_events"]} event(s) &middot; {html.escape(t["medals_str"])}.'
        f'<br><span style="color:#475569;">&ldquo;{html.escape(snippet)}&rdquo;</span></div>'
    )


def _render_overperf_table_html(df: pd.DataFrame) -> str:
    rows = []
    for i, r in enumerate(df.itertuples(index=False), start=1):
        z = float(r.overperformance_z)
        pill_cls = "r-g" if z >= 0.8 else ("r-irm" if z <= -0.8 else "r-w")
        rows.append(
            f"<tr>"
            f"<td class='num cell-muted'>{i}</td>"
            f"<td class='col-pin cell-strong'>{html.escape(str(r.country))} <span class='cell-noc'>{html.escape(str(r.country_code))}</span></td>"
            f"<td class='num'>{int(r.total_athletes)}</td>"
            f"<td class='num'><strong>{int(r.actual_medals)}</strong></td>"
            f"<td class='num'>{float(r.expected_medals_oof):.1f}</td>"
            f"<td class='num'>{float(r.overperformance_delta):+.1f}</td>"
            f"<td class='badge-col'><span class='r-pill {pill_cls}'>{z:+.2f}&sigma;</span></td>"
            f"</tr>"
        )
    return (
        '<div class="exec-table-scroll" style="max-height:360px;">'
        '<table class="exec-table">'
        '<thead><tr><th class="num">#</th><th class="col-pin">Country (NOC)</th><th class="num">Athletes</th>'
        '<th class="num">Actual</th><th class="num">Expected</th><th class="num">Delta</th><th class="badge-col">Z-Score</th></tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def _render_tech_diagnostics_html(
    fc: DelegationForecaster,
    adv_meta: dict[str, Any] | None = None,
    mat_meta: dict[str, Any] | None = None,
    nlp_meta: dict[str, Any] | None = None,
    inv_meta: dict[str, Any] | None = None,
    car_meta: dict[str, Any] | None = None,
) -> str:
    meta = fc.metadata
    m_oof = meta.get("metrics_oof", {})
    am, atm = adv_meta or {}, (adv_meta or {}).get("test_metrics", {})
    mm, mtm = mat_meta or {}, (mat_meta or {}).get("test_metrics", {})
    nm, ntm = nlp_meta or {}, (nlp_meta or {}).get("test_metrics", {})
    im, itm = inv_meta or {}, (inv_meta or {}).get("test_metrics", {})
    cm, ctm = car_meta or {}, (car_meta or {}).get("test_metrics", {})
    cea = cm.get("engine_a_metrics", {})
    extra_rows = ""
    if atm:
        extra_rows += (
            f'<tr><td class="cell-strong">Task 4: Road to Final</td>'
            f'<td class="num"><code>{html.escape(str(am.get("chosen_model", "")))}</code> &middot; AUC {float(atm.get("roc_auc", 0)):.3f} / PR {float(atm.get("pr_auc", 0)):.3f}</td>'
            f'<td class="cell-muted">Brier {float(atm.get("brier_score", 0)):.3f} &middot; <code>road-to-final-predictor:production</code></td></tr>'
        )
    if mtm:
        extra_rows += (
            f'<tr><td class="cell-strong">Task 5: Match Win (A vs B)</td>'
            f'<td class="num"><code>{html.escape(str(mm.get("chosen_model", "")))}</code> &middot; AUC {float(mtm.get("roc_auc", 0)):.3f} / Acc {float(mtm.get("accuracy", 0))*100:.1f}%</td>'
            f'<td class="cell-muted">exact symmetry &middot; <code>match-win-predictor:production</code></td></tr>'
        )
    if ntm:
        extra_rows += (
            f'<tr><td class="cell-strong">Task 6: Bio &rarr; 45 Sports (NLP)</td>'
            f'<td class="num"><code>{html.escape(str(nm.get("chosen_model", "")))}</code> &middot; T1 {float(ntm.get("top1_accuracy", 0))*100:.1f}% / T5 {float(ntm.get("top5_accuracy", 0))*100:.1f}%</td>'
            f'<td class="cell-muted">TF-IDF + profile &middot; <code>nlp-sport-classifier:production</code></td></tr>'
        )
    if itm:
        extra_rows += (
            f'<tr><td class="cell-strong">Task 7: Sport Investment ROI</td>'
            f'<td class="num"><code>{html.escape(str(im.get("chosen_model", "")))}</code> &middot; AUC {float(itm.get("roc_auc", 0)):.3f} / PR {float(itm.get("pr_auc", 0)):.3f}</td>'
            f'<td class="cell-muted">unseen NOCs &middot; <code>sport-investment-advisor:production</code></td></tr>'
        )
    if ctm:
        extra_rows += (
            f'<tr><td class="cell-strong">Task 8: Peak Age &amp; Career</td>'
            f'<td class="num"><code>{html.escape(str(cm.get("chosen_model", "")))}</code> &middot; MAE {float(cea.get("median_mae_years", 0)):.2f}y / AUC {float(ctm.get("roc_auc", 0)):.3f}</td>'
            f'<td class="cell-muted">Quantile + Curve &middot; <code>peak-age-career-forecaster:production</code></td></tr>'
        )
    return f"""
    <div class="exec-table-scroll">
      <table class="exec-table">
        <thead><tr><th>Technical Diagnostic</th><th class="num">Value</th><th>Notes</th></tr></thead>
        <tbody>
          <tr><td class="cell-strong">Task 3 Architecture</td><td class="num"><code>{html.escape(str(meta.get('chosen_model', 'blend')))}</code></td><td class="cell-muted">{html.escape(str(meta.get('cv_strategy', '')))}</td></tr>
          <tr><td class="cell-strong">OOF Spearman &rho; / R&sup2;</td><td class="num">{float(m_oof.get('spearman_rho', 0)):.3f} / {float(m_oof.get('r2', 0)):.3f}</td><td class="cell-muted">Rank fidelity across 206 NOCs</td></tr>
          <tr><td class="cell-strong">OOF RMSLE / MAE</td><td class="num">{float(m_oof.get('rmsle', 0)):.3f} / {float(m_oof.get('mae', 0)):.2f}</td><td class="cell-muted">Zero medal-count target leakage</td></tr>
          <tr><td class="cell-strong">Conformal Log Residual (q80)</td><td class="num">{float(meta.get('q80_log_conformal', 0)):.4f}</td><td class="cell-muted">Powers 80% coverage range in Simple Predict</td></tr>
          <tr><td class="cell-strong">Task 3 W&amp;B Registry Tag</td><td class="num"><code>delegation-medal-forecaster:production</code></td><td class="cell-muted">Tracked in paris-2024-olympics-analytics-ai</td></tr>
          {extra_rows}
        </tbody>
      </table>
    </div>
    """


# ---------- Main Builder ----------

def build_ml_predictor_tab(athletes_df: pd.DataFrame) -> dict[str, Any]:
    """Build Page 6: Default consumer 'Simple Predict' + toggleable 'Analyst Lab (Advanced)'."""
    predictor = _SVC.get_predictor()
    matcher = _SVC.get_matcher()
    forecaster = _SVC.get_forecaster()
    adv_pred = _SVC.get_advancement()
    match_pred = _SVC.get_matchup()
    nlp_clf = _SVC.get_sport_nlp()
    inv_adv = _SVC.get_investment()
    car_fc = _SVC.get_career_age()
    refs = predictor.reference_tables

    country_choices = [(lbl, cc) for cc, lbl in sorted(refs["country_labels"].items(), key=lambda kv: kv[1])]
    sport_choices = list(refs["valid_sports"])
    gender_choices = list(refs["valid_genders"])
    coach_choices = ["Domestic", "Foreign", "Unknown", "None"]
    occ_choices = list(OCCUPATION_CATEGORIES)
    top_ath = athletes_df.sort_values(["gold_count", "total_medals", "num_events"], ascending=[False, False, False]).head(300)
    ath_choices = [(f"{r.name} ({r.country_code} · {r.primary_discipline})", str(r.code)) for r in top_ath.itertuples(index=False)]

    # Initial Simple Predict baseline = Algeria (ALG)
    init_noc = "ALG" if "ALG" in forecaster.noc_profiles else list(forecaster.noc_profiles.keys())[0]
    init_prof = dict(forecaster.noc_profiles[init_noc])
    init_sim = forecaster.simulate_delegation(init_prof)
    init_label = f"{init_prof['country']} ({init_noc})"
    init_actual_m = int(init_prof["actual_medals"])

    all_noc_choices = [
        (f"{('Refugee Olympic Team' if cc == 'EOR' else ('United Arab Emirates' if p['country'] == 'UA Emirates' else p['country']))} ({cc})", cc)
        for cc, p in sorted(forecaster.noc_profiles.items(), key=lambda kv: kv[1]["country"])
    ]

    sp_active_noc_state = gr.State(value=init_noc)
    sp_base_exp_state = gr.State(value=float(init_sim["expected_medals"]))

    # Top Mode Switcher (Consumer vs Analyst)
    with gr.Row(elem_classes=["sp-mode-bar"]):
        gr.HTML(
            '<div class="sp-mode-intro">'
            '<div class="sp-mode-title">AI Predictor &amp; Studio</div>'
            '<div class="sp-mode-sub">Forecast country medals, check who reaches the Final, or simulate head-to-head matchups in plain English.</div>'
            "</div>"
        )
        mode_radio = gr.Radio(
            choices=["Simple Predict", "Analyst Lab"],
            value="Simple Predict",
            show_label=False,
            container=False,
            elem_classes=["sp-mode-radio", "light-form"],
            scale=0,
            min_width=290,
        )

    # ==================== VIEW 1: SIMPLE PREDICT (DEFAULT) ====================
    with gr.Column(visible=True, elem_classes=["light-form"]) as simple_view:
        # 6-Tool Selector Strip
        with gr.Row(elem_classes=["sp-tool-bar"]):
            gr.HTML('<span class="sp-inline-lbl">Predictor:</span>')
            sp_tool_radio = gr.Radio(
                choices=[
                    "Country Medals",
                    "Road to Final",
                    "Match Winner (A vs B)",
                    "Bio → Sport Fit",
                    "Best Sport to Fund",
                    "Peak Age & Career",
                ],
                value="Country Medals",
                show_label=False,
                container=False,
                elem_classes=["sp-tool-radio", "light-form"],
                scale=1,
            )

        # ---- TOOL 1: COUNTRY MEDALS (DEFAULT) ----
        with gr.Column(visible=True) as tool_medals_col:
            gr.HTML(value=render_predictor_about_html("country_medals"), elem_classes=["pred-about-wrap"])
            # Step 1 & Step 2 Card
            with gr.Column(elem_classes=["viz-card"]):
                gr.HTML('<div class="sp-step-label">Step 1 &mdash; Pick a Country</div>')
                with gr.Row(elem_classes=["sp-preset-row"]):
                    sp_preset_btns: dict[str, gr.Button] = {}
                    for cc, lbl in COUNTRY_PRESET_LABELS:
                        if cc not in forecaster.noc_profiles:
                            continue
                        cls = ["sp-preset-btn", "sp-preset-active"] if cc == init_noc else ["sp-preset-btn"]
                        sp_preset_btns[cc] = gr.Button(lbl, size="sm", elem_classes=cls, scale=0, min_width=40)
                with gr.Row(elem_classes=["sp-custom-noc-row"]):
                    gr.HTML('<span class="sp-inline-lbl">Or search all 206 countries:</span>')
                    sp_custom_noc = gr.Dropdown(
                        choices=all_noc_choices,
                        value=init_noc,
                        show_label=False,
                        container=False,
                        filterable=True,
                        elem_classes=["sp-noc-dd"],
                    )

                gr.HTML('<div class="sp-step-label" style="margin-top:10px;">Step 2 &mdash; Pick a Quick Scenario</div>')
                sp_scenario = gr.Radio(
                    choices=SCENARIO_CHOICES,
                    value="Actual 2024 Baseline",
                    show_label=False,
                    container=False,
                    elem_classes=["sp-scenario-radio"],
                )

            # 3 Big Plain-English Result Cards + 1-Sentence Takeaway
            sp_results_html = gr.HTML(
                value=render_simple_result_cards_html(init_label, init_sim, init_actual_m, "Actual 2024 Baseline")
            )
            sp_takeaway_html = gr.HTML(
                value=render_simple_takeaway_html(init_label, init_prof, init_sim, "Actual 2024 Baseline", float(init_sim["expected_medals"]))
            )

            # Top 3 What Helps / What Hurts Visual Bars
            with gr.Column(elem_classes=["viz-card"]):
                gr.HTML(
                    '<div class="card-title-block">'
                    '<div class="card-title">What Helps &amp; What Hurts Most</div>'
                    '<div class="card-subtitle">Estimated change in expected medals if you adjust one factor at a time</div>'
                    "</div>"
                )
                sp_levers_plot = gr.Plot(
                    value=format_human_sensitivity_chart(init_sim, height=255),
                    show_label=False,
                    container=False,
                    elem_classes=["plot-compact"],
                )

            # Progressive Disclosure: Collapsed Accordion with 3 Friendly Buckets
            with gr.Accordion("Customize Levers (What-If)", open=False):
                with gr.Row(elem_classes=["sp-accordion-buckets"]):
                    with gr.Column(elem_classes=["sp-bucket-card"]):
                        gr.HTML('<div class="sp-bucket-title">Squad Size</div>')
                        sp_ath = gr.Slider(
                            label="Total Athletes", minimum=1, maximum=650, step=1,
                            value=int(init_prof["total_athletes"]),
                            info="How many athletes compete for this country",
                        )
                        sp_fem = gr.Slider(
                            label="Female Share (%)", minimum=0, maximum=100, step=1,
                            value=float(round(init_prof["female_pct"])),
                            info="Percentage of the squad who are women",
                        )
                        sp_age = gr.Slider(
                            label="Average Age (yrs)", minimum=18, maximum=38, step=0.5,
                            value=float(round(init_prof["avg_age"], 1)),
                            info="Typical age across all athletes sent",
                        )

                    with gr.Column(elem_classes=["sp-bucket-card"]):
                        gr.HTML('<div class="sp-bucket-title">Sports &amp; Events</div>')
                        sp_sports = gr.Slider(
                            label="Sports Entered", minimum=1, maximum=45, step=1,
                            value=int(init_prof["num_sports"]),
                            info="Number of distinct Olympic sports entered",
                        )
                        sp_teams = gr.Slider(
                            label="Team Entries", minimum=0, maximum=100, step=1,
                            value=int(init_prof["total_teams"]),
                            info="Relay, pairs, and team-sport squads entered",
                        )
                        sp_multi = gr.Slider(
                            label="Multi-Event Athletes (%)", minimum=0, maximum=100, step=1,
                            value=float(round(init_prof["multi_event_pct"])),
                            info="Share competing in 2 or more events",
                        )

                    with gr.Column(elem_classes=["sp-bucket-card"]):
                        gr.HTML('<div class="sp-bucket-title">Coaching &amp; Support</div>')
                        sp_coaches = gr.Slider(
                            label="Coaches", minimum=0, maximum=90, step=1,
                            value=int(init_prof["total_coaches"]),
                            info="Registered national & personal coaches",
                        )
                        sp_off = gr.Slider(
                            label="Technical Officials", minimum=0, maximum=80, step=1,
                            value=int(init_prof["noc_tech_officials_count"]),
                            info="Referees and judges from this country",
                        )
                        sp_cont = gr.Dropdown(
                            label="Region", choices=forecaster.valid_continents, value=init_prof["continent"],
                            info="Geographic region of the delegation",
                        )
                        sp_host = gr.Checkbox(
                            label="Host-Nation Advantage", value=bool(init_prof["is_host_country"] > 0.5),
                            info="Apply typical home-crowd boost (e.g., France 2024)",
                        )

                with gr.Row():
                    sp_reset_btn = gr.Button("Reset to Country Actuals", variant="secondary", elem_classes=["ml-sec-btn"], scale=0)
                    sp_update_btn = gr.Button("Update Forecast", variant="primary", elem_classes=["ml-cta-btn"], scale=0)

        # ---- TOOL 2: ROAD TO FINAL (TASK 4) ----
        init_adv_p = adv_pred.presets[0]
        init_adv_inp = {
            "country_code": init_adv_p["country_code"],
            "discipline_name": init_adv_p["discipline_name"],
            "stage_bucket": init_adv_p["stage_bucket"],
            "participant_type": init_adv_p["participant_type"],
            "gender_label": init_adv_p["gender_label"],
            "stage_field_size": init_adv_p["stage_field_size"],
            "start_order_pct": init_adv_p["start_order_pct"],
            "has_start_order": init_adv_p["has_start_order"],
            "age": init_adv_p["age"],
            "num_events": init_adv_p["num_events"],
            "has_coach": init_adv_p["has_coach"],
        }
        init_adv_res = adv_pred.predict_advancement(init_adv_inp)
        adv_active_preset_state = gr.State(value=init_adv_p["key"])
        adv_active_name_state = gr.State(value=init_adv_p["participant_name"])

        with gr.Column(visible=False) as tool_adv_col:
            gr.HTML(value=render_predictor_about_html("road_to_final"), elem_classes=["pred-about-wrap"])
            with gr.Column(elem_classes=["viz-card"]):
                gr.HTML('<div class="sp-step-label">Step 1 &mdash; Pick a Quick Example</div>')
                with gr.Row(elem_classes=["sp-preset-row"]):
                    adv_preset_btns: dict[str, gr.Button] = {}
                    for idx, pr in enumerate(adv_pred.presets):
                        cls = ["sp-preset-btn", "sp-preset-active"] if idx == 0 else ["sp-preset-btn"]
                        adv_preset_btns[pr["key"]] = gr.Button(pr["label"], size="sm", elem_classes=cls, scale=0, min_width=40)

                gr.HTML('<div class="sp-step-label" style="margin-top:10px;">Step 2 &mdash; Or Pick Sport, Round &amp; Country</div>')
                with gr.Row(elem_classes=["sp-form-grid-3"]):
                    adv_sport = gr.Dropdown(label="Sport", choices=adv_pred.valid_sports, value=init_adv_p["discipline_name"], filterable=True)
                    adv_stage = gr.Dropdown(label="Current Round", choices=adv_pred.valid_stages, value=init_adv_p["stage_bucket"])
                    adv_country = gr.Dropdown(label="Country (NOC)", choices=all_noc_choices, value=init_adv_p["country_code"], filterable=True)
                with gr.Row(elem_classes=["sp-form-grid-2"]):
                    adv_ptype = gr.Radio(label="Format", choices=[("Individual", "Person"), ("Team / Relay", "Team")], value=init_adv_p["participant_type"])
                    adv_gender = gr.Radio(label="Event Gender", choices=adv_pred.valid_genders, value=init_adv_p["gender_label"])

            adv_results_html = gr.HTML(
                value=render_adv_result_cards_html(
                    init_adv_p["participant_name"], init_adv_p["discipline_name"], init_adv_p["stage_bucket"],
                    init_adv_res, init_adv_p["actual_reached_final"],
                )
            )
            adv_takeaway_html = gr.HTML(
                value=render_adv_takeaway_html(
                    init_adv_p["participant_name"], init_adv_p["discipline_name"], init_adv_p["stage_bucket"],
                    init_adv_p["stage_field_size"], init_adv_res,
                )
            )
            with gr.Column(elem_classes=["viz-card"]):
                gr.HTML(
                    '<div class="card-title-block">'
                    '<div class="card-title">What Helps &amp; What Hurts Most</div>'
                    '<div class="card-subtitle">Estimated shift in chance to reach the Final when changing one factor at a time</div>'
                    "</div>"
                )
                adv_drivers_plot = gr.Plot(value=adv_pred.plot_driver_factors(init_adv_res, height=265), show_label=False, container=False, elem_classes=["plot-compact"])

            with gr.Accordion("Fine-Tune Athlete & Heat Details (Optional)", open=False):
                with gr.Row(elem_classes=["sp-accordion-buckets"]):
                    with gr.Column(elem_classes=["sp-bucket-card"]):
                        gr.HTML('<div class="sp-bucket-title">Athlete Profile</div>')
                        adv_age = gr.Slider(label="Age (yrs)", minimum=14, maximum=55, step=0.5, value=float(init_adv_p["age"]), info="Athlete age (or team average age)")
                        adv_events = gr.Slider(label="Events Entered", minimum=1, maximum=8, step=1, value=int(init_adv_p["num_events"]), info="Total events entered at Paris 2024")
                    with gr.Column(elem_classes=["sp-bucket-card"]):
                        gr.HTML('<div class="sp-bucket-title">Round &amp; Heat Context</div>')
                        adv_field_sz = gr.Slider(label="Competitors in Round", minimum=2, maximum=90, step=1, value=int(init_adv_p["stage_field_size"]), info="How many entries start this round")
                        adv_start_pct = gr.Slider(label="Start Position (%)", minimum=0, maximum=100, step=5, value=int(round(init_adv_p["start_order_pct"] * 100)), info="0% = early lane / draw, 100% = late")
                    with gr.Column(elem_classes=["sp-bucket-card"]):
                        gr.HTML('<div class="sp-bucket-title">Coaching Support</div>')
                        adv_coach = gr.Checkbox(label="Registered Coach Listed", value=bool(init_adv_p["has_coach"]), info="Whether a coach is listed in official entries")
                with gr.Row():
                    adv_reset_btn = gr.Button("Reset to Example", variant="secondary", elem_classes=["ml-sec-btn"], scale=0)
                    adv_update_btn = gr.Button("Update Prediction", variant="primary", elem_classes=["ml-cta-btn"], scale=0)

        # ---- TOOL 3: MATCH WINNER (A vs B) (TASK 5) ----
        init_m_p = match_pred.presets[0]
        init_m_res = match_pred.predict_matchup(
            init_m_p["sport"], init_m_p["noc_a"], init_m_p["noc_b"],
            init_m_p["stage_tier"], init_m_p["gender_label"],
        )

        with gr.Column(visible=False) as tool_match_col:
            gr.HTML(value=render_predictor_about_html("match_winner"), elem_classes=["pred-about-wrap"])
            with gr.Column(elem_classes=["viz-card"]):
                gr.HTML('<div class="sp-step-label">Step 1 &mdash; Pick a Headline Matchup</div>')
                with gr.Row(elem_classes=["sp-preset-row"]):
                    mat_preset_btns: dict[str, gr.Button] = {}
                    for idx, mp in enumerate(match_pred.presets):
                        cls = ["sp-preset-btn", "sp-preset-active"] if idx == 0 else ["sp-preset-btn"]
                        mat_preset_btns[mp["key"]] = gr.Button(mp["label"], size="sm", elem_classes=cls, scale=0, min_width=40)

                gr.HTML('<div class="sp-step-label" style="margin-top:10px;">Step 2 &mdash; Or Build Your Own Matchup</div>')
                with gr.Row(elem_classes=["sp-form-grid-match"]):
                    mat_sport = gr.Dropdown(label="Sport", choices=match_pred.valid_sports, value=init_m_p["sport"], filterable=True)
                    mat_noc_a = gr.Dropdown(label="Side A (Teal)", choices=all_noc_choices, value=init_m_p["noc_a"], filterable=True)
                    mat_swap_btn = gr.Button("Swap A ↔ B", size="sm", elem_classes=["sp-swap-btn"], scale=0, min_width=110)
                    mat_noc_b = gr.Dropdown(label="Side B (Gold)", choices=all_noc_choices, value=init_m_p["noc_b"], filterable=True)
                with gr.Row(elem_classes=["sp-form-grid-2"]):
                    mat_stage = gr.Dropdown(label="Match Round", choices=match_pred.valid_stages, value=init_m_p["stage_tier"])
                    mat_gender = gr.Radio(label="Event Gender", choices=match_pred.valid_genders, value=init_m_p["gender_label"])

            mat_hero_html = gr.HTML(value=render_match_hero_html(init_m_res))
            mat_results_html = gr.HTML(value=render_match_result_cards_html(init_m_res))
            mat_takeaway_html = gr.HTML(value=render_match_takeaway_html(init_m_res))

            with gr.Column(elem_classes=["viz-card"]):
                gr.HTML(
                    '<div class="card-title-block">'
                    '<div class="card-title">Key Edge Factors (Side A vs Side B)</div>'
                    '<div class="card-subtitle">Swapping Side A and Side B always flips probabilities cleanly (A% + B% = 100%)</div>'
                    "</div>"
                )
                mat_factors_plot = gr.Plot(value=match_pred.plot_matchup_factors(init_m_res, height=255), show_label=False, container=False, elem_classes=["plot-compact"])

            with gr.Accordion("Adjust Squad Profiles (What-If)", open=False):
                with gr.Row(elem_classes=["sp-form-grid-2"]):
                    with gr.Column(elem_classes=["sp-bucket-card"]):
                        gr.HTML('<div class="sp-bucket-title">Side A Profile Override</div>')
                        mat_age_a = gr.Slider(label="Side A Avg Age (yrs)", minimum=16, maximum=45, step=0.5, value=round(float(init_m_res["profile_a"]["age"]), 1))
                        mat_ev_a = gr.Slider(label="Side A Events Entered", minimum=1, maximum=6, step=1, value=max(1, int(round(float(init_m_res["profile_a"]["num_events"])))))
                    with gr.Column(elem_classes=["sp-bucket-card"]):
                        gr.HTML('<div class="sp-bucket-title">Side B Profile Override</div>')
                        mat_age_b = gr.Slider(label="Side B Avg Age (yrs)", minimum=16, maximum=45, step=0.5, value=round(float(init_m_res["profile_b"]["age"]), 1))
                        mat_ev_b = gr.Slider(label="Side B Events Entered", minimum=1, maximum=6, step=1, value=max(1, int(round(float(init_m_res["profile_b"]["num_events"])))))
                with gr.Row():
                    mat_reset_btn = gr.Button("Reset to Country Defaults", variant="secondary", elem_classes=["ml-sec-btn"], scale=0)
                    mat_update_btn = gr.Button("Update Matchup", variant="primary", elem_classes=["ml-cta-btn"], scale=0)

        # ---- TOOL 4: BIO -> SPORT FIT (TASK 6 / #6) ----
        init_np = nlp_clf.presets[0]
        init_np_res = nlp_clf.predict_sport(
            init_np["bio_text"], init_np["age"], init_np["height_cm"],
            init_np["gender"], init_np["is_team_athlete"], init_np["num_languages"], init_np["continent"],
        )
        with gr.Column(visible=False) as tool_nlp_col:
            gr.HTML(value=render_predictor_about_html("bio_sport"), elem_classes=["pred-about-wrap"])
            with gr.Column(elem_classes=["viz-card"]):
                gr.HTML('<div class="sp-step-label">Step 1 &mdash; Pick a Sample Profile</div>')
                with gr.Row(elem_classes=["sp-preset-row"]):
                    nlp_preset_btns: dict[str, gr.Button] = {}
                    for idx, np_p in enumerate(nlp_clf.presets):
                        cls = ["sp-preset-btn", "sp-preset-active"] if idx == 0 else ["sp-preset-btn"]
                        nlp_preset_btns[np_p["key"]] = gr.Button(np_p["label"], size="sm", elem_classes=cls, scale=0, min_width=40)

                gr.HTML('<div class="sp-step-label" style="margin-top:10px;">Step 2 &mdash; Or Describe Your Background &amp; Profile</div>')
                nlp_bio_box = gr.Textbox(
                    label="Hobbies, Background, Inspiration or Dream Sport",
                    value=init_np["bio_text"],
                    lines=2,
                    placeholder="e.g. Love swimming laps in the pool, endurance workouts, music and racing...",
                )
                with gr.Row(elem_classes=["sp-form-grid-3"]):
                    nlp_age = gr.Slider(label="Age (yrs)", minimum=12, maximum=60, step=1, value=float(init_np["age"]))
                    nlp_height = gr.Slider(label="Height cm (0 = skip)", minimum=0, maximum=220, step=1, value=float(init_np["height_cm"]))
                    nlp_continent = gr.Dropdown(label="Region", choices=nlp_clf.valid_continents, value=init_np["continent"])
                with gr.Row(elem_classes=["sp-form-grid-2"]):
                    nlp_gender = gr.Radio(label="Gender", choices=nlp_clf.valid_genders, value=init_np["gender"])
                    nlp_team = gr.Checkbox(label="Prefer Team / Relay Sports", value=bool(init_np["is_team_athlete"]))
                with gr.Row():
                    nlp_run_btn = gr.Button("Find My Best Sports", variant="primary", elem_classes=["ml-cta-btn"], scale=0)

            nlp_results_html = gr.HTML(value=render_nlp_result_cards_html(init_np_res))
            nlp_takeaway_html = gr.HTML(value=render_nlp_takeaway_html(init_np_res))
            with gr.Column(elem_classes=["viz-card"]):
                gr.HTML('<div class="card-title-block"><div class="card-title">Top 5 Matching Olympic Sports</div><div class="card-subtitle">Predicted from text clues + basic profile across all 45 Paris 2024 sports</div></div>')
                nlp_plot = gr.Plot(value=nlp_clf.plot_top5_sports(init_np_res, height=255), show_label=False, container=False, elem_classes=["plot-compact"])

        # ---- TOOL 5: BEST SPORT TO FUND (TASK 7 / #7) ----
        init_inv_noc = "ALG" if "ALG" in inv_adv.valid_nocs else inv_adv.valid_nocs[0]
        init_inv_rec = inv_adv.recommend_sports(init_inv_noc, add_athletes=3, add_coaches=1, add_teams=0, scope="all", top_k=10)
        inv_noc_state = gr.State(value=init_inv_noc)
        with gr.Column(visible=False) as tool_inv_col:
            gr.HTML(value=render_predictor_about_html("sport_investment"), elem_classes=["pred-about-wrap"])
            with gr.Column(elem_classes=["viz-card"]):
                gr.HTML('<div class="sp-step-label">Step 1 &mdash; Pick a Country</div>')
                with gr.Row(elem_classes=["sp-preset-row"]):
                    inv_preset_btns: dict[str, gr.Button] = {}
                    for cc, lbl in COUNTRY_PRESET_LABELS:
                        if cc not in inv_adv.valid_nocs:
                            continue
                        cls = ["sp-preset-btn", "sp-preset-active"] if cc == init_inv_noc else ["sp-preset-btn"]
                        inv_preset_btns[cc] = gr.Button(lbl, size="sm", elem_classes=cls, scale=0, min_width=40)
                with gr.Row(elem_classes=["sp-custom-noc-row"]):
                    gr.HTML('<span class="sp-inline-lbl">Or search all 206 countries:</span>')
                    inv_custom_noc = gr.Dropdown(choices=all_noc_choices, value=init_inv_noc, show_label=False, container=False, filterable=True, elem_classes=["sp-noc-dd"])

                gr.HTML('<div class="sp-step-label" style="margin-top:10px;">Step 2 &mdash; Pick Funding Package</div>')
                inv_budget = gr.Radio(
                    show_label=False,
                    container=False,
                    choices=["+2 Athletes & +1 Coach", "+3 Athletes & +1 Coach", "+6 Athletes & +2 Coaches", "+8 Athletes & +2 Teams"],
                    value="+3 Athletes & +1 Coach",
                    elem_classes=["sp-scenario-radio"],
                )
                gr.HTML('<div class="sp-step-label" style="margin-top:8px;">Step 3 &mdash; Sports Scope</div>')
                inv_scope = gr.Radio(
                    show_label=False,
                    container=False,
                    choices=[("All 45 Sports", "all"), ("Active Only", "existing"), ("New Entry", "new_entry")],
                    value="all",
                    elem_classes=["sp-scenario-radio"],
                )

            inv_results_html = gr.HTML(value=render_inv_result_cards_html(init_inv_rec))
            inv_takeaway_html = gr.HTML(value=render_inv_takeaway_html(init_inv_rec))
            with gr.Column(elem_classes=["viz-card"]):
                gr.HTML('<div class="card-title-block"><div class="card-title">Top 8 Sports by Medal-Chance Lift</div><div class="card-subtitle">Current 2024 odds vs. funded scenario</div></div>')
                inv_plot = gr.Plot(value=inv_adv.plot_investment_roi(init_inv_rec, height=300), show_label=False, container=False, elem_classes=["plot-secondary"])
            with gr.Column(elem_classes=["viz-card"]):
                gr.HTML('<div class="card-title-block"><div class="card-title">Top 10 Ranked Investment Priorities</div><div class="card-subtitle">Sorted by estimated medal-chance boost</div></div>')
                inv_table_html = gr.HTML(value=render_inv_table_html(init_inv_rec))

        # ---- TOOL 6: PEAK AGE & CAREER (TASK 8 / #9) ----
        init_cp = car_fc.presets[0]
        init_cp_res = car_fc.forecast_career(
            init_cp["sport"], init_cp["age"], init_cp["gender"], init_cp["country_code"],
            init_cp["num_events"], init_cp["is_team_athlete"], init_cp["has_coach"],
        )
        with gr.Column(visible=False) as tool_car_col:
            gr.HTML(value=render_predictor_about_html("peak_age_career"), elem_classes=["pred-about-wrap"])
            with gr.Column(elem_classes=["viz-card"]):
                gr.HTML('<div class="sp-step-label">Step 1 &mdash; Pick an Athlete Example</div>')
                with gr.Row(elem_classes=["sp-preset-row"]):
                    car_preset_btns: dict[str, gr.Button] = {}
                    for idx, cp in enumerate(car_fc.presets):
                        cls = ["sp-preset-btn", "sp-preset-active"] if idx == 0 else ["sp-preset-btn"]
                        car_preset_btns[cp["key"]] = gr.Button(cp["label"], size="sm", elem_classes=cls, scale=0, min_width=40)

                gr.HTML('<div class="sp-step-label" style="margin-top:10px;">Step 2 &mdash; Or Customize Sport &amp; Age</div>')
                with gr.Row(elem_classes=["sp-form-grid-3"]):
                    car_sport = gr.Dropdown(label="Sport", choices=car_fc.valid_sports, value=init_cp["sport"], filterable=True)
                    car_age = gr.Slider(label="Current Age (yrs)", minimum=14, maximum=52, step=0.5, value=float(init_cp["age"]))
                    car_country = gr.Dropdown(label="Country (NOC)", choices=all_noc_choices, value=init_cp["country_code"], filterable=True)
                with gr.Row(elem_classes=["sp-form-grid-2"]):
                    car_gender = gr.Radio(label="Gender", choices=car_fc.valid_genders, value=init_cp["gender"])
                    car_events = gr.Slider(label="Events Entered", minimum=1, maximum=8, step=1, value=int(init_cp["num_events"]))

            car_results_html = gr.HTML(value=render_career_result_cards_html(init_cp["name"], init_cp_res))
            car_takeaway_html = gr.HTML(value=render_career_takeaway_html(init_cp["name"], init_cp_res))
            with gr.Column(elem_classes=["viz-card"]):
                gr.HTML('<div class="card-title-block"><div class="card-title">8-Year Career Curve (Paris 2024 &rarr; LA 2028 &rarr; Brisbane 2032)</div><div class="card-subtitle">Gold shaded area marks the typical medallist prime age window (middle 50%)</div></div>')
                car_plot = gr.Plot(value=car_fc.plot_career_trajectory(init_cp_res, height=275), show_label=False, container=False, elem_classes=["plot-compact"])

    # ==================== VIEW 2: ANALYST LAB (ADVANCED) ====================
    with gr.Column(visible=False, elem_classes=["light-form"]) as analyst_view:
        default_code = LEGEND_PRESETS[0]["code"]
        init_inputs, init_actual = predictor.extract_athlete_inputs(default_code, athletes_df)
        init_pred = predictor.predict_athlete(init_inputs, include_shap=True, top_k=15)
        init_cf = generate_counterfactuals(predictor, init_inputs, init_pred["calibrated_probability"], top_k=3)

        last_event_id_state = gr.State(value="")
        last_cf_levers_state = gr.State(value=init_cf["levers"])
        last_actual_state = gr.State(value=init_actual)

        with gr.Tabs(elem_classes=["ml-subtabs"]):
            # 6A: Podium Scout & Counterfactuals
            with gr.Tab("Podium Scout & Counterfactuals"):
                gr.HTML(value=render_predictor_about_html("podium_scout"), elem_classes=["pred-about-wrap"])
                with gr.Row(elem_classes=["legend-bar"]):
                    gr.HTML('<span class="legend-bar-label">Olympic Legends:</span>')
                    preset_btns: dict[str, gr.Button] = {}
                    for preset in LEGEND_PRESETS:
                        preset_btns[preset["key"]] = gr.Button(preset["label"], size="sm", elem_classes=["legend-chip-btn"], scale=0, min_width=60)

                with gr.Row(elem_classes=["ml-grid-4-8"]):
                    with gr.Column(elem_classes=["viz-card"]):
                        gr.HTML('<div class="card-title">Athlete Profile (Pre-Games)</div>')
                        real_picker = gr.Dropdown(label="Load Real Paris 2024 Olympian", choices=ath_choices, value=default_code, filterable=True, allow_custom_value=False)
                        with gr.Row():
                            in_country = gr.Dropdown(label="Country (NOC)", choices=country_choices, value=init_inputs["country_code"])
                            in_sport = gr.Dropdown(label="Sport / Discipline", choices=sport_choices, value=init_inputs["primary_discipline"])
                        with gr.Row():
                            in_gender = gr.Radio(label="Gender", choices=gender_choices, value=init_inputs["gender"])
                            in_age = gr.Slider(label="Age (yrs)", minimum=12, maximum=65, step=0.5, value=init_inputs["age"])
                        with gr.Row():
                            in_height = gr.Slider(label="Height cm (0 = N/R)", minimum=0, maximum=222, step=1, value=float(init_inputs["height_cm"] or 0))
                            in_events = gr.Slider(label="Events Entered", minimum=1, maximum=8, step=1, value=int(init_inputs["num_events"]))
                        with gr.Row(elem_classes=["ml-field-gap"]):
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
                        reveal_chk = gr.Checkbox(label="Reveal actual Paris 2024 result", value=True)

                    with gr.Column():
                        with gr.Column(elem_classes=["viz-card"]):
                            verdict_html = gr.HTML(value=_render_verdict_html(init_pred, init_actual["name"], init_inputs, init_actual, True))

                        with gr.Column(elem_classes=["viz-card"]):
                            with gr.Row(elem_classes=["card-header"]):
                                gr.HTML('<div class="card-title">Local Exact TreeSHAP Explanation (Weighted Ensemble)</div>', elem_classes=["card-title-wrap"])
                                shap_k_radio = gr.Radio(choices=[("Top 10", 10), ("Top 15", 15)], value=10, show_label=False, container=False, elem_classes=["card-toggle"], scale=0)
                            shap_plot = gr.Plot(value=predictor.build_local_shap_figure(init_pred, top_k=10), show_label=False, container=False, elem_classes=["ml-plot-box"])
                            gr.HTML('<div class="shap-note">SHAP values show how the ensemble allocates log-odds credit relative to the training baseline; they do not establish causality.</div>')

                        with gr.Column(elem_classes=["viz-card"]):
                            gr.HTML('<div class="card-title">Counterfactual &ldquo;Path to Podium&rdquo; (immutable traits locked)</div>')
                            cf_html = gr.HTML(value=_render_counterfactual_cards_html(init_cf))
                            with gr.Row(elem_classes=["cf-btn-row"]):
                                apply_cf_1 = gr.Button("Apply Lever 1", size="sm", elem_classes=["ml-sec-btn"])
                                apply_cf_2 = gr.Button("Apply Lever 2", size="sm", elem_classes=["ml-sec-btn"])
                                apply_cf_3 = gr.Button("Apply Lever 3", size="sm", elem_classes=["ml-sec-btn"])

                        with gr.Row(elem_classes=["feedback-strip"]):
                            gr.HTML('<span class="fb-lbl">W&amp;B Feedback:</span>', elem_classes=["fb-lbl-wrap"])
                            fb_note = gr.Textbox(placeholder="Optional note (injury, form, upset)…", show_label=False, container=False, elem_classes=["fb-note-box"])
                            fb_up = gr.Button("Looks Accurate", size="sm", elem_classes=["ml-sec-btn"], scale=0)
                            fb_down = gr.Button("Surprising / Off", size="sm", elem_classes=["ml-alert-btn"], scale=0)
                            fb_status = gr.HTML('<span style="font-size:11px;color:#64748B;white-space:nowrap;">Ready</span>', elem_classes=["fb-lbl-wrap"])

            # 6B: Head-to-Head Duel
            with gr.Tab("Head-to-Head Duel"):
                gr.HTML(value=render_predictor_about_html("head_to_head_duel"), elem_classes=["pred-about-wrap"])
                with gr.Row(elem_classes=["legend-bar"]):
                    gr.HTML('<span class="legend-bar-label">Quick Matchups:</span>')
                    duel_p1 = gr.Button("Nemour vs Biles", size="sm", elem_classes=["legend-chip-btn"], scale=0)
                    duel_p2 = gr.Button("Marchand vs Duplantis", size="sm", elem_classes=["legend-chip-btn"], scale=0)
                    duel_p3 = gr.Button("Khelif vs Djokovic", size="sm", elem_classes=["legend-chip-btn"], scale=0)

                with gr.Column(elem_classes=["viz-card"]):
                    with gr.Row(elem_classes=["duel-picker-row"]):
                        duel_a = gr.Dropdown(label="Athlete A (Teal)", choices=ath_choices, value="1545688", filterable=True)
                        duel_b = gr.Dropdown(label="Athlete B (Gold)", choices=ath_choices, value="1959861", filterable=True)
                        duel_btn = gr.Button("Run Duel", variant="primary", elem_classes=["ml-cta-btn"], scale=0)

                init_ua, init_ma = predictor.extract_athlete_inputs("1545688", athletes_df)
                init_ub, init_mb = predictor.extract_athlete_inputs("1959861", athletes_df)
                init_duel = predictor.predict_duel(init_ua, init_ub, f"{init_ma['name']} ({init_ma['country_code']})", f"{init_mb['name']} ({init_mb['country_code']})")

                with gr.Column(elem_classes=["viz-card"]):
                    duel_banner_html = gr.HTML(value=_render_duel_banner_html(init_duel))
                with gr.Row(elem_classes=["ml-grid-7-5"]):
                    with gr.Column(elem_classes=["viz-card"]):
                        gr.HTML('<div class="card-title">Differential SHAP Tug-of-War (&Delta;SHAP = A &minus; B)</div>')
                        duel_plot = gr.Plot(value=init_duel["duel_shap_fig"], show_label=False, container=False, elem_classes=["ml-plot-box"])
                    with gr.Column(elem_classes=["viz-card"]):
                        gr.HTML('<div class="card-title">Pre-Games Tale of the Tape</div>')
                        duel_table_html = gr.HTML(value=_render_duel_table_html(init_duel))

            # 6C: Olympic Twin & 45-Sport Atlas
            with gr.Tab("Olympic Twin & 45-Sport Atlas"):
                gr.HTML(value=render_predictor_about_html("olympic_twin"), elem_classes=["pred-about-wrap"])
                with gr.Column(elem_classes=["viz-card"]):
                    with gr.Row(elem_classes=["card-header"]):
                        gr.HTML('<div class="card-title">45-Discipline Archetype Atlas (100%-Coverage Features)</div>', elem_classes=["card-title-wrap"])
                        atlas_mode = gr.Radio(choices=[("PCA Biplot (45)", "pca"), ("MDS Distance (45)", "mds"), ("Biometric (14)", "biometric")], value="pca", show_label=False, container=False, elem_classes=["card-toggle"], scale=0)
                    init_twin = matcher.find_twins({"age": 24, "height_cm": 175, "gender": "Female", "num_events": 2, "is_team_athlete": False})
                    atlas_plot = gr.Plot(
                        value=matcher.plot_sport_atlas_plotly(view_mode="pca", user_xy=init_twin["user_pca_xy"], highlight_sport=init_twin["highlight_sport"]),
                        show_label=False, container=False, elem_classes=["ml-plot-tall"],
                    )

                with gr.Row(elem_classes=["ml-grid-5-7"]):
                    with gr.Column(elem_classes=["viz-card"]):
                        gr.HTML('<div class="card-title">Find Your Olympic Twin (11,113 Indexed)</div>')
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

                    with gr.Column(elem_classes=["viz-card"]):
                        gr.HTML('<div class="card-title">You vs #1 Olympic Twin vs Sport Median</div>')
                        tw_radar_plot = gr.Plot(value=matcher.plot_twin_radar_plotly(init_twin), show_label=False, container=False, elem_classes=["ml-plot-box"])
                        tw_bio_html = gr.HTML(value=_render_twin_bio_html(init_twin))

            # 6D: Overperformance & Technical ML Diagnostics
            with gr.Tab("Overperformance & Diagnostics"):
                gr.HTML(value=render_predictor_about_html("overperformance_diag"), elem_classes=["pred-about-wrap"])
                with gr.Row(elem_classes=["ml-grid-6-6"]):
                    with gr.Column(elem_classes=["viz-card"]):
                        with gr.Row(elem_classes=["card-header"]):
                            gr.HTML('<div class="card-title">Actual vs Expected Medals (206 NOCs, OOF)</div>', elem_classes=["card-title-wrap"])
                            dl_scope = gr.Radio(choices=[("All 206", "all"), ("Medalling", "medalling"), ("Small <50", "small")], value="all", show_label=False, container=False, elem_classes=["card-toggle"], scale=0)
                        dl_scatter_plot = gr.Plot(value=forecaster.plot_overperformance_scatter(scope="all", highlight_noc=init_noc), show_label=False, container=False, elem_classes=["ml-plot-box"])

                    with gr.Column(elem_classes=["viz-card"]):
                        with gr.Row(elem_classes=["card-header"]):
                            gr.HTML('<div class="card-title">Punching Above Their Weight Index</div>', elem_classes=["card-title-wrap"])
                            dl_rank_mode = gr.Radio(choices=[("Top Over.", "overperformers"), ("Small <50", "small"), ("Below Exp.", "underperformers")], value="overperformers", show_label=False, container=False, elem_classes=["card-toggle"], scale=0)
                        dl_table_html = gr.HTML(value=_render_overperf_table_html(forecaster.get_overperformance_table("overperformers")))

                with gr.Column(elem_classes=["viz-card"]):
                    gr.HTML('<div class="card-title">Technical Model Diagnostics (OOF Calibration, Conformal Residuals &amp; W&amp;B Tags)</div>')
                    gr.HTML(value=_render_tech_diagnostics_html(forecaster, adv_pred.metadata, match_pred.metadata, nlp_clf.metadata, inv_adv.metadata, car_fc.metadata))

    # ---------- Callbacks: Mode & Tool Switchers ----------
    mode_radio.change(
        fn=lambda m: (gr.update(visible=(m == "Simple Predict")), gr.update(visible=(m != "Simple Predict"))),
        inputs=[mode_radio],
        outputs=[simple_view, analyst_view],
        show_progress="hidden",
    )

    sp_tool_radio.change(
        fn=lambda t: (
            gr.update(visible=(t == "Country Medals")),
            gr.update(visible=(t == "Road to Final")),
            gr.update(visible=(t == "Match Winner (A vs B)")),
            gr.update(visible=(t == "Bio → Sport Fit")),
            gr.update(visible=(t == "Best Sport to Fund")),
            gr.update(visible=(t == "Peak Age & Career")),
        ),
        inputs=[sp_tool_radio],
        outputs=[tool_medals_col, tool_adv_col, tool_match_col, tool_nlp_col, tool_inv_col, tool_car_col],
        show_progress="hidden",
    )

    # ---------- Callbacks: Bio -> Sport Fit (Task 6 / #6) ----------
    nlp_preset_map = {p["key"]: p for p in nlp_clf.presets}

    def _run_nlp(bio, age, ht, gen, tm, cont, active_key=""):
        res = nlp_clf.predict_sport(bio, float(age), None if float(ht or 0) <= 0 else float(ht), gen, bool(tm), 2, cont)
        get_monitor().log_prediction(
            task="nlp_sport",
            profile_summary=f"Bio->{res['top_sport']} ({res['top_pct']:.0f}%)",
            prediction_value=res["top_sports"][0]["prob"],
            conformal_label=res["confidence_label"],
            latency_ms=res["latency_ms"],
        )
        b_upd = [gr.update(elem_classes=["sp-preset-btn", "sp-preset-active"] if pk == active_key else ["sp-preset-btn"]) for pk in nlp_preset_btns]
        return render_nlp_result_cards_html(res), render_nlp_takeaway_html(res), nlp_clf.plot_top5_sports(res, height=255), *b_upd

    nlp_outs = [nlp_results_html, nlp_takeaway_html, nlp_plot, *nlp_preset_btns.values()]
    for pk, btn in nlp_preset_btns.items():
        def _apply_np(key=pk):
            p = nlp_preset_map[key]
            r = _run_nlp(p["bio_text"], p["age"], p["height_cm"], p["gender"], p["is_team_athlete"], p["continent"], active_key=key)
            return p["bio_text"], float(p["age"]), float(p["height_cm"]), p["gender"], bool(p["is_team_athlete"]), p["continent"], *r
        btn.click(fn=_apply_np, inputs=[], outputs=[nlp_bio_box, nlp_age, nlp_height, nlp_gender, nlp_team, nlp_continent, *nlp_outs], show_progress="hidden")
    nlp_run_btn.click(fn=_run_nlp, inputs=[nlp_bio_box, nlp_age, nlp_height, nlp_gender, nlp_team, nlp_continent], outputs=nlp_outs, show_progress="hidden")

    # ---------- Callbacks: Best Sport to Fund (Task 7 / #7) ----------
    def _parse_budget(lbl: str) -> tuple[int, int, int]:
        if "+2 Athletes" in lbl:
            return 2, 1, 0
        if "+6 Athletes" in lbl:
            return 6, 2, 0
        if "+8 Athletes" in lbl:
            return 8, 1, 2
        return 3, 1, 0

    def _run_inv(cc: str, budget_lbl: str, scope: str):
        na, nc, nt = _parse_budget(budget_lbl)
        rec = inv_adv.recommend_sports(cc, add_athletes=na, add_coaches=nc, add_teams=nt, scope=scope, top_k=10)
        get_monitor().log_prediction(
            task="investment",
            profile_summary=f"ROI {cc}->{rec['top_sport']} ({rec.get('top_uplift_pp', 0):+.1f} pts)",
            prediction_value=float(rec.get("top_funded_pct", 0.0)) / 100.0,
            conformal_label=scope,
            latency_ms=rec["latency_ms"],
        )
        b_upd = [gr.update(elem_classes=["sp-preset-btn", "sp-preset-active"] if bcc == cc else ["sp-preset-btn"]) for bcc in inv_preset_btns]
        return cc, cc, render_inv_result_cards_html(rec), render_inv_takeaway_html(rec), inv_adv.plot_investment_roi(rec, height=295), render_inv_table_html(rec), *b_upd

    inv_outs = [inv_noc_state, inv_custom_noc, inv_results_html, inv_takeaway_html, inv_plot, inv_table_html, *inv_preset_btns.values()]
    for bcc, btn in inv_preset_btns.items():
        btn.click(fn=lambda b, s, code=bcc: _run_inv(code, b, s), inputs=[inv_budget, inv_scope], outputs=inv_outs, show_progress="hidden")
    inv_custom_noc.change(fn=lambda code, b, s: _run_inv(code, b, s) if code in inv_adv.valid_nocs else [gr.skip()] * len(inv_outs), inputs=[inv_custom_noc, inv_budget, inv_scope], outputs=inv_outs, show_progress="hidden")
    inv_budget.change(fn=lambda b, s, code: _run_inv(code, b, s), inputs=[inv_budget, inv_scope, inv_noc_state], outputs=inv_outs, show_progress="hidden")
    inv_scope.change(fn=lambda s, b, code: _run_inv(code, b, s), inputs=[inv_scope, inv_budget, inv_noc_state], outputs=inv_outs, show_progress="hidden")

    # ---------- Callbacks: Peak Age & Career (Task 8 / #9) ----------
    car_preset_map = {p["key"]: p for p in car_fc.presets}

    def _run_car(name_lbl, sp, age, gen, cc, ev, active_key=""):
        res = car_fc.forecast_career(sp, float(age), gen, cc, int(ev))
        get_monitor().log_prediction(
            task="career_age",
            profile_summary=f"Career {sp} ({float(age):.0f}y -> {res['best_games']})",
            prediction_value=float(res["prob_now"]) / 100.0,
            conformal_label=res["career_phase"],
            latency_ms=res["latency_ms"],
        )
        b_upd = [gr.update(elem_classes=["sp-preset-btn", "sp-preset-active"] if pk == active_key else ["sp-preset-btn"]) for pk in car_preset_btns]
        return render_career_result_cards_html(name_lbl, res), render_career_takeaway_html(name_lbl, res), car_fc.plot_career_trajectory(res, height=275), *b_upd

    car_outs = [car_results_html, car_takeaway_html, car_plot, *car_preset_btns.values()]
    for pk, btn in car_preset_btns.items():
        def _apply_cp(key=pk):
            p = car_preset_map[key]
            r = _run_car(p["name"], p["sport"], p["age"], p["gender"], p["country_code"], p["num_events"], active_key=key)
            return p["sport"], float(p["age"]), p["country_code"], p["gender"], int(p["num_events"]), *r
        btn.click(fn=_apply_cp, inputs=[], outputs=[car_sport, car_age, car_country, car_gender, car_events, *car_outs], show_progress="hidden")
    for comp in (car_sport, car_country, car_gender):
        comp.change(fn=lambda sp, a, cc, g, ev: _run_car(f"{match_pred.get_country_label(cc)} Athlete", sp, a, g, cc, ev, active_key=""), inputs=[car_sport, car_age, car_country, car_gender, car_events], outputs=car_outs, show_progress="hidden")
    for sl in (car_age, car_events):
        sl.release(fn=lambda sp, a, cc, g, ev: _run_car(f"{match_pred.get_country_label(cc)} Athlete", sp, a, g, cc, ev, active_key=""), inputs=[car_sport, car_age, car_country, car_gender, car_events], outputs=car_outs, show_progress="hidden")

    # ---------- Callbacks: Road to Final (Task 4) ----------
    adv_preset_map = {p["key"]: p for p in adv_pred.presets}

    def _adv_render(name_lbl, sp, sb, cc, pt, gl, age, n_ev, fs, start_pct, has_c, actual_flag=None, active_key=""):
        inp = {
            "country_code": cc, "discipline_name": sp, "stage_bucket": sb,
            "participant_type": pt, "gender_label": gl, "age": float(age),
            "num_events": int(n_ev), "stage_field_size": int(fs),
            "start_order_pct": float(start_pct) / 100.0, "has_start_order": 1.0,
            "has_coach": bool(has_c),
        }
        res = adv_pred.predict_advancement(inp)
        get_monitor().log_prediction(
            task="advancement",
            profile_summary=f"{name_lbl} · {sp} ({sb})",
            prediction_value=res["probability"],
            conformal_label=res["verdict_tier"],
            latency_ms=res["latency_ms"],
        )
        btn_updates = [
            gr.update(elem_classes=["sp-preset-btn", "sp-preset-active"] if pk == active_key else ["sp-preset-btn"])
            for pk in adv_preset_btns
        ]
        return (
            render_adv_result_cards_html(name_lbl, sp, sb, res, actual_flag),
            render_adv_takeaway_html(name_lbl, sp, sb, int(fs), res),
            adv_pred.plot_driver_factors(res, height=265),
            *btn_updates,
        )

    def _apply_adv_preset(pkey: str):
        p = adv_preset_map[pkey]
        out_r = _adv_render(
            p["participant_name"], p["discipline_name"], p["stage_bucket"],
            p["country_code"], p["participant_type"], p["gender_label"],
            p["age"], p["num_events"], p["stage_field_size"],
            int(round(p["start_order_pct"] * 100)), p["has_coach"],
            actual_flag=p["actual_reached_final"], active_key=pkey,
        )
        return (
            pkey, p["participant_name"],
            p["discipline_name"], p["stage_bucket"], p["country_code"],
            p["participant_type"], p["gender_label"],
            float(p["age"]), int(p["num_events"]), int(p["stage_field_size"]),
            int(round(p["start_order_pct"] * 100)), bool(p["has_coach"]),
            *out_r,
        )

    adv_full_outs = [
        adv_active_preset_state, adv_active_name_state,
        adv_sport, adv_stage, adv_country, adv_ptype, adv_gender,
        adv_age, adv_events, adv_field_sz, adv_start_pct, adv_coach,
        adv_results_html, adv_takeaway_html, adv_drivers_plot,
        *adv_preset_btns.values(),
    ]
    for pkey, btn in adv_preset_btns.items():
        btn.click(fn=lambda k=pkey: _apply_adv_preset(k), inputs=[], outputs=adv_full_outs, show_progress="hidden")

    adv_reset_btn.click(fn=lambda pk: _apply_adv_preset(pk if pk in adv_preset_map else adv_pred.presets[0]["key"]), inputs=[adv_active_preset_state], outputs=adv_full_outs, show_progress="hidden")

    def _run_adv_custom(sp, sb, cc, pt, gl, age, n_ev, fs, start_pct, has_c):
        nm = f"{match_pred.get_country_label(cc)} Entry"
        return _adv_render(nm, sp, sb, cc, pt, gl, age, n_ev, fs, start_pct, has_c, actual_flag=None, active_key="")

    adv_cust_inputs = [adv_sport, adv_stage, adv_country, adv_ptype, adv_gender, adv_age, adv_events, adv_field_sz, adv_start_pct, adv_coach]
    adv_cust_outs = [adv_results_html, adv_takeaway_html, adv_drivers_plot, *adv_preset_btns.values()]
    adv_update_btn.click(fn=_run_adv_custom, inputs=adv_cust_inputs, outputs=adv_cust_outs, show_progress="hidden")
    for comp in (adv_sport, adv_stage, adv_country, adv_ptype, adv_gender, adv_coach):
        comp.change(fn=_run_adv_custom, inputs=adv_cust_inputs, outputs=adv_cust_outs, show_progress="hidden")
    for sl in (adv_age, adv_events, adv_field_sz, adv_start_pct):
        sl.release(fn=_run_adv_custom, inputs=adv_cust_inputs, outputs=adv_cust_outs, show_progress="hidden")

    # ---------- Callbacks: Match Winner (A vs B) (Task 5) ----------
    mat_preset_map = {p["key"]: p for p in match_pred.presets}

    def _mat_render(sp, na, nb, st, gen, age_a=None, ev_a=None, age_b=None, ev_b=None, active_key=""):
        ov_a = {"age": age_a, "num_events": ev_a} if (age_a is not None or ev_a is not None) else None
        ov_b = {"age": age_b, "num_events": ev_b} if (age_b is not None or ev_b is not None) else None
        res = match_pred.predict_matchup(sp, na, nb, st, gen, ov_a, ov_b)
        get_monitor().log_prediction(
            task="matchup",
            profile_summary=f"{sp}: {na} vs {nb} ({st})",
            prediction_value=res["prob_a"],
            conformal_label=f"{res['favorite_side']}:{res['tightness_label']}",
            latency_ms=res["latency_ms"],
        )
        btn_updates = [
            gr.update(elem_classes=["sp-preset-btn", "sp-preset-active"] if pk == active_key else ["sp-preset-btn"])
            for pk in mat_preset_btns
        ]
        return (
            render_match_hero_html(res),
            render_match_result_cards_html(res),
            render_match_takeaway_html(res),
            match_pred.plot_matchup_factors(res, height=255),
            *btn_updates,
            res,
        )

    def _apply_mat_preset(pkey: str):
        mp = mat_preset_map[pkey]
        hero, cards, take, fig, *rest = _mat_render(mp["sport"], mp["noc_a"], mp["noc_b"], mp["stage_tier"], mp["gender_label"], active_key=pkey)
        res = rest.pop()
        return (
            mp["sport"], mp["noc_a"], mp["noc_b"], mp["stage_tier"], mp["gender_label"],
            round(float(res["profile_a"]["age"]), 1), max(1, int(round(float(res["profile_a"]["num_events"])))),
            round(float(res["profile_b"]["age"]), 1), max(1, int(round(float(res["profile_b"]["num_events"])))),
            hero, cards, take, fig, *rest,
        )

    mat_full_outs = [
        mat_sport, mat_noc_a, mat_noc_b, mat_stage, mat_gender,
        mat_age_a, mat_ev_a, mat_age_b, mat_ev_b,
        mat_hero_html, mat_results_html, mat_takeaway_html, mat_factors_plot,
        *mat_preset_btns.values(),
    ]
    for pkey, btn in mat_preset_btns.items():
        btn.click(fn=lambda k=pkey: _apply_mat_preset(k), inputs=[], outputs=mat_full_outs, show_progress="hidden")

    def _mat_swap(sp, na, nb, st, gen):
        hero, cards, take, fig, *rest = _mat_render(sp, nb, na, st, gen, active_key="")
        res = rest.pop()
        return (
            sp, nb, na, st, gen,
            round(float(res["profile_a"]["age"]), 1), max(1, int(round(float(res["profile_a"]["num_events"])))),
            round(float(res["profile_b"]["age"]), 1), max(1, int(round(float(res["profile_b"]["num_events"])))),
            hero, cards, take, fig, *rest,
        )

    mat_swap_btn.click(fn=_mat_swap, inputs=[mat_sport, mat_noc_a, mat_noc_b, mat_stage, mat_gender], outputs=mat_full_outs, show_progress="hidden")

    def _mat_reset_defaults(sp, na, nb, st, gen):
        hero, cards, take, fig, *rest = _mat_render(sp, na, nb, st, gen, active_key="")
        res = rest.pop()
        return (
            sp, na, nb, st, gen,
            round(float(res["profile_a"]["age"]), 1), max(1, int(round(float(res["profile_a"]["num_events"])))),
            round(float(res["profile_b"]["age"]), 1), max(1, int(round(float(res["profile_b"]["num_events"])))),
            hero, cards, take, fig, *rest,
        )

    mat_reset_btn.click(fn=_mat_reset_defaults, inputs=[mat_sport, mat_noc_a, mat_noc_b, mat_stage, mat_gender], outputs=mat_full_outs, show_progress="hidden")

    def _run_mat_custom(sp, na, nb, st, gen, age_a, ev_a, age_b, ev_b):
        hero, cards, take, fig, *rest = _mat_render(sp, na, nb, st, gen, age_a, ev_a, age_b, ev_b, active_key="")
        rest.pop()
        return (hero, cards, take, fig, *rest)

    mat_cust_inputs = [mat_sport, mat_noc_a, mat_noc_b, mat_stage, mat_gender, mat_age_a, mat_ev_a, mat_age_b, mat_ev_b]
    mat_cust_outs = [mat_hero_html, mat_results_html, mat_takeaway_html, mat_factors_plot, *mat_preset_btns.values()]
    mat_update_btn.click(fn=_run_mat_custom, inputs=mat_cust_inputs, outputs=mat_cust_outs, show_progress="hidden")
    for comp in (mat_sport, mat_noc_a, mat_noc_b, mat_stage, mat_gender):
        comp.change(fn=_mat_reset_defaults, inputs=[mat_sport, mat_noc_a, mat_noc_b, mat_stage, mat_gender], outputs=mat_full_outs, show_progress="hidden")
    for sl in (mat_age_a, mat_ev_a, mat_age_b, mat_ev_b):
        sl.release(fn=_run_mat_custom, inputs=mat_cust_inputs, outputs=mat_cust_outs, show_progress="hidden")

    # ---------- Callbacks: Simple Predict ----------
    def _clean_label(cc: str) -> str:
        prof = forecaster.noc_profiles.get(cc)
        if not prof:
            return f"Custom ({cc})"
        nm = "Refugee Olympic Team" if cc == "EOR" else ("United Arab Emirates" if prof["country"] == "UA Emirates" else prof["country"])
        return f"{nm} ({cc})"

    def _apply_noc_and_scenario(cc: str, scenario: str):
        base = forecaster.noc_profiles[cc]
        base_sim = forecaster.simulate_delegation(base)
        base_exp = float(base_sim["expected_medals"])
        adj = apply_scenario_to_profile(base, scenario)
        sim = forecaster.simulate_delegation(adj)
        lbl = _clean_label(cc)
        btn_updates = [
            gr.update(elem_classes=["sp-preset-btn", "sp-preset-active"] if bcc == cc else ["sp-preset-btn"])
            for bcc in sp_preset_btns
        ]
        return (
            cc,
            cc,
            base_exp,
            int(round(adj["total_athletes"])),
            float(round(adj["female_pct"])),
            float(round(adj["avg_age"], 1)),
            int(round(adj["num_sports"])),
            int(round(adj["total_teams"])),
            float(round(adj["multi_event_pct"])),
            int(round(adj["total_coaches"])),
            int(round(adj["noc_tech_officials_count"])),
            adj["continent"],
            bool(adj["is_host_country"] > 0.5),
            render_simple_result_cards_html(lbl, sim, int(base["actual_medals"]), scenario),
            render_simple_takeaway_html(lbl, adj, sim, scenario, base_exp),
            format_human_sensitivity_chart(sim, height=255),
            *btn_updates,
        )

    sp_outputs = [
        sp_active_noc_state, sp_custom_noc, sp_base_exp_state,
        sp_ath, sp_fem, sp_age, sp_sports, sp_teams, sp_multi,
        sp_coaches, sp_off, sp_cont, sp_host,
        sp_results_html, sp_takeaway_html, sp_levers_plot,
        *sp_preset_btns.values(),
    ]

    for cc, btn in sp_preset_btns.items():
        btn.click(
            fn=lambda sc, code=cc: _apply_noc_and_scenario(code, sc),
            inputs=[sp_scenario],
            outputs=sp_outputs,
            show_progress="hidden",
        )

    sp_custom_noc.change(
        fn=lambda code, sc: _apply_noc_and_scenario(code, sc) if code in forecaster.noc_profiles else [gr.skip()] * len(sp_outputs),
        inputs=[sp_custom_noc, sp_scenario],
        outputs=sp_outputs,
        show_progress="hidden",
    )

    sp_scenario.change(
        fn=lambda sc, code: _apply_noc_and_scenario(code, sc),
        inputs=[sp_scenario, sp_active_noc_state],
        outputs=sp_outputs,
        show_progress="hidden",
    )

    sp_reset_btn.click(
        fn=lambda code: ("Actual 2024 Baseline", *_apply_noc_and_scenario(code, "Actual 2024 Baseline")),
        inputs=[sp_active_noc_state],
        outputs=[sp_scenario, *sp_outputs],
        show_progress="hidden",
    )

    def _run_custom_simple(cc, base_exp, n_ath, fem, age, n_sp, n_tm, multi, n_co, n_off, cont, host):
        inp = {
            "total_athletes": n_ath, "female_pct": fem, "avg_age": age,
            "num_sports": n_sp, "total_teams": n_tm, "multi_event_pct": multi,
            "total_coaches": n_co, "noc_tech_officials_count": n_off,
            "continent": cont, "is_host_country": host,
        }
        sim = forecaster.simulate_delegation(inp)
        get_monitor().log_prediction(
            task="delegation",
            profile_summary=f"Simple {cc} · {int(n_ath)} ath · {int(n_sp)} sports",
            prediction_value=f"{sim['expected_medals']:.1f} medals",
            conformal_label=f"[{sim['conformal_low']:.0f}–{sim['conformal_high']:.0f}]",
            latency_ms=4.5,
        )
        lbl = f"{_clean_label(cc)} (Custom)"
        return (
            render_simple_result_cards_html(lbl, sim, None, "Custom"),
            render_simple_takeaway_html(lbl, inp, sim, "Custom", base_exp),
            format_human_sensitivity_chart(sim, height=255),
        )

    sp_custom_inputs = [sp_active_noc_state, sp_base_exp_state, sp_ath, sp_fem, sp_age, sp_sports, sp_teams, sp_multi, sp_coaches, sp_off, sp_cont, sp_host]
    sp_update_btn.click(fn=_run_custom_simple, inputs=sp_custom_inputs, outputs=[sp_results_html, sp_takeaway_html, sp_levers_plot], show_progress="hidden")
    for slider in (sp_ath, sp_fem, sp_age, sp_sports, sp_teams, sp_multi, sp_coaches, sp_off):
        slider.release(fn=_run_custom_simple, inputs=sp_custom_inputs, outputs=[sp_results_html, sp_takeaway_html, sp_levers_plot], show_progress="hidden")
    sp_cont.change(fn=_run_custom_simple, inputs=sp_custom_inputs, outputs=[sp_results_html, sp_takeaway_html, sp_levers_plot], show_progress="hidden")
    sp_host.change(fn=_run_custom_simple, inputs=sp_custom_inputs, outputs=[sp_results_html, sp_takeaway_html, sp_levers_plot], show_progress="hidden")

    # ---------- Callbacks: Analyst Lab ----------
    pred_inputs = [
        in_country, in_sport, in_gender, in_age, in_height, in_events,
        in_team, in_team_cnt, in_coach_match, in_langs, in_disc, in_occ,
        in_bio_rich, in_rel, in_other, in_mig_b, in_mig_r, shap_k_radio, reveal_chk,
    ]

    def _pack_inputs(cc, sp, gen, age, ht, ev, tm, tc, cm, lng, disc, occ, br, rel, oth, mb, mr) -> dict[str, Any]:
        return {
            "country_code": cc, "primary_discipline": sp, "gender": gen, "age": float(age),
            "height_cm": None if float(ht or 0) <= 0 else float(ht), "has_height": float(ht or 0) > 0,
            "num_events": int(ev), "is_team_athlete": bool(tm), "team_count": int(tc),
            "has_coach": cm != "None", "coach_nationality_match": cm, "num_languages": int(lng),
            "num_disciplines": int(disc), "occupation_category": occ, "bio_richness_score": float(br),
            "has_sporting_relatives": bool(rel), "has_other_sports": bool(oth),
            "is_migrant_birth": mb, "is_migrant_residence": mr,
        }

    def _run_score(cc, sp, gen, age, ht, ev, tm, tc, cm, lng, disc, occ, br, rel, oth, mb, mr, top_k, reveal, actual_meta):
        u_in = _pack_inputs(cc, sp, gen, age, ht, ev, tm, tc, cm, lng, disc, occ, br, rel, oth, mb, mr)
        res = predictor.predict_athlete(u_in, include_shap=True, top_k=15)
        cf = generate_counterfactuals(predictor, u_in, res["calibrated_probability"], top_k=3)
        name = actual_meta["name"] if (actual_meta and actual_meta.get("country_code") == cc and actual_meta.get("primary_discipline") == sp) else f"Custom Profile ({cc})"
        meta_show = actual_meta if (actual_meta and actual_meta.get("country_code") == cc and actual_meta.get("primary_discipline") == sp) else None
        eid = get_monitor().log_prediction(
            task="predictor", profile_summary=f"{name} · {sp}", prediction_value=res["calibrated_probability"],
            conformal_label=res["conformal"]["label"], latency_ms=res["latency_ms"], features=res["input_row"],
            model_version="ensemble_v2", train_feature_stats=predictor.train_feature_stats,
        )
        return (
            _render_verdict_html(res, name, u_in, meta_show, bool(reveal)),
            predictor.build_local_shap_figure(res, top_k=int(top_k)),
            _render_counterfactual_cards_html(cf),
            eid, cf["levers"],
            f'<span style="font-size:11px;color:#0F766E;">Logged #{html.escape(eid)}</span>',
        )

    def _load_real_and_score(code: str, top_k: int, reveal: bool):
        if not code:
            return [gr.skip()] * 24
        u_in, actual_meta = predictor.extract_athlete_inputs(str(code), athletes_df)
        res = predictor.predict_athlete(u_in, include_shap=True, top_k=15)
        cf = generate_counterfactuals(predictor, u_in, res["calibrated_probability"], top_k=3)
        eid = get_monitor().log_prediction(
            task="predictor", profile_summary=f"{actual_meta['name']} ({actual_meta['country_code']})",
            prediction_value=res["calibrated_probability"], conformal_label=res["conformal"]["label"],
            latency_ms=res["latency_ms"], features=res["input_row"], model_version="ensemble_v2",
            train_feature_stats=predictor.train_feature_stats,
        )
        mb_s = u_in["is_migrant_birth"] if u_in["is_migrant_birth"] in ("Yes", "No", "Unknown") else ("Yes" if u_in["is_migrant_birth"] else "No")
        mr_s = u_in["is_migrant_residence"] if u_in["is_migrant_residence"] in ("Yes", "No", "Unknown") else ("Yes" if u_in["is_migrant_residence"] else "No")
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
            f'<span style="font-size:11px;color:#0F766E;">Logged #{html.escape(eid)}</span>',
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
        preset_btns[preset["key"]].click(
            fn=lambda k, r, c=preset["code"]: (c, *_load_real_and_score(c, k, r)),
            inputs=[shap_k_radio, reveal_chk],
            outputs=[real_picker, *load_outputs],
        )

    def _make_apply_lever(idx: int):
        def _apply(levers, cc, sp, gen, age, ht, ev, tm, tc, cm, lng, disc, occ, br, rel, oth, mb, mr, top_k, reveal, actual_meta):
            if not levers or idx >= len(levers):
                return [gr.skip()] * 13
            patch = levers[idx].get("patch", {})
            u_in = _pack_inputs(cc, sp, gen, age, ht, ev, tm, tc, cm, lng, disc, occ, br, rel, oth, mb, mr)
            for k, v in patch.items():
                u_in[k] = v
            res = predictor.predict_athlete(u_in, include_shap=True, top_k=15)
            cf = generate_counterfactuals(predictor, u_in, res["calibrated_probability"], top_k=3)
            eid = get_monitor().log_prediction(
                task="predictor", profile_summary=f"[Lever {idx+1}] {u_in['country_code']} · {u_in['primary_discipline']}",
                prediction_value=res["calibrated_probability"], conformal_label=res["conformal"]["label"],
                latency_ms=res["latency_ms"], features=res["input_row"], model_version="ensemble_v2",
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
                f'<span style="font-size:11px;color:#0F766E;">Applied lever &amp; logged #{html.escape(eid)}</span>',
            )
        return _apply

    for i, btn in enumerate((apply_cf_1, apply_cf_2, apply_cf_3)):
        btn.click(
            fn=_make_apply_lever(i),
            inputs=[last_cf_levers_state, *pred_inputs, last_actual_state],
            outputs=[in_age, in_events, in_team, in_team_cnt, in_coach_match, in_disc, in_bio_rich, *score_outputs],
        )

    def _send_fb(eid: str, note: str, rating: str) -> str:
        info = get_monitor().log_feedback(eid or "current", rating=rating, note=note)
        return f'<span class="status-pill-ok">Saved (#{info["total_feedback"]} &middot; {info["approval_rate"]:.0f}% agree)</span>'

    fb_up.click(fn=lambda e, n: _send_fb(e, n, "accurate"), inputs=[last_event_id_state, fb_note], outputs=[fb_status])
    fb_down.click(fn=lambda e, n: _send_fb(e, n, "off"), inputs=[last_event_id_state, fb_note], outputs=[fb_status])

    def _run_duel(code_a: str, code_b: str):
        ua, ma = predictor.extract_athlete_inputs(str(code_a), athletes_df)
        ub, mb = predictor.extract_athlete_inputs(str(code_b), athletes_df)
        duel = predictor.predict_duel(ua, ub, f"{ma['name']} ({ma['country_code']})", f"{mb['name']} ({mb['country_code']})", top_k=10)
        return _render_duel_banner_html(duel), duel["duel_shap_fig"], _render_duel_table_html(duel)

    duel_btn.click(fn=_run_duel, inputs=[duel_a, duel_b], outputs=[duel_banner_html, duel_plot, duel_table_html])
    for dbtn, ca, cb in ((duel_p1, "1545688", "1959861"), (duel_p2, "1909294", "1569203"), (duel_p3, "1540353", "1956398")):
        dbtn.click(fn=lambda a=ca, b=cb: (a, b, *_run_duel(a, b)), inputs=[], outputs=[duel_a, duel_b, duel_banner_html, duel_plot, duel_table_html])

    def _run_twin(age, ht, gen, tm, ev, lng, mode):
        prof = {"age": float(age), "height_cm": None if float(ht or 0) <= 0 else float(ht), "gender": gen, "is_team_athlete": bool(tm), "num_events": int(ev), "num_languages": int(lng)}
        m = matcher.find_twins(prof, top_k=5)
        return (
            matcher.plot_sport_atlas_plotly(view_mode=mode, user_xy=m["user_pca_xy"], highlight_sport=m["highlight_sport"]),
            _render_twins_html(m), matcher.plot_twin_radar_plotly(m), _render_twin_bio_html(m),
        )

    tw_btn.click(fn=_run_twin, inputs=[tw_age, tw_height, tw_gender, tw_team, tw_events, tw_langs, atlas_mode], outputs=[atlas_plot, tw_list_html, tw_radar_plot, tw_bio_html])
    atlas_mode.change(fn=_run_twin, inputs=[tw_age, tw_height, tw_gender, tw_team, tw_events, tw_langs, atlas_mode], outputs=[atlas_plot, tw_list_html, tw_radar_plot, tw_bio_html], show_progress="hidden")

    dl_scope.change(fn=lambda s: forecaster.plot_overperformance_scatter(scope=s), inputs=[dl_scope], outputs=[dl_scatter_plot], show_progress="hidden")
    dl_rank_mode.change(fn=lambda m: _render_overperf_table_html(forecaster.get_overperformance_table(m)), inputs=[dl_rank_mode], outputs=[dl_table_html], show_progress="hidden")

    return {"results_html": sp_results_html, "mode_radio": mode_radio}
