"""Tab 3 Athletes, Parity & Profiles — Sleek Dossier + A/B Compare, Distributions, Parity & Sorted Lift."""

import html
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.analytics.filters import ALL_AGE_GROUPS, CONTINENT_COLORS, PARIS_PALETTE
from src.ml.features import (
    BIO_RICHNESS_FIELDS,
    OCCUPATION_CATEGORIES,
    categorize_occupation,
)
from src.ui.chart_theme import (
    PLOTLY_FONT_FAMILY,
    apply_editorial_layout,
    make_empty_figure,
)

_FONT_FAMILY = PLOTLY_FONT_FAMILY


def _empty_figure(
    headline: str,
    height: int | None = 320,
    message: str = "No data matches current filters",
) -> go.Figure:
    return make_empty_figure(headline, height=height, message=message)


def _clean_text(val: Any) -> str:
    if val is None or pd.isna(val):
        return ""
    s = str(val).strip()
    if s.lower() in ("nan", "<na>", "none", "nat"):
        return ""
    return s


def _active_medallist_mask(filtered: dict[str, Any]) -> pd.Series:
    ath = filtered["athletes"]
    if ath.empty:
        return pd.Series(dtype=bool, index=ath.index)
    af = filtered["active_filters"]
    if (
        af.get("is_medal_filtered")
        or af.get("is_sport_filtered")
        or af.get("is_format_filtered")
        or af.get("is_gender_filtered")
        or af.get("is_age_filtered")
    ):
        am = filtered["athlete_medals"]
        medal_codes = set(am["athlete_code"].astype(str).unique()) if not am.empty else set()
        return ath["code"].astype(str).isin(medal_codes)
    return ath["is_medallist"].fillna(False).astype(bool)


def _short_sport(name: str, max_len: int = 20) -> str:
    s = (
        str(name)
        .replace("Artistic Gymnastics", "Art. Gymn.")
        .replace("Rhythmic Gymnastics", "Rhy. Gymn.")
        .replace("Trampoline Gymnastics", "Trampoline")
        .replace("Artistic Swimming", "Art. Swim.")
        .replace("Marathon Swimming", "Mar. Swim.")
        .replace("Cycling Mountain Bike", "MTB Cycling")
        .replace("Cycling BMX Racing", "BMX Racing")
        .replace("Cycling BMX Freestyle", "BMX Free.")
        .replace("Modern Pentathlon", "Mod. Pent.")
    )
    return s if len(s) <= max_len else s[: max_len - 1].rstrip() + "…"


def compute_athletes_kpis(filtered: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute 5 crisp KPI cards for Athletes, Parity & Profiles."""
    ath = filtered["athletes"]
    co = filtered["coaches"]
    to = filtered["technical_officials"]

    n_ath = int(len(ath))
    if n_ath > 0:
        fem_pct = float((ath["gender"] == "Female").mean() * 100.0)
        med_age = ath["age"].median()
        age_txt = f"Median {med_age:.1f} yrs" if pd.notna(med_age) else "Age N/A"
        ath_sub = f"{fem_pct:.1f}% female · {age_txt}"
        ath_chip, ath_tone = f"{fem_pct:.1f}% F", "teal"
    else:
        ath_sub = "No matching athletes"
        ath_chip, ath_tone = "—", "neutral"

    n_co, n_to = int(len(co)), int(len(to))
    co_str = f"{float((co['gender'] == 'Female').mean() * 100.0):.1f}%" if n_co > 0 else "—"
    to_str = f"{float((to['gender'] == 'Female').mean() * 100.0):.1f}%" if n_to > 0 else "—"
    parity_val = f"{co_str} / {to_str}"
    parity_sub = f"Coaches ({n_co:,}) vs Officials ({n_to:,})"
    parity_chip, parity_tone = f"{n_co + n_to:,} staff", "neutral"

    if n_ath > 0 and ath["age"].notna().any():
        min_age = float(ath["age"].min())
        max_age = float(ath["age"].max())
        age_ext = int(ath["is_age_extreme"].fillna(False).astype(bool).sum())
        span_val = f"{min_age:.0f}–{max_age:.0f} yrs"
        span_sub = f"{age_ext:,} statistical outliers (|z| ≥ 2.5)"
        span_chip, span_tone = f"{age_ext:,} outliers", "alert" if age_ext > 0 else "neutral"
    else:
        span_val = "—"
        span_sub = "No age observations"
        span_chip, span_tone = "—", "neutral"

    if n_ath > 0:
        h_valid = ath["height_cm"].dropna()
        n_h = int(len(h_valid))
        h_cov = n_h / n_ath * 100.0
        med_h_txt = f"Median {float(h_valid.median()):.0f} cm" if n_h > 0 else "No values"
        h_val = f"{h_cov:.1f}%"
        h_sub = f"{n_h:,} reported · {med_h_txt}"
        h_chip, h_tone = f"{n_h:,} valid", "teal" if h_cov >= 70 else "neutral"
    else:
        h_cov = 0.0
        h_val = "—"
        h_sub = "No matching athletes"
        h_chip, h_tone = "—", "neutral"

    if n_ath > 0:
        is_med = _active_medallist_mask(filtered)
        med_df = ath[is_med]
        non_df = ath[~is_med]
        if not med_df.empty and not non_df.empty:
            med_team_pct = float(med_df["is_team_athlete"].fillna(False).astype(bool).mean() * 100.0)
            non_team_pct = float(non_df["is_team_athlete"].fillna(False).astype(bool).mean() * 100.0)
            med_ev = float(med_df["num_events"].fillna(0).mean())
            non_ev = float(non_df["num_events"].fillna(0).mean())
            diff_pp = med_team_pct - non_team_pct
            lift_val = f"{med_team_pct:.0f}% Team"
            lift_sub = f"vs {non_team_pct:.0f}% non-med · {med_ev:.1f} vs {non_ev:.1f} events"
            lift_chip, lift_tone = f"{diff_pp:+.0f}pp", "gold" if diff_pp > 0 else "neutral"
        elif not med_df.empty:
            med_team_pct = float(med_df["is_team_athlete"].fillna(False).astype(bool).mean() * 100.0)
            lift_val = f"{med_team_pct:.0f}% Team"
            lift_sub = f"{len(med_df):,} medallists"
            lift_chip, lift_tone = f"{len(med_df):,} med", "gold"
        else:
            lift_val = "—"
            lift_sub = "No medallists"
            lift_chip, lift_tone = "—", "neutral"
    else:
        lift_val = "—"
        lift_sub = "No matching athletes"
        lift_chip, lift_tone = "—", "neutral"

    return [
        {"key": "athletes", "title": "Athletes", "value": n_ath, "value_fmt": f"{n_ath:,}", "subtitle": ath_sub, "chip": ath_chip, "chip_tone": ath_tone},
        {"key": "countries", "title": "Staff Parity (Female %)", "value": n_co + n_to, "value_fmt": parity_val, "subtitle": parity_sub, "chip": parity_chip, "chip_tone": parity_tone},
        {"key": "medals", "title": "Age Span", "value": n_ath, "value_fmt": span_val, "subtitle": span_sub, "chip": span_chip, "chip_tone": span_tone},
        {"key": "sports", "title": "Height Coverage", "value": h_cov, "value_fmt": h_val, "subtitle": h_sub, "chip": h_chip, "chip_tone": h_tone},
        {"key": "events", "title": "Medallist Team Lift", "value": n_ath, "value_fmt": lift_val, "subtitle": lift_sub, "chip": lift_chip, "chip_tone": lift_tone},
    ]


def get_athlete_choices(
    filtered: dict[str, Any],
    search_query: str = "",
    limit: int = 200,
) -> list[tuple[str, str]]:
    """Build searchable dropdown choices (label, athlete_code) sorted by medals."""
    ath = filtered["athletes"]
    if ath.empty:
        return []

    work = ath
    q = (search_query or "").strip().lower()
    if q:
        hay = (
            work["name"].fillna("").astype(str)
            + " "
            + work["name_tv"].fillna("").astype(str)
            + " "
            + work["country"].fillna("").astype(str)
            + " "
            + work["country_code"].fillna("").astype(str)
            + " "
            + work["primary_discipline"].fillna("").astype(str)
        ).str.lower()
        work = work[hay.str.contains(q, regex=False)]

    if work.empty:
        return []

    sorted_df = work.sort_values(
        by=["total_medals", "gold_count", "silver_count", "name"],
        ascending=[False, False, False, True],
    ).head(limit)

    choices: list[tuple[str, str]] = []
    for row in sorted_df.itertuples(index=False):
        name = _clean_text(row.name_tv) or _clean_text(row.name) or str(row.code)
        noc = _clean_text(row.country_code)
        tm = int(row.total_medals) if pd.notna(row.total_medals) else 0
        star = f" ★{tm}" if tm > 0 else ""
        label = f"{name} ({noc}){star}"
        choices.append((label, str(row.code)))
    return choices


def _initials_from_name(name: str) -> str:
    tokens = [t for t in name.replace("-", " ").split() if t and t[0].isalpha()]
    if not tokens:
        return "OA"
    if len(tokens) == 1:
        return tokens[0][:2].upper()
    return (tokens[0][0] + tokens[-1][0]).upper()


def _medal_pill_summary(r: pd.Series) -> str:
    g = int(r.get("gold_count", 0) or 0)
    s = int(r.get("silver_count", 0) or 0)
    b = int(r.get("bronze_count", 0) or 0)
    tot_m = int(r.get("total_medals", 0) or 0)
    if tot_m > 0:
        parts = []
        if g > 0:
            parts.append(f'<span class="m-pill m-g">{g}G</span>')
        if s > 0:
            parts.append(f'<span class="m-pill m-s">{s}S</span>')
        if b > 0:
            parts.append(f'<span class="m-pill m-b">{b}B</span>')
        return f'<div class="ath-medals">{"".join(parts)}</div>'
    best_rank = r.get("best_rank")
    if pd.notna(best_rank):
        return f'<div class="ath-rank-badge">Best #{int(best_rank)}</div>'
    return '<span class="cell-muted">—</span>'


def _extract_dossier_summary(r: pd.Series) -> dict[str, Any]:
    name = _clean_text(r.get("name_tv")) or _clean_text(r.get("name")) or "Unknown Athlete"
    noc = _clean_text(r.get("country_code"))
    country = _clean_text(r.get("country"))
    sport = _clean_text(r.get("primary_discipline"))
    gender = _clean_text(r.get("gender"))
    age_val = r.get("age")
    age_txt = f"{float(age_val):.1f} yrs" if pd.notna(age_val) else "—"
    h_val = r.get("height_cm")
    h_txt = f"{float(h_val):.0f} cm" if pd.notna(h_val) else "Not reported"
    events_raw = _clean_text(r.get("events"))
    ev_list = [e.strip() for e in events_raw.split(" | ") if e.strip()] if events_raw else []
    coach_txt = _clean_text(r.get("coach")) or "—"
    origin = _clean_text(r.get("birth_country")) or country or "—"
    return {
        "name": name,
        "noc": noc,
        "country": country,
        "sport": sport,
        "gender": gender,
        "age_txt": age_txt,
        "h_txt": h_txt,
        "events_count": len(ev_list),
        "events_list": ev_list,
        "coach": coach_txt,
        "origin": origin,
        "is_team": bool(r.get("is_team_athlete", False)) if pd.notna(r.get("is_team_athlete")) else False,
        "is_migrant": bool(r.get("is_migrant_birth", False)) if pd.notna(r.get("is_migrant_birth")) else False,
    }


def render_athlete_profile_card_html(
    filtered: dict[str, Any],
    athlete_code: str | None = None,
    compare_code: str | None = None,
) -> str:
    """Render sleek dossier-style Athlete Profile Card with optional A-vs-B comparison."""
    ath = filtered["athletes"]
    if ath.empty:
        return '<div class="table-empty">No athletes match the current filter selection.</div>'

    row_df = pd.DataFrame()
    if athlete_code:
        row_df = ath[ath["code"].astype(str) == str(athlete_code)]
    if row_df.empty:
        row_df = ath.sort_values(
            by=["total_medals", "gold_count", "silver_count", "name"],
            ascending=[False, False, False, True],
        ).head(1)
    r = row_df.iloc[0]

    # Optional Athlete A vs B side-by-side comparison mode
    if compare_code and str(compare_code) != "NONE" and str(compare_code) != str(r.get("code")):
        comp_df = ath[ath["code"].astype(str) == str(compare_code)]
        if not comp_df.empty:
            rb = comp_df.iloc[0]
            a = _extract_dossier_summary(r)
            b = _extract_dossier_summary(rb)
            compare_rows = [
                ("Country", f"{a['country']} ({a['noc']})", f"{b['country']} ({b['noc']})"),
                ("Sport", a["sport"], b["sport"]),
                ("Age", a["age_txt"], b["age_txt"]),
                ("Height", a["h_txt"], b["h_txt"]),
                ("Events Entered", str(a["events_count"]), str(b["events_count"])),
                ("Team / Relay", "Yes" if a["is_team"] else "Individual", "Yes" if b["is_team"] else "Individual"),
                ("Birth Country", a["origin"], b["origin"]),
            ]
            tr_html = "".join(
                f"<tr><td class='cell-muted'>{html.escape(lbl)}</td>"
                f"<td style='font-weight:600;color:#0F766E;'>{html.escape(va)}</td>"
                f"<td style='font-weight:600;color:#92400E;'>{html.escape(vb)}</td></tr>"
                for lbl, va, vb in compare_rows
            )
            return (
                '<div class="ath-dossier">'
                '<div class="exec-table-scroll" style="max-height:320px;">'
                '<table class="exec-table">'
                f'<thead><tr><th>Metric</th><th style="color:#0F766E;">{html.escape(a["name"])}</th>'
                f'<th style="color:#92400E;">{html.escape(b["name"])}</th></tr></thead>'
                '<tbody>'
                f"<tr><td class='cell-muted'>Paris 2024 Medals</td><td>{_medal_pill_summary(r)}</td><td>{_medal_pill_summary(rb)}</td></tr>"
                f"{tr_html}"
                "</tbody></table></div></div>"
            )

    info = _extract_dossier_summary(r)
    continent = _clean_text(r.get("continent"))
    avatar_bg = CONTINENT_COLORS.get(continent, PARIS_PALETTE["teal"])
    initials = html.escape(_initials_from_name(info["name"]))
    sub_line = " · ".join(p for p in [f"{info['country']} ({info['noc']})" if info["noc"] else info["country"], info["sport"], info["gender"], info["age_txt"]] if p and p != "—")

    pills: list[str] = []
    if bool(r.get("is_age_extreme", False)) if pd.notna(r.get("is_age_extreme")) else False:
        az = r.get("age_zscore_in_sport")
        pills.append(f'<span class="ath-pill ath-pill-warn">Age Outlier ({float(az):+.1f}&sigma;)</span>' if pd.notna(az) else '<span class="ath-pill ath-pill-warn">Age Outlier</span>')
    if bool(r.get("is_height_extreme", False)) if pd.notna(r.get("is_height_extreme")) else False:
        hz = r.get("height_zscore_in_sport")
        pills.append(f'<span class="ath-pill ath-pill-warn">Height Outlier ({float(hz):+.1f}&sigma;)</span>' if pd.notna(hz) else '<span class="ath-pill ath-pill-warn">Height Outlier</span>')
    if info["is_migrant"]:
        pills.append('<span class="ath-pill ath-pill-teal">Foreign-Born</span>')
    if info["is_team"]:
        pills.append('<span class="ath-pill ath-pill-slate">Team &amp; Relay</span>')

    # Clean event pills (max 3 + overflow badge)
    for ev in info["events_list"][:3]:
        pills.append(f'<span class="ath-pill ath-pill-slate" title="{html.escape(ev)}">{html.escape(ev)}</span>')
    if len(info["events_list"]) > 3:
        extra_titles = ", ".join(info["events_list"][3:])
        pills.append(f'<span class="ath-pill ath-pill-slate" title="{html.escape(extra_titles)}">+{len(info["events_list"]) - 3} more</span>')
    pills_html = f'<div class="ath-pills">{"".join(pills)}</div>' if pills else ""

    # Clean 4-tile highlight strip (sleek, unclipped, no database dump!)
    coach_short = info["coach"].split("(")[0].strip() if info["coach"] != "—" else "Not listed"
    stat_tiles = [
        ("Height", info["h_txt"]),
        ("Events Entered", str(info["events_count"]) if info["events_count"] else "—"),
        ("Head Coach", coach_short),
        ("Birth Country", info["origin"]),
    ]
    tiles_html = "".join(
        f'<div class="ath-stat-tile">'
        f'<div class="ath-stat-lbl">{html.escape(k)}</div>'
        f'<div class="ath-stat-val">{html.escape(v)}</div>'
        f"</div>"
        for k, v in stat_tiles
    )

    bio_html = ""
    for col, lbl in (("philosophy", "Quote"), ("reason", "Path to Sport"), ("hobbies", "Off the Field"), ("hero", "Role Model")):
        txt = _clean_text(r.get(col))
        if txt:
            if len(txt) > 200:
                txt = txt[:197].rstrip() + "…"
            bio_html = f'<div class="ath-bio"><span class="ath-bio-lbl">{lbl}:</span> {html.escape(txt)}</div>'
            break

    return (
        '<div class="ath-dossier">'
        '<div class="ath-dossier-hero">'
        f'<div class="ath-avatar" style="background:{avatar_bg};">{initials}</div>'
        '<div class="ath-id">'
        f'<div class="ath-name">{html.escape(info["name"])}</div>'
        f'<div class="ath-sub">{html.escape(sub_line)}</div>'
        "</div>"
        f"{_medal_pill_summary(r)}"
        "</div>"
        f'<div class="ath-stat-strip">{tiles_html}</div>'
        f"{pills_html}"
        f"{bio_html}"
        "</div>"
    )


def plot_age_height_distribution(
    filtered: dict[str, Any],
    mode: str = "age_box",
    height: int | None = 360,
) -> go.Figure:
    """Sport-level Age (Box/Violin) or Height (cm) distributions with clear IQR/median labels."""
    ath = filtered["athletes"]
    mode = mode if mode in ("age_box", "age_violin", "height_box") else "age_box"
    if ath.empty:
        return _empty_figure("Height (cm) by Sport" if mode == "height_box" else "Age by Sport", height=height)

    if mode == "height_box":
        valid = ath[ath["height_cm"].notna()].copy()
        cov = (len(valid) / len(ath) * 100.0) if len(ath) > 0 else 0.0
        if valid.empty:
            return _empty_figure("Height (cm) by Sport", height=height, message="No height records in selection")
        counts = valid["primary_discipline"].value_counts()
        top_sports = counts.head(10).index.tolist()
        sub = valid[valid["primary_discipline"].isin(top_sports)].copy()
        order = sub.groupby("primary_discipline")["height_cm"].median().sort_values(ascending=True).index.tolist()
        global_med = float(valid["height_cm"].median())
        q1 = float(valid["height_cm"].quantile(0.25))
        q3 = float(valid["height_cm"].quantile(0.75))

        fig = go.Figure()
        for sp in order:
            vals = sub.loc[sub["primary_discipline"] == sp, "height_cm"]
            fig.add_trace(
                go.Box(
                    x=vals,
                    name=_short_sport(sp),
                    orientation="h",
                    boxpoints="outliers",
                    marker=dict(color=PARIS_PALETTE["navy"], size=3.5),
                    line=dict(width=1.25),
                    fillcolor="rgba(15, 23, 42, 0.14)",
                    showlegend=False,
                    hovertemplate=f"<b>{sp}</b> (n={len(vals):,})<br>Height: %{{x:.0f}} cm<extra></extra>",
                )
            )
        fig.add_vline(
            x=global_med,
            line_width=1.2,
            line_dash="dot",
            line_color="#64748B",
            annotation_text=f"Median {global_med:.0f} cm",
            annotation_position="top",
            annotation_font=dict(size=9.5, color="#334155"),
        )
        fig.add_annotation(
            text=f"IQR: {q1:.0f}–{q3:.0f} cm · {cov:.0f}% reported",
            x=0.99, y=0.02, xref="paper", yref="paper", showarrow=False,
            xanchor="right", yanchor="bottom",
            bgcolor="rgba(255,255,255,0.88)", borderpad=3,
            font=dict(size=9.5, color="#475569"),
        )
        apply_editorial_layout(
            fig,
            height=height,
            margin=dict(l=8, r=18, t=30, b=30),
            xaxis=dict(
                title=dict(text="Height (cm)", font=dict(size=10.5, color="#64748B")),
                gridcolor="#EDF2F7", zeroline=False, ticksuffix=" cm",
                tickfont=dict(size=10, color="#64748B"),
            ),
            yaxis=dict(showgrid=False, categoryorder="array", categoryarray=[_short_sport(s) for s in order], tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
        )
        return fig

    # Age Box or Violin
    valid = ath[ath["age"].notna()].copy()
    if valid.empty:
        return _empty_figure("Age by Sport", height=height, message="No age records in selection")

    counts = valid["primary_discipline"].value_counts()
    big_sports = counts[counts >= 30]
    if len(big_sports) >= 10:
        med_all = valid[valid["primary_discipline"].isin(big_sports.index)].groupby("primary_discipline")["age"].median().sort_values()
        top_sports = list(dict.fromkeys(list(med_all.head(5).index) + list(med_all.tail(5).index)))
    else:
        top_sports = counts.head(10).index.tolist()

    sub = valid[valid["primary_discipline"].isin(top_sports)].copy()
    order = sub.groupby("primary_discipline")["age"].median().sort_values(ascending=True).index.tolist()
    global_med = float(valid["age"].median())
    q1 = float(valid["age"].quantile(0.25))
    q3 = float(valid["age"].quantile(0.75))

    fig = go.Figure()
    for sp in order:
        vals = sub.loc[sub["primary_discipline"] == sp, "age"]
        label = _short_sport(sp)
        if mode == "age_violin" and len(vals) >= 4:
            fig.add_trace(
                go.Violin(
                    x=vals, name=label, orientation="h", side="both",
                    box_visible=True, meanline_visible=True, points=False,
                    line=dict(color=PARIS_PALETTE["teal"], width=1.15),
                    fillcolor="rgba(15, 118, 110, 0.22)", showlegend=False,
                    hovertemplate=f"<b>{sp}</b> (n={len(vals):,})<br>Age: %{{x:.1f}} yrs<extra></extra>",
                )
            )
        else:
            fig.add_trace(
                go.Box(
                    x=vals, name=label, orientation="h", boxmean=False, boxpoints="outliers",
                    marker=dict(color=PARIS_PALETTE["teal"], size=3.5),
                    line=dict(width=1.25), fillcolor="rgba(15, 118, 110, 0.20)", showlegend=False,
                    hovertemplate=f"<b>{sp}</b> (n={len(vals):,})<br>Age: %{{x:.1f}} yrs<extra></extra>",
                )
            )

    fig.add_vline(
        x=global_med,
        line_width=1.2,
        line_dash="dot",
        line_color="#64748B",
        annotation_text=f"Median {global_med:.1f} yrs",
        annotation_position="top",
        annotation_font=dict(size=9.5, color="#334155"),
    )
    fig.add_annotation(
        text=f"Overall IQR: {q1:.1f}–{q3:.1f} yrs",
        x=0.99, y=0.02, xref="paper", yref="paper", showarrow=False,
        xanchor="right", yanchor="bottom",
        bgcolor="rgba(255,255,255,0.88)", borderpad=3,
        font=dict(size=9.5, color="#475569"),
    )
    apply_editorial_layout(
        fig,
        height=height,
        margin=dict(l=8, r=18, t=30, b=30),
        xaxis=dict(
            title=dict(text="Age (years)", font=dict(size=10.5, color="#64748B")),
            gridcolor="#EDF2F7", zeroline=False, ticksuffix="y",
            tickfont=dict(size=10, color="#64748B"),
        ),
        yaxis=dict(showgrid=False, categoryorder="array", categoryarray=[_short_sport(s) for s in order], tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
    )
    return fig


def plot_gender_parity_audit(
    filtered: dict[str, Any],
    mode: str = "roles",
    height: int | None = 340,
) -> go.Figure:
    """Gender parity across Athletes vs Coaches vs Officials, or widest sport gaps (0–100%)."""
    mode = "by_sport" if mode == "by_sport" else "roles"

    if mode == "by_sport":
        ath = filtered["athletes"]
        if ath.empty:
            return _empty_figure("Widest Gender Gaps by Sport", height=height)
        grp = ath.groupby("primary_discipline", as_index=False).agg(
            total=("code", "size"),
            female=("gender", lambda s: int((s == "Female").sum())),
        )
        big = grp[grp["total"] >= 15]
        if len(big) >= 6:
            grp = big
        grp["fem_pct"] = grp["female"] / grp["total"] * 100.0
        grp["gap"] = (grp["fem_pct"] - 50.0).abs()
        top = grp.sort_values(["gap", "total"], ascending=[False, False]).head(8).sort_values("fem_pct", ascending=True)
        if top.empty:
            return _empty_figure("Widest Gender Gaps by Sport", height=height)

        y_labels = [_short_sport(sp) for sp in top["primary_discipline"]]
        colors = [PARIS_PALETTE["teal"] if pct >= 50 else "#64748B" for pct in top["fem_pct"]]
        pct_vals = top["fem_pct"].round(1).tolist()
        t_pos = ["inside" if p >= 18.0 else "outside" for p in pct_vals]
        t_colors = ["#FFFFFF" if p >= 18.0 else "#0F172A" for p in pct_vals]
        fig = go.Figure(
            go.Bar(
                y=y_labels,
                x=pct_vals,
                orientation="h",
                marker=dict(color=colors, line=dict(color="#FFFFFF", width=0.5)),
                text=[f"{p:.0f}%" for p in pct_vals],
                textposition=t_pos,
                insidetextanchor="end",
                cliponaxis=False,
                textfont=dict(size=9.5, color=t_colors),
                customdata=list(zip(top["primary_discipline"], top["female"], top["total"])),
                hovertemplate="<b>%{customdata[0]}</b><br>Female: %{x:.1f}% (%{customdata[1]:,} of %{customdata[2]:,})<extra></extra>",
            )
        )
        fig.add_vline(
            x=50, layer="below", line_width=1.2, line_dash="dot", line_color="#B91C1C",
            annotation_text="50% Parity", annotation_position="top", annotation_font=dict(size=9.5, color="#B91C1C"),
        )
        apply_editorial_layout(
            fig,
            height=height,
            margin=dict(l=8, r=24, t=28, b=30),
            xaxis=dict(
                title=dict(text="Female Share (%)", font=dict(size=10.5, color="#64748B")),
                range=[0, 108],
                tickvals=[0, 20, 40, 60, 80, 100],
                ticktext=["0%", "20%", "40%", "60%", "80%", "100%"],
                gridcolor="#EDF2F7", zeroline=False, tickfont=dict(size=10, color="#64748B"),
            ),
            yaxis=dict(showgrid=False, categoryorder="array", categoryarray=y_labels, tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
        )
        return fig

    roles = [
        ("Coaches", filtered["coaches"]),
        ("Tech. Officials", filtered["technical_officials"]),
        ("Athletes", filtered["athletes"]),
    ]
    labels, fem_pcts, male_pcts, fem_cnts, male_cnts, totals = [], [], [], [], [], []
    for role_name, df in roles:
        if df is None or df.empty:
            continue
        f_cnt = int((df["gender"] == "Female").sum())
        m_cnt = int((df["gender"] == "Male").sum())
        tot = f_cnt + m_cnt
        if tot == 0:
            continue
        labels.append(role_name)
        fem_cnts.append(f_cnt)
        male_cnts.append(m_cnt)
        totals.append(tot)
        fem_pcts.append(round(f_cnt / tot * 100.0, 1))
        male_pcts.append(round(m_cnt / tot * 100.0, 1))

    if not labels:
        return _empty_figure("Gender Parity — Athletes vs. Staff", height=height)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Female", y=labels, x=fem_pcts, orientation="h",
            marker=dict(color=PARIS_PALETTE["teal"], line=dict(color="#FFFFFF", width=0.6)),
            text=[f"<b>{p:.1f}%</b>" for p in fem_pcts],
            textposition="inside", insidetextanchor="middle",
            textfont=dict(size=10.5, color="#FFFFFF"),
            customdata=list(zip(fem_cnts, totals)),
            hovertemplate="<b>%{y}</b> — Female<br>%{x:.1f}% (%{customdata[0]:,} of %{customdata[1]:,})<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Male", y=labels, x=male_pcts, orientation="h",
            marker=dict(color="#CBD5E1", line=dict(color="#FFFFFF", width=0.6)),
            text=[f"{p:.1f}%" for p in male_pcts],
            textposition="inside", insidetextanchor="middle",
            textfont=dict(size=10.5, color="#0F172A"),
            customdata=list(zip(male_cnts, totals)),
            hovertemplate="<b>%{y}</b> — Male<br>%{x:.1f}% (%{customdata[0]:,} of %{customdata[1]:,})<extra></extra>",
        )
    )
    fig.add_vline(
        x=50, layer="below", line_width=1.3, line_dash="dot", line_color="#B91C1C",
        annotation_text="50% Parity", annotation_position="top", annotation_font=dict(size=9.5, color="#B91C1C"),
    )
    apply_editorial_layout(
        fig,
        height=height,
        show_top_legend=True,
        barmode="stack",
        bargap=0.34,
        margin=dict(l=10, r=16, t=40, b=30),
        xaxis=dict(
            range=[0, 100],
            tickvals=[0, 20, 40, 60, 80, 100],
            ticktext=["0%", "20%", "40%", "60%", "80%", "100%"],
            gridcolor="#EDF2F7", zeroline=False, tickfont=dict(size=10, color="#64748B"),
        ),
        yaxis=dict(showgrid=False, categoryorder="array", categoryarray=labels, tickfont=dict(size=11, color="#0F172A"), automargin=True),
    )
    return fig


def plot_medallist_drivers(
    filtered: dict[str, Any],
    mode: str = "lift",
    height: int | None = 340,
) -> go.Figure:
    """Strictly sorted Medallist vs Non-Medallist feature lift (%) or Medal Rate by Age Group."""
    ath = filtered["athletes"]
    mode = "age_curve" if mode == "age_curve" else "lift"
    if ath.empty:
        return _empty_figure("Medal Rate by Age Group (%)" if mode == "age_curve" else "Medallist Lift vs. Non-Med. (%)", height=height)

    is_med = _active_medallist_mask(filtered)
    if mode == "age_curve":
        work = ath.assign(_is_med=is_med)
        grp = work.groupby("age_group", as_index=False).agg(athletes=("code", "size"), medallists=("_is_med", "sum"))
        grp["age_group"] = grp["age_group"].astype(str)
        order = [g for g in ALL_AGE_GROUPS if g in set(grp["age_group"])]
        if not order:
            return _empty_figure("Medal Rate by Age Group (%)", height=height)
        grp = grp.set_index("age_group").reindex(order).reset_index()
        grp["rate"] = (grp["medallists"] / grp["athletes"].replace(0, np.nan) * 100.0).fillna(0.0)

        fig = go.Figure(
            go.Bar(
                x=grp["age_group"], y=grp["rate"].round(1),
                marker=dict(color=PARIS_PALETTE["gold"], line=dict(color="#FFFFFF", width=0.6)),
                text=[f"{r:.1f}%" for r in grp["rate"]],
                textposition="outside",
                textfont=dict(size=10, color="#0F172A"),
                customdata=list(zip(grp["medallists"].astype(int), grp["athletes"].astype(int))),
                hovertemplate="<b>Age %{x}</b><br>Medal rate: %{y:.1f}%<br>%{customdata[0]:,} medallists / %{customdata[1]:,} athletes<extra></extra>",
            )
        )
        max_r = float(grp["rate"].max()) if not grp.empty else 10.0
        apply_editorial_layout(
            fig, height=height, margin=dict(l=44, r=14, t=22, b=30),
            xaxis=dict(title=dict(text="Age Group", font=dict(size=10.5, color="#64748B")), showgrid=False, tickfont=dict(size=10.5, color="#0F172A")),
            yaxis=dict(title=dict(text="Medal Conversion (%)", font=dict(size=10.5, color="#64748B")), range=[0, max(max_r * 1.28, 5.0)], ticksuffix="%", gridcolor="#EDF2F7", zeroline=False, tickfont=dict(size=10, color="#64748B")),
        )
        return fig

    med_df = ath[is_med]
    non_df = ath[~is_med]
    if med_df.empty or non_df.empty:
        return _empty_figure("Medallist Lift vs. Non-Med. (%)", height=height, message="Need both medallists and non-medallists")

    features = [
        ("Age (yrs)", "age", ".1f"),
        ("Height (cm)", "height_cm", ".1f"),
        ("Events Entered", "num_events", ".2f"),
        ("Result Entries", "num_result_entries", ".2f"),
        ("Team Count", "team_count", ".2f"),
        ("Team Athlete", "is_team_athlete", ".2f"),
    ]
    items: list[tuple[str, float, str]] = []
    for label, col, fmt in features:
        m_series = pd.to_numeric(med_df[col].astype(float) if col == "is_team_athlete" else med_df[col], errors="coerce").dropna()
        n_series = pd.to_numeric(non_df[col].astype(float) if col == "is_team_athlete" else non_df[col], errors="coerce").dropna()
        if m_series.empty or n_series.empty:
            continue
        m_mean, n_mean = float(m_series.mean()), float(n_series.mean())
        if abs(n_mean) < 1e-9:
            continue
        lift_pct = round((m_mean - n_mean) / abs(n_mean) * 100.0, 1)
        items.append((label, lift_pct, f"Medallists: {m_mean:{fmt}} vs Non-Medallists: {n_mean:{fmt}}"))

    if not items:
        return _empty_figure("Medallist Lift vs. Non-Med. (%)", height=height)

    # Sort ascending so the strongest positive lift renders at the TOP of the horizontal bar chart
    items.sort(key=lambda t: t[1])
    labels = [t[0] for t in items]
    lifts = [t[1] for t in items]
    details = [t[2] for t in items]
    colors = [PARIS_PALETTE["teal"] if v >= 0 else PARIS_PALETTE["crimson"] for v in lifts]

    fig = go.Figure(
        go.Bar(
            y=labels, x=lifts, orientation="h",
            marker=dict(color=colors, line=dict(color="#FFFFFF", width=0.5)),
            text=[f"{v:+.1f}%" for v in lifts],
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=10, color="#0F172A"),
            customdata=details,
            hovertemplate="<b>%{y}</b><br>Lift vs Non-Medallists: %{x:+.1f}%<br>%{customdata}<extra></extra>",
        )
    )
    min_x = min(min(lifts), 0.0)
    max_x = max(max(lifts), 5.0)
    pad_r = max((max_x - min_x) * 0.28, 8.0)
    pad_l = max((max_x - min_x) * 0.18, 4.0) if min_x < 0 else 2.5

    fig.add_vline(x=0, line_width=1.1, line_color="#94A3B8")
    apply_editorial_layout(
        fig,
        height=height,
        bargap=0.30,
        margin=dict(l=8, r=32, t=18, b=30),
        xaxis=dict(
            title=dict(text="Mean Difference vs Non-Medallists (%)", font=dict(size=10.5, color="#64748B")),
            range=[min_x - pad_l, max_x + pad_r],
            ticksuffix="%",
            gridcolor="#EDF2F7",
            zeroline=False,
            tickfont=dict(size=10, color="#64748B"),
        ),
        yaxis=dict(showgrid=False, categoryorder="array", categoryarray=labels, tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
    )
    return fig


def plot_peak_age_windows(
    filtered: dict[str, Any],
    mode: str = "extremes",
    height: int | None = 350,
) -> go.Figure:
    """Medallist prime age windows (P25–P75 gold band & P50 peak vs all-athlete median)."""
    mode = "med_vs_all" if mode == "med_vs_all" else "extremes"
    ath = filtered["athletes"]
    if ath.empty or "age" not in ath.columns:
        return _empty_figure("Medallist Peak Age Windows", height=height, message="No age data matches selection")

    ages = pd.to_numeric(ath["age"], errors="coerce")
    is_med = _active_medallist_mask(filtered)
    work = ath.assign(_age=ages, _is_med=is_med).dropna(subset=["_age", "primary_discipline"])
    if work.empty or not work["_is_med"].any():
        return _empty_figure("Medallist Peak Age Windows", height=height, message="No medallist ages match selection")

    all_stats = work.groupby("primary_discipline", as_index=False).agg(
        all_p50=("_age", "median"),
        n_all=("_age", "size"),
    )
    med_only = work[work["_is_med"]]
    med_stats = med_only.groupby("primary_discipline", as_index=False).agg(
        med_p25=("_age", lambda s: float(np.percentile(s, 25))),
        med_p50=("_age", "median"),
        med_p75=("_age", lambda s: float(np.percentile(s, 75))),
        n_med=("_age", "size"),
    )
    sp_df = all_stats.merge(med_stats, on="primary_discipline", how="inner")
    if sp_df.empty:
        return _empty_figure("Medallist Peak Age Windows", height=height, message="No medallist ages match selection")

    pool = sp_df[sp_df["n_med"] >= 5]
    if len(pool) < 6:
        pool = sp_df[sp_df["n_med"] >= 2]
    if pool.empty:
        pool = sp_df

    if mode == "med_vs_all":
        top = (
            pool.sort_values(["n_all", "n_med", "primary_discipline"], ascending=[False, False, True])
            .head(12)
            .copy()
        )
        top["delta"] = top["med_p50"] - top["all_p50"]
        top = top.sort_values(["delta", "primary_discipline"], ascending=[True, False])
        y_labels = [_short_sport(s, 18) for s in top["primary_discipline"]]
        deltas = top["delta"].round(2).tolist()
        colors = [PARIS_PALETTE["teal"] if d >= 0 else PARIS_PALETTE["gold"] for d in deltas]
        text_labels = [
            f"{d:+.1f}y ({r.med_p50:.0f} vs {r.all_p50:.0f})"
            for d, r in zip(deltas, top.itertuples(index=False))
        ]
        min_x = min(min(deltas), -1.0)
        max_x = max(max(deltas), 1.0)
        span = max(max_x - min_x, 2.0)
        customdata = list(
            zip(
                top["primary_discipline"].astype(str),
                top["med_p50"].round(1),
                top["all_p50"].round(1),
                top["n_med"].astype(int),
                top["n_all"].astype(int),
            )
        )
        fig = go.Figure(
            go.Bar(
                y=y_labels,
                x=deltas,
                orientation="h",
                marker=dict(color=colors, line=dict(color="#FFFFFF", width=0.5)),
                text=text_labels,
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=9.5, color="#0F172A"),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Medallist − Field median: %{x:+.1f} yrs<br>"
                    "Medallist P50: %{customdata[1]:.1f}y (n=%{customdata[3]})<br>"
                    "All athletes P50: %{customdata[2]:.1f}y (n=%{customdata[4]})<extra></extra>"
                ),
            )
        )
        fig.add_vline(x=0, line_width=1.1, line_color="#94A3B8")
        apply_editorial_layout(
            fig,
            height=height,
            bargap=0.28,
            margin=dict(l=8, r=36, t=18, b=32),
            xaxis=dict(
                title=dict(text="Medallist Median − All-Athlete Median (years)", font=dict(size=10.5, color="#64748B")),
                range=[min_x - span * 0.78, max_x + span * 0.56],
                gridcolor="#EDF2F7",
                zeroline=False,
                tickfont=dict(size=10, color="#64748B"),
            ),
            yaxis=dict(showgrid=False, categoryorder="array", categoryarray=y_labels, tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
        )
        return fig

    # Default: extremes (6 youngest + 6 oldest sports by medallist peak P50)
    ordered = pool.sort_values(["med_p50", "primary_discipline"], ascending=[True, True])
    if len(ordered) > 12:
        sel = pd.concat([ordered.head(6), ordered.tail(6)], ignore_index=True).drop_duplicates(
            subset=["primary_discipline"]
        )
        sel = sel.sort_values(["med_p50", "primary_discipline"], ascending=[False, True])
    else:
        sel = ordered.sort_values(["med_p50", "primary_discipline"], ascending=[False, True])

    y_labels = [_short_sport(s, 18) for s in sel["primary_discipline"]]
    x_seg: list[float | None] = []
    y_seg: list[str | None] = []
    for lbl, r in zip(y_labels, sel.itertuples(index=False)):
        x_seg.extend([float(r.med_p25), float(r.med_p75), None])
        y_seg.extend([lbl, lbl, None])

    custom_med = list(
        zip(
            sel["primary_discipline"].astype(str),
            sel["med_p25"].round(1),
            sel["med_p50"].round(1),
            sel["med_p75"].round(1),
            sel["all_p50"].round(1),
            sel["n_med"].astype(int),
        )
    )
    txt_labels = [f"{r.med_p25:.0f}–{r.med_p75:.0f}y (P50 {r.med_p50:.0f})" for r in sel.itertuples(index=False)]
    min_age = float(min(sel["med_p25"].min(), sel["all_p50"].min()))
    max_age = float(max(sel["med_p75"].max(), sel["all_p50"].max()))

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            name="Prime Band (P25–P75)",
            x=x_seg,
            y=y_seg,
            mode="lines",
            line=dict(color=PARIS_PALETTE["gold"], width=6),
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            name="All-Athlete Median",
            x=sel["all_p50"].round(1),
            y=y_labels,
            mode="markers",
            marker=dict(color="#64748B", size=8, symbol="diamond-open", line=dict(width=1.6, color="#475569")),
            customdata=custom_med,
            hovertemplate="<b>%{customdata[0]}</b><br>All-athlete median: %{customdata[4]:.1f} yrs<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            name="Medallist Peak (P50)",
            x=sel["med_p50"].round(1),
            y=y_labels,
            mode="markers",
            marker=dict(color=PARIS_PALETTE["teal"], size=10, line=dict(width=1.2, color="#FFFFFF")),
            customdata=custom_med,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Medallist prime band: %{customdata[1]:.1f}–%{customdata[3]:.1f} yrs<br>"
                "Medallist peak (P50): %{customdata[2]:.1f} yrs (n=%{customdata[5]})<br>"
                "Field median: %{customdata[4]:.1f} yrs<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=(sel["med_p75"] + 0.6).round(2),
            y=y_labels,
            mode="text",
            text=txt_labels,
            textposition="middle right",
            textfont=dict(size=9.5, color="#334155"),
            showlegend=False,
            hoverinfo="skip",
            cliponaxis=False,
        )
    )
    apply_editorial_layout(
        fig,
        height=height,
        show_top_legend=True,
        margin=dict(l=8, r=104, t=38, b=32),
        xaxis=dict(
            title=dict(text="Age (years)", font=dict(size=10.5, color="#64748B")),
            range=[max(10.0, min_age - 2.0), max_age + 9.0],
            gridcolor="#EDF2F7",
            zeroline=False,
            tickfont=dict(size=10, color="#64748B"),
        ),
        yaxis=dict(showgrid=False, categoryorder="array", categoryarray=y_labels[::-1], tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
    )
    return fig


def plot_bio_and_occupations(
    filtered: dict[str, Any],
    mode: str = "occupations",
    height: int | None = 350,
) -> go.Figure:
    """Pre-Games occupation mix & athlete bio richness by sport (setup for Bio → Sport Fit)."""
    mode = "bio_by_sport" if mode == "bio_by_sport" else "occupations"
    ath = filtered["athletes"]
    if ath.empty:
        return _empty_figure("Athlete Bio & Occupation Profiles", height=height)

    is_med = _active_medallist_mask(filtered).to_numpy(dtype=bool)

    if mode == "bio_by_sport":
        present_cols = [c for c in BIO_RICHNESS_FIELDS if c in ath.columns]
        if not present_cols:
            return _empty_figure("Bio Richness by Sport", height=height, message="No bio fields available")
        score = np.zeros(len(ath), dtype=float)
        for col in present_cols:
            s = ath[col]
            valid = s.notna() & (s.astype(str).str.strip() != "") & (~s.astype(str).str.lower().isin(["nan", "<na>", "none"]))
            score += valid.to_numpy(dtype=float)
        n_fields = len(present_cols)
        work = pd.DataFrame(
            {
                "discipline": ath["primary_discipline"].fillna("Unknown").astype(str).to_numpy(),
                "bio_score": score,
                "has_bio": (score > 0).astype(float),
            }
        )
        agg = work.groupby("discipline", as_index=False).agg(
            n_ath=("bio_score", "size"),
            avg_bio=("bio_score", "mean"),
            bio_cov_pct=("has_bio", lambda s: float(s.mean() * 100.0)),
        )
        pool = agg[agg["n_ath"] >= 15]
        if len(pool) < 6:
            pool = agg[agg["n_ath"] >= 5]
        if pool.empty:
            pool = agg
        top = (
            pool.sort_values(["avg_bio", "bio_cov_pct", "discipline"], ascending=[False, False, True])
            .head(12)
            .iloc[::-1]
        )
        y_labels = [_short_sport(s, 18) for s in top["discipline"]]
        text_labels = [f"{r.avg_bio:.1f}/{n_fields} · {r.bio_cov_pct:.0f}% cov" for r in top.itertuples(index=False)]
        customdata = list(
            zip(
                top["discipline"].astype(str),
                top["n_ath"].astype(int),
                top["bio_cov_pct"].round(1),
            )
        )
        fig = go.Figure(
            go.Bar(
                y=y_labels,
                x=top["avg_bio"].round(2),
                orientation="h",
                marker=dict(color=PARIS_PALETTE["teal"], line=dict(color="#FFFFFF", width=0.5)),
                text=text_labels,
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=9.5, color="#0F172A"),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    f"Avg populated bio fields: %{{x:.2f}} / {n_fields}<br>"
                    "Athletes with ≥1 bio field: %{customdata[2]:.1f}%<br>"
                    "Athletes in sport: %{customdata[1]:,}<extra></extra>"
                ),
            )
        )
        apply_editorial_layout(
            fig,
            height=height,
            bargap=0.28,
            margin=dict(l=8, r=102, t=18, b=32),
            xaxis=dict(
                title=dict(text=f"Avg Populated Bio Fields (out of {n_fields})", font=dict(size=10.5, color="#64748B")),
                range=[0, max(float(n_fields) * 1.18, float(top["avg_bio"].max()) * 1.38 + 0.5)],
                gridcolor="#EDF2F7",
                zeroline=False,
                tickfont=dict(size=10, color="#64748B"),
            ),
            yaxis=dict(showgrid=False, categoryorder="array", categoryarray=y_labels, tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
        )
        return fig

    # Default: occupations
    occ_series = ath["occupation"].map(categorize_occupation) if "occupation" in ath.columns else pd.Series("Other", index=ath.index)
    work = pd.DataFrame({"occ": occ_series.to_numpy(dtype=object), "is_med": is_med.astype(int)})
    agg = work.groupby("occ", as_index=False).agg(
        n_ath=("is_med", "size"),
        n_med=("is_med", "sum"),
    )
    total_ath = max(int(len(work)), 1)
    agg["share_pct"] = agg["n_ath"] / total_ath * 100.0
    agg["med_rate_pct"] = agg["n_med"] / np.maximum(agg["n_ath"], 1) * 100.0
    # Ensure predictable ordering when counts tie
    order_rank = {c: i for i, c in enumerate(OCCUPATION_CATEGORIES)}
    agg["_rk"] = agg["occ"].map(lambda x: order_rank.get(str(x), 99))
    agg = agg.sort_values(["n_ath", "_rk"], ascending=[True, False])

    occ_colors = {
        "Full-Time Athlete": PARIS_PALETTE["teal"],
        "Student-Athlete": "#0284C7",
        "Military-Police": PARIS_PALETTE["gold"],
        "Coach-Staff": "#475569",
        "Other": "#94A3B8",
    }
    y_labels = agg["occ"].astype(str).tolist()
    colors = [occ_colors.get(c, "#64748B") for c in y_labels]
    text_labels = [
        f"{int(r.n_ath):,} ({r.share_pct:.0f}%) · {r.med_rate_pct:.1f}% med"
        for r in agg.itertuples(index=False)
    ]
    customdata = list(zip(agg["share_pct"].round(1), agg["n_med"].astype(int), agg["med_rate_pct"].round(1)))
    max_x = max(int(agg["n_ath"].max()), 1)

    fig = go.Figure(
        go.Bar(
            y=y_labels,
            x=agg["n_ath"].astype(int),
            orientation="h",
            marker=dict(color=colors, line=dict(color="#FFFFFF", width=0.5)),
            text=text_labels,
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=9.5, color="#0F172A"),
            customdata=customdata,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Athletes: %{x:,} (%{customdata[0]:.1f}% of selection)<br>"
                "Medallists: %{customdata[1]:,} (%{customdata[2]:.1f}% rate)<extra></extra>"
            ),
        )
    )
    apply_editorial_layout(
        fig,
        height=height,
        bargap=0.34,
        margin=dict(l=8, r=118, t=18, b=32),
        xaxis=dict(
            title=dict(text="Athletes (with share % & medallist conversion)", font=dict(size=10.5, color="#64748B")),
            range=[0, max_x * 1.44 + 1],
            gridcolor="#EDF2F7",
            zeroline=False,
            tickfont=dict(size=10, color="#64748B"),
        ),
        yaxis=dict(showgrid=False, categoryorder="array", categoryarray=y_labels, tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
    )
    return fig
