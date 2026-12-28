"""Tab 3 Athletes, Parity & Profiles — Profile Card, Distributions, Parity Audit & ML Drivers."""

import html
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.analytics.filters import ALL_AGE_GROUPS, CONTINENT_COLORS, PARIS_PALETTE

_FONT_FAMILY = "Segoe UI, Inter, sans-serif"


def _chart_title(headline: str) -> dict[str, Any]:
    return dict(
        text=f"<b>{headline}</b>",
        x=0.01,
        xanchor="left",
        y=0.96,
        yanchor="top",
        font=dict(size=11.5, color=PARIS_PALETTE["navy"], family=_FONT_FAMILY),
    )


def _empty_figure(
    headline: str,
    height: int = 176,
    message: str = "No data matches current filters",
) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=10.5, color=PARIS_PALETTE["muted"]),
    )
    fig.update_layout(
        template="plotly_white",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        height=height,
        margin=dict(l=10, r=10, t=8, b=10),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family=_FONT_FAMILY),
    )
    return fig


def _clean_text(val: Any) -> str:
    """Convert optional pandas scalar to trimmed string, returning '' for NA/null/nan."""
    if val is None or pd.isna(val):
        return ""
    s = str(val).strip()
    if s.lower() in ("nan", "<na>", "none", "nat"):
        return ""
    return s


def _active_medallist_mask(filtered: dict[str, Any]) -> pd.Series:
    """Return boolean Series aligned to filtered['athletes'] reflecting active slicers."""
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
        medal_codes = (
            set(am["athlete_code"].astype(str).unique()) if not am.empty else set()
        )
        return ath["code"].astype(str).isin(medal_codes)
    return ath["is_medallist"].fillna(False).astype(bool)


def _short_sport(name: str, max_len: int = 16) -> str:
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
        .replace("Equestrian", "Equestrian")
    )
    return s if len(s) <= max_len else s[: max_len - 1].rstrip() + "…"


def compute_athletes_kpis(filtered: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute 5 KPI cards for Athletes, Parity & Profiles."""
    ath = filtered["athletes"]
    co = filtered["coaches"]
    to = filtered["technical_officials"]

    n_ath = int(len(ath))
    # 1. Athletes
    if n_ath > 0:
        fem_pct = float((ath["gender"] == "Female").mean() * 100.0)
        med_age = ath["age"].median()
        age_txt = f"Med {med_age:.1f}y" if pd.notna(med_age) else "Age N/A"
        ath_sub = f"{fem_pct:.1f}% fem · {age_txt}"
    else:
        ath_sub = "No matching athletes"

    # 2. Coach / Official Parity
    n_co, n_to = int(len(co)), int(len(to))
    co_str = f"{float((co['gender'] == 'Female').mean() * 100.0):.1f}%" if n_co > 0 else "—"
    to_str = f"{float((to['gender'] == 'Female').mean() * 100.0):.1f}%" if n_to > 0 else "—"
    parity_val = f"{co_str} / {to_str}"
    parity_sub = f"Coaches ({n_co:,}) · Off. ({n_to:,})"

    # 3. Age Span
    if n_ath > 0 and ath["age"].notna().any():
        min_age = float(ath["age"].min())
        max_age = float(ath["age"].max())
        age_ext = int(ath["is_age_extreme"].fillna(False).astype(bool).sum())
        span_val = f"{min_age:.0f}–{max_age:.0f}y"
        span_sub = f"{age_ext:,} extremes (|z|≥2.5)"
    else:
        span_val = "—"
        span_sub = "No age observations"

    # 4. Height Coverage
    if n_ath > 0:
        h_valid = ath["height_cm"].dropna()
        n_h = int(len(h_valid))
        h_cov = n_h / n_ath * 100.0
        h_ext = int(ath["is_height_extreme"].fillna(False).astype(bool).sum())
        med_h_txt = f"Med {float(h_valid.median()):.0f}cm" if n_h > 0 else "No values"
        h_val = f"{h_cov:.1f}%"
        h_sub = f"{n_h:,} valid · {med_h_txt}"
    else:
        h_cov = 0.0
        h_val = "—"
        h_sub = "No matching athletes"

    # 5. Medallist Lift
    if n_ath > 0:
        is_med = _active_medallist_mask(filtered)
        med_df = ath[is_med]
        non_df = ath[~is_med]
        if not med_df.empty and not non_df.empty:
            med_team_pct = float(med_df["is_team_athlete"].fillna(False).astype(bool).mean() * 100.0)
            non_team_pct = float(non_df["is_team_athlete"].fillna(False).astype(bool).mean() * 100.0)
            med_ev = float(med_df["num_events"].fillna(0).mean())
            non_ev = float(non_df["num_events"].fillna(0).mean())
            lift_val = f"{med_team_pct:.0f}% Team"
            lift_sub = f"vs {non_team_pct:.0f}% · {med_ev:.1f} vs {non_ev:.1f} ev"
        elif not med_df.empty:
            med_team_pct = float(med_df["is_team_athlete"].fillna(False).astype(bool).mean() * 100.0)
            lift_val = f"{med_team_pct:.0f}% Team"
            lift_sub = f"{len(med_df):,} medallists"
        else:
            lift_val = "—"
            lift_sub = "No medallists"
    else:
        lift_val = "—"
        lift_sub = "No matching athletes"

    return [
        {"key": "athletes", "title": "Athletes", "value": n_ath, "value_fmt": f"{n_ath:,}", "subtitle": ath_sub},
        {"key": "countries", "title": "Staff Parity (F%)", "value": n_co + n_to, "value_fmt": parity_val, "subtitle": parity_sub},
        {"key": "medals", "title": "Age Span", "value": n_ath, "value_fmt": span_val, "subtitle": span_sub},
        {"key": "sports", "title": "Height Coverage", "value": h_cov, "value_fmt": h_val, "subtitle": h_sub},
        {"key": "events", "title": "Medallist Lift", "value": n_ath, "value_fmt": lift_val, "subtitle": lift_sub},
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
        short_name = name if len(name) <= 18 else name[:17].rstrip() + "…"
        label = f"{short_name} ({noc}){star}"
        choices.append((label, str(row.code)))
    return choices


def _initials_from_name(name: str) -> str:
    tokens = [t for t in name.replace("-", " ").split() if t and t[0].isalpha()]
    if not tokens:
        return "OA"
    if len(tokens) == 1:
        return tokens[0][:2].upper()
    return (tokens[0][0] + tokens[-1][0]).upper()


def render_athlete_profile_card_html(
    filtered: dict[str, Any],
    athlete_code: str | None = None,
) -> str:
    """Render editorial Athlete Profile Card with zero NaN clutter and z-score outlier badges."""
    ath = filtered["athletes"]
    if ath.empty:
        return (
            '<div class="ath-card">'
            '<div class="ath-empty">No athletes match the current filter selection.</div>'
            "</div>"
        )

    row_df = pd.DataFrame()
    if athlete_code:
        row_df = ath[ath["code"].astype(str) == str(athlete_code)]
    if row_df.empty:
        row_df = ath.sort_values(
            by=["total_medals", "gold_count", "silver_count", "name"],
            ascending=[False, False, False, True],
        ).head(1)
    r = row_df.iloc[0]

    display_name = _clean_text(r.get("name_tv")) or _clean_text(r.get("name")) or "Unknown Athlete"
    noc = _clean_text(r.get("country_code"))
    country = _clean_text(r.get("country"))
    continent = _clean_text(r.get("continent"))
    gender = _clean_text(r.get("gender"))
    age_val = r.get("age")
    age_txt = f"{float(age_val):.1f} yrs" if pd.notna(age_val) else ""
    sub_parts = [p for p in [f"{country} ({noc})" if noc else country, gender, age_txt] if p]
    avatar_bg = CONTINENT_COLORS.get(continent, PARIS_PALETTE["teal"])
    initials = html.escape(_initials_from_name(display_name))

    # Right-aligned medals or best rank badge
    g = int(r.get("gold_count", 0) or 0)
    s = int(r.get("silver_count", 0) or 0)
    b = int(r.get("bronze_count", 0) or 0)
    tot_m = int(r.get("total_medals", 0) or 0)
    best_rank = r.get("best_rank")
    if tot_m > 0:
        medal_badges = []
        if g > 0:
            medal_badges.append(f'<span class="m-pill m-g">{g}G</span>')
        if s > 0:
            medal_badges.append(f'<span class="m-pill m-s">{s}S</span>')
        if b > 0:
            medal_badges.append(f'<span class="m-pill m-b">{b}B</span>')
        right_badge = f'<div class="ath-medals">{"".join(medal_badges)}</div>'
    elif pd.notna(best_rank):
        right_badge = f'<div class="ath-rank-badge">Best #{int(best_rank)}</div>'
    else:
        right_badge = ""

    # Context / outlier pills
    pills: list[str] = []
    if bool(r.get("is_age_extreme", False)) if pd.notna(r.get("is_age_extreme")) else False:
        az = r.get("age_zscore_in_sport")
        z_txt = f" (z={float(az):+.1f})" if pd.notna(az) else ""
        pills.append(f'<span class="ath-pill ath-pill-warn">Age Extreme{z_txt}</span>')
    if bool(r.get("is_height_extreme", False)) if pd.notna(r.get("is_height_extreme")) else False:
        hz = r.get("height_zscore_in_sport")
        z_txt = f" (z={float(hz):+.1f})" if pd.notna(hz) else ""
        pills.append(f'<span class="ath-pill ath-pill-warn">Height Extreme{z_txt}</span>')
    if bool(r.get("is_migrant_birth", False)) if pd.notna(r.get("is_migrant_birth")) else False:
        pills.append('<span class="ath-pill ath-pill-teal">Foreign-Born</span>')
    if bool(r.get("is_team_athlete", False)) if pd.notna(r.get("is_team_athlete")) else False:
        pills.append('<span class="ath-pill ath-pill-slate">Team Athlete</span>')
    pills_html = f'<div class="ath-pills">{"".join(pills)}</div>' if pills else ""

    # 2-column metadata grid (strictly omit empty/NaN values)
    fields: list[tuple[str, str]] = []
    disc_txt = _clean_text(r.get("primary_discipline"))
    if disc_txt:
        fields.append(("Discipline", disc_txt))

    events_raw = _clean_text(r.get("events"))
    if events_raw:
        ev_list = [e.strip() for e in events_raw.split(" | ") if e.strip()]
        if len(ev_list) > 3:
            ev_fmt = ", ".join(ev_list[:3]) + f" +{len(ev_list) - 3}"
        else:
            ev_fmt = ", ".join(ev_list)
        fields.append(("Events", ev_fmt))

    h_val = r.get("height_cm")
    if pd.notna(h_val):
        hz = r.get("height_zscore_in_sport")
        h_str = f"{float(h_val):.0f} cm (z={float(hz):+.1f})" if pd.notna(hz) else f"{float(h_val):.0f} cm"
        fields.append(("Height", h_str))

    w_val = r.get("weight_kg")
    if pd.notna(w_val):
        fields.append(("Weight", f"{float(w_val):.0f} kg"))

    coach_txt = _clean_text(r.get("coach"))
    if coach_txt:
        fields.append(("Coach", coach_txt[:62] + ("…" if len(coach_txt) > 62 else "")))

    bp = ", ".join(p for p in [_clean_text(r.get("birth_place")).title(), _clean_text(r.get("birth_country"))] if p)
    if bp:
        fields.append(("Birthplace", bp))

    res_txt = ", ".join(p for p in [_clean_text(r.get("residence_place")).title(), _clean_text(r.get("residence_country"))] if p)
    if res_txt:
        fields.append(("Residence", res_txt))

    lang_txt = _clean_text(r.get("lang"))
    if lang_txt:
        fields.append(("Languages", lang_txt[:48] + ("…" if len(lang_txt) > 48 else "")))

    occ_edu = " · ".join(
        p for p in [_clean_text(r.get("occupation")), _clean_text(r.get("education"))] if p
    )
    if occ_edu:
        fields.append(("Background", occ_edu[:64] + ("…" if len(occ_edu) > 64 else "")))

    grid_items = "".join(
        f'<div class="ath-meta-item">'
        f'<div class="ath-meta-lbl">{html.escape(k)}</div>'
        f'<div class="ath-meta-val" title="{html.escape(v)}">{html.escape(v)}</div>'
        f"</div>"
        for k, v in fields[:8]
    )

    # Optional bio snippet
    bio_html = ""
    for col, lbl in (
        ("philosophy", "Quote"),
        ("reason", "Path to Sport"),
        ("sporting_relatives", "Family"),
        ("hobbies", "Interests"),
        ("hero", "Hero"),
    ):
        txt = _clean_text(r.get(col))
        if txt:
            if len(txt) > 220:
                txt = txt[:217].rstrip() + "…"
            bio_html = (
                f'<div class="ath-bio">'
                f'<span class="ath-bio-lbl">{lbl}:</span> {html.escape(txt)}'
                f"</div>"
            )
            break

    return (
        '<div class="ath-card">'
        '<div class="ath-head">'
        f'<div class="ath-avatar" style="background:{avatar_bg};">{initials}</div>'
        '<div class="ath-id">'
        f'<div class="ath-name">{html.escape(display_name)}</div>'
        f'<div class="ath-sub">{html.escape(" · ".join(sub_parts))}</div>'
        "</div>"
        f"{right_badge}"
        "</div>"
        f"{pills_html}"
        f'<div class="ath-meta-grid">{grid_items}</div>'
        f"{bio_html}"
        "</div>"
    )


def plot_age_height_distribution(
    filtered: dict[str, Any],
    mode: str = "age_box",
    height: int = 275,
) -> go.Figure:
    """Sport-level Age (Box/Violin) or Height (Box, with reporting coverage) distributions."""
    ath = filtered["athletes"]
    mode = mode if mode in ("age_box", "age_violin", "height_box") else "age_box"
    if ath.empty:
        title = "Height (cm) by Sport" if mode == "height_box" else "Age by Sport"
        return _empty_figure(title, height=height)

    if mode == "height_box":
        valid = ath[ath["height_cm"].notna()].copy()
        cov = (len(valid) / len(ath) * 100.0) if len(ath) > 0 else 0.0
        title = f"Height (cm) by Sport · {cov:.0f}% reported"
        if valid.empty:
            return _empty_figure(title, height=height, message="No height records in selection")
        counts = valid["primary_discipline"].value_counts()
        top_sports = counts.head(10).index.tolist()
        sub = valid[valid["primary_discipline"].isin(top_sports)].copy()
        order = (
            sub.groupby("primary_discipline")["height_cm"]
            .median()
            .sort_values(ascending=True)
            .index.tolist()
        )
        global_med = float(valid["height_cm"].median())

        fig = go.Figure()
        for sp in order:
            vals = sub.loc[sub["primary_discipline"] == sp, "height_cm"]
            fig.add_trace(
                go.Box(
                    x=vals,
                    name=_short_sport(sp),
                    orientation="h",
                    boxpoints="outliers",
                    marker=dict(color=PARIS_PALETTE["navy"], size=3),
                    line=dict(width=1.2),
                    fillcolor="rgba(30, 41, 59, 0.22)",
                    showlegend=False,
                    hovertemplate=(
                        f"<b>{sp}</b> (n={len(vals):,})<br>"
                        "Height: %{x:.0f} cm<extra></extra>"
                    ),
                )
            )
        fig.add_vline(
            x=global_med,
            line_width=1,
            line_dash="dot",
            line_color="#94A3B8",
            annotation_text=f"Med {global_med:.0f}",
            annotation_position="top",
            annotation_font=dict(size=8.0, color="#64748B"),
        )
        fig.add_annotation(
            text=f"{cov:.0f}% reported",
            x=0.99,
            y=0.02,
            xref="paper",
            yref="paper",
            showarrow=False,
            xanchor="right",
            yanchor="bottom",
            font=dict(size=8.0, color="#64748B"),
        )
        fig.update_layout(
            autosize=True,
            template="plotly_white",
            xaxis=dict(
                title="",
                gridcolor="#EEF2F6",
                zeroline=False,
                ticksuffix=" cm",
                tickfont=dict(size=8.3, color="#64748B"),
            ),
            yaxis=dict(
                showgrid=False,
                tickfont=dict(size=8.3, color="#1E293B"),
                automargin=True,
            ),
            height=height,
            margin=dict(l=6, r=10, t=14, b=20),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(family=_FONT_FAMILY),
        )
        return fig

    # Age Box or Violin
    valid = ath[ath["age"].notna()].copy()
    if valid.empty:
        return _empty_figure("Age by Sport", height=height, message="No age records in selection")

    counts = valid["primary_discipline"].value_counts()
    big_sports = counts[counts >= 30]
    if len(big_sports) >= 10:
        # Spread across youngest & oldest major disciplines for visual contrast
        med_all = valid[valid["primary_discipline"].isin(big_sports.index)].groupby("primary_discipline")["age"].median().sort_values()
        chosen = list(med_all.head(5).index) + list(med_all.tail(5).index)
        top_sports = list(dict.fromkeys(chosen))
    else:
        top_sports = counts.head(10).index.tolist()

    sub = valid[valid["primary_discipline"].isin(top_sports)].copy()
    order = (
        sub.groupby("primary_discipline")["age"]
        .median()
        .sort_values(ascending=True)
        .index.tolist()
    )
    global_med = float(valid["age"].median())
    title = f"Age by Sport ({len(order)} Disciplines)"

    fig = go.Figure()
    for sp in order:
        vals = sub.loc[sub["primary_discipline"] == sp, "age"]
        label = _short_sport(sp)
        if mode == "age_violin" and len(vals) >= 4:
            fig.add_trace(
                go.Violin(
                    x=vals,
                    name=label,
                    orientation="h",
                    side="both",
                    box_visible=True,
                    meanline_visible=True,
                    points=False,
                    line=dict(color=PARIS_PALETTE["teal"], width=1.1),
                    fillcolor="rgba(15, 92, 110, 0.25)",
                    showlegend=False,
                    hovertemplate=(
                        f"<b>{sp}</b> (n={len(vals):,})<br>"
                        "Age: %{x:.1f} yrs<extra></extra>"
                    ),
                )
            )
        else:
            fig.add_trace(
                go.Box(
                    x=vals,
                    name=label,
                    orientation="h",
                    boxmean=False,
                    boxpoints="outliers",
                    marker=dict(color=PARIS_PALETTE["teal"], size=3),
                    line=dict(width=1.2),
                    fillcolor="rgba(15, 92, 110, 0.22)",
                    showlegend=False,
                    hovertemplate=(
                        f"<b>{sp}</b> (n={len(vals):,})<br>"
                        "Age: %{x:.1f} yrs<extra></extra>"
                    ),
                )
            )

    fig.add_vline(
        x=global_med,
        line_width=1,
        line_dash="dot",
        line_color="#94A3B8",
        annotation_text=f"Med {global_med:.1f}y",
        annotation_position="top",
        annotation_font=dict(size=8.0, color="#64748B"),
    )
    fig.update_layout(
        autosize=True,
        template="plotly_white",
        xaxis=dict(
            title="",
            gridcolor="#EEF2F6",
            zeroline=False,
            ticksuffix="y",
            tickfont=dict(size=8.3, color="#64748B"),
        ),
        yaxis=dict(
            showgrid=False,
            tickfont=dict(size=8.3, color="#1E293B"),
            automargin=True,
        ),
        height=height,
        margin=dict(l=6, r=10, t=14, b=20),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family=_FONT_FAMILY),
    )
    return fig


def plot_gender_parity_audit(
    filtered: dict[str, Any],
    mode: str = "roles",
    height: int = 265,
) -> go.Figure:
    """True Gender Parity: Athletes vs. Technical Officials vs. Coaches, or widest gaps by sport."""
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
        top = grp.sort_values(["gap", "total"], ascending=[False, False]).head(8)
        top = top.sort_values("fem_pct", ascending=True)
        if top.empty:
            return _empty_figure("Widest Gender Gaps by Sport", height=height)

        y_labels = [_short_sport(sp) for sp in top["primary_discipline"]]
        colors = [
            PARIS_PALETTE["teal"] if pct >= 50 else "#64748B"
            for pct in top["fem_pct"]
        ]
        pct_vals = top["fem_pct"].round(1).tolist()
        t_pos = ["inside" if 40.0 <= p <= 58.0 else "outside" for p in pct_vals]
        t_colors = ["#FFFFFF" if 40.0 <= p <= 58.0 else "#1E293B" for p in pct_vals]
        fig = go.Figure(
            go.Bar(
                y=y_labels,
                x=pct_vals,
                orientation="h",
                marker=dict(color=colors, line=dict(color="#FFFFFF", width=0.5)),
                text=[f"{p:.0f}%" for p in pct_vals],
                textposition=t_pos,
                insidetextanchor="end",
                textfont=dict(size=8.3, color=t_colors),
                customdata=list(zip(top["primary_discipline"], top["female"], top["total"])),
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Female: %{x:.1f}% (%{customdata[1]:,} of %{customdata[2]:,})"
                    "<extra></extra>"
                ),
            )
        )
        fig.add_vline(x=50, layer="below", line_width=1.1, line_dash="dot", line_color="#B91C1C")
        fig.update_layout(
            autosize=True,
            template="plotly_white",
            xaxis=dict(
                range=[0, 118],
                ticksuffix="%",
                gridcolor="#EEF2F6",
                zeroline=False,
                tickfont=dict(size=8.3, color="#64748B"),
            ),
            yaxis=dict(showgrid=False, tickfont=dict(size=8.4, color="#1E293B"), automargin=True),
            height=height,
            margin=dict(l=6, r=16, t=10, b=22),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(family=_FONT_FAMILY),
        )
        return fig

    # Default: Athletes vs. Technical Officials vs. Coaches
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
            name="Female",
            y=labels,
            x=fem_pcts,
            orientation="h",
            marker=dict(color=PARIS_PALETTE["teal"], line=dict(color="#FFFFFF", width=0.6)),
            text=[f"<b>{p:.1f}%</b>" for p in fem_pcts],
            textposition="inside",
            insidetextanchor="middle",
            textfont=dict(size=9.5, color="#FFFFFF"),
            customdata=list(zip(fem_cnts, totals)),
            hovertemplate="<b>%{y}</b> — Female<br>%{x:.1f}% (%{customdata[0]:,} of %{customdata[1]:,})<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Male",
            y=labels,
            x=male_pcts,
            orientation="h",
            marker=dict(color="#CBD5E1", line=dict(color="#FFFFFF", width=0.6)),
            text=[f"{p:.1f}%" for p in male_pcts],
            textposition="inside",
            insidetextanchor="middle",
            textfont=dict(size=9, color="#1E293B"),
            customdata=list(zip(male_cnts, totals)),
            hovertemplate="<b>%{y}</b> — Male<br>%{x:.1f}% (%{customdata[0]:,} of %{customdata[1]:,})<extra></extra>",
        )
    )
    fig.add_vline(
        x=50,
        layer="below",
        line_width=1.2,
        line_dash="dot",
        line_color="#B91C1C",
        annotation_text="50% Parity",
        annotation_position="top",
        annotation_font=dict(size=7.9, color="#B91C1C"),
    )
    fig.update_layout(
        autosize=True,
        barmode="stack",
        bargap=0.32,
        template="plotly_white",
        xaxis=dict(
            range=[0, 100],
            ticksuffix="%",
            gridcolor="#EEF2F6",
            zeroline=False,
            tickfont=dict(size=8.3, color="#64748B"),
        ),
        yaxis=dict(showgrid=False, tickfont=dict(size=9.0, color="#1E293B"), automargin=True),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="center",
            x=0.5,
            font=dict(size=8.3, color="#475569"),
        ),
        height=height,
        margin=dict(l=8, r=12, t=16, b=34),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family=_FONT_FAMILY),
    )
    return fig


def plot_medallist_drivers(
    filtered: dict[str, Any],
    mode: str = "lift",
    height: int = 265,
) -> go.Figure:
    """Medallist vs. Non-Medallist ML feature lift (%) or Medal conversion rate by Age Group."""
    ath = filtered["athletes"]
    mode = "age_curve" if mode == "age_curve" else "lift"
    if ath.empty:
        title = "Medal Rate by Age Group (%)" if mode == "age_curve" else "Medallist Lift vs. Non-Med. (%)"
        return _empty_figure(title, height=height)

    is_med = _active_medallist_mask(filtered)
    if mode == "age_curve":
        work = ath.assign(_is_med=is_med)
        grp = (
            work.groupby("age_group", as_index=False)
            .agg(athletes=("code", "size"), medallists=("_is_med", "sum"))
        )
        grp["age_group"] = grp["age_group"].astype(str)
        order = [g for g in ALL_AGE_GROUPS if g in set(grp["age_group"])]
        if not order:
            return _empty_figure("Medal Rate by Age Group (%)", height=height)
        grp = grp.set_index("age_group").reindex(order).reset_index()
        grp["rate"] = (grp["medallists"] / grp["athletes"].replace(0, np.nan) * 100.0).fillna(0.0)

        fig = go.Figure(
            go.Bar(
                x=grp["age_group"],
                y=grp["rate"].round(1),
                marker=dict(color=PARIS_PALETTE["gold"], line=dict(color="#FFFFFF", width=0.6)),
                text=[f"{r:.1f}%" for r in grp["rate"]],
                textposition="outside",
                textfont=dict(size=8.6, color="#1E293B"),
                customdata=list(zip(grp["medallists"].astype(int), grp["athletes"].astype(int))),
                hovertemplate=(
                    "<b>Age %{x}</b><br>"
                    "Medal rate: %{y:.1f}%<br>"
                    "%{customdata[0]:,} medallists / %{customdata[1]:,} athletes"
                    "<extra></extra>"
                ),
            )
        )
        max_r = float(grp["rate"].max()) if not grp.empty else 10.0
        fig.update_layout(
            autosize=True,
            template="plotly_white",
            xaxis=dict(showgrid=False, tickfont=dict(size=8.6, color="#1E293B")),
            yaxis=dict(
                range=[0, max(max_r * 1.28, 5.0)],
                ticksuffix="%",
                gridcolor="#EEF2F6",
                zeroline=False,
                tickfont=dict(size=8.3, color="#64748B"),
            ),
            height=height,
            margin=dict(l=32, r=10, t=10, b=24),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(family=_FONT_FAMILY),
        )
        return fig

    # Default: ML feature lift (Medallist mean vs Non-Medallist mean)
    med_df = ath[is_med]
    non_df = ath[~is_med]
    if med_df.empty or non_df.empty:
        return _empty_figure(
            "Medallist Lift vs. Non-Med. (%)",
            height=height,
            message="Need both medallists and non-medallists",
        )

    features = [
        ("Age (yrs)", "age", ".1f"),
        ("Height (cm)", "height_cm", ".1f"),
        ("Events Entered", "num_events", ".2f"),
        ("Result Entries", "num_result_entries", ".2f"),
        ("Team Count", "team_count", ".2f"),
        ("Team Athlete", "is_team_athlete", ".2f"),
    ]
    labels, lifts, details = [], [], []
    for label, col, fmt in features:
        m_series = pd.to_numeric(med_df[col].astype(float) if col == "is_team_athlete" else med_df[col], errors="coerce").dropna()
        n_series = pd.to_numeric(non_df[col].astype(float) if col == "is_team_athlete" else non_df[col], errors="coerce").dropna()
        if m_series.empty or n_series.empty:
            continue
        m_mean = float(m_series.mean())
        n_mean = float(n_series.mean())
        if abs(n_mean) < 1e-9:
            continue
        lift_pct = (m_mean - n_mean) / abs(n_mean) * 100.0
        labels.append(label)
        lifts.append(round(lift_pct, 1))
        details.append(f"Med: {m_mean:{fmt}} vs Non-Med: {n_mean:{fmt}}")

    if not labels:
        return _empty_figure("Medallist Lift vs. Non-Med. (%)", height=height)

    colors = [PARIS_PALETTE["teal"] if v >= 0 else PARIS_PALETTE["crimson"] for v in lifts]
    fig = go.Figure(
        go.Bar(
            y=labels,
            x=lifts,
            orientation="h",
            marker=dict(color=colors, line=dict(color="#FFFFFF", width=0.5)),
            text=[f"{v:+.1f}%" for v in lifts],
            textposition="outside",
            textfont=dict(size=8.4, color="#1E293B"),
            customdata=details,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Lift: %{x:+.1f}%<br>%{customdata}<extra></extra>"
            ),
        )
    )
    min_x = min(min(lifts), 0.0)
    max_x = max(max(lifts), 5.0)
    pad_r = max((max_x - min_x) * 0.25, 4.0)
    pad_l = max((max_x - min_x) * 0.14, 2.0) if min_x < 0 else 2.0

    fig.add_vline(x=0, line_width=1, line_color="#94A3B8")
    fig.update_layout(
        autosize=True,
        template="plotly_white",
        xaxis=dict(
            range=[min_x - pad_l, max_x + pad_r],
            ticksuffix="%",
            gridcolor="#EEF2F6",
            zeroline=False,
            tickfont=dict(size=8.2, color="#64748B"),
        ),
        yaxis=dict(showgrid=False, tickfont=dict(size=8.6, color="#1E293B"), automargin=True),
        height=height,
        margin=dict(l=6, r=14, t=10, b=22),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family=_FONT_FAMILY),
    )
    return fig
