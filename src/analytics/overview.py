"""Tab 1 Executive Overview: 5 compact KPI cards and 4 high-value Plotly visuals."""

import html
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.analytics.filters import (
    ALL_MEDAL_TYPES,
    CONTINENT_COLORS,
    MEDAL_COLORS,
    PARIS_PALETTE,
    extract_unique_pipe_values,
)

CHART_HEIGHT = 202


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    word = singular if count == 1 else (plural or f"{singular}s")
    return f"{count:,} {word}"


def _chart_title(headline: str) -> dict[str, Any]:
    return dict(
        text=f"<b>{headline}</b>",
        x=0.01,
        xanchor="left",
        y=0.96,
        yanchor="top",
        font=dict(size=11.5, color=PARIS_PALETTE["navy"], family="Segoe UI, Inter, sans-serif"),
    )


def _empty_figure(headline: str, message: str = "No data matches current filters") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=11, color=PARIS_PALETTE["muted"]),
    )
    fig.update_layout(
        title=_chart_title(headline),
        template="plotly_white",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        height=CHART_HEIGHT,
        margin=dict(l=12, r=12, t=28, b=12),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Segoe UI, Inter, sans-serif"),
    )
    return fig


def compute_overview_kpis(filtered: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute the 5 rubric-aligned KPI cards for Executive Overview."""
    ath = filtered["athletes"]
    cty = filtered["countries_summary"]
    med = filtered["medals"]
    sch = filtered["schedules"]
    res = filtered["results"]
    events = filtered["events"]
    teams = filtered["teams"]
    af = filtered["active_filters"]

    # 1. Athletes
    n_athletes = int(len(ath))
    if n_athletes > 0:
        female_pct = float((ath["gender"] == "Female").mean() * 100.0)
        med_age = ath["age"].median()
        age_txt = f"Med {med_age:.1f}y" if pd.notna(med_age) else "Age N/A"
        ath_sub = f"{female_pct:.1f}% female · {age_txt}"
    else:
        ath_sub = "No matching athletes"

    # 2. Countries (NOCs)
    n_countries = int(len(cty))
    medalling_nocs = int((cty["total_medals"] > 0).sum()) if n_countries > 0 else 0
    if n_countries > 0:
        med_pct = medalling_nocs / n_countries * 100.0
        cty_sub = f"{medalling_nocs:,} won medals ({med_pct:.1f}%)"
    else:
        cty_sub = "No matching NOCs"

    # 3. Official Medals (event-level, never double-counts team medals)
    n_medals = int(len(med))
    gold = int((med["medal_type"] == "Gold Medal").sum()) if n_medals > 0 else 0
    silver = int((med["medal_type"] == "Silver Medal").sum()) if n_medals > 0 else 0
    bronze = int((med["medal_type"] == "Bronze Medal").sum()) if n_medals > 0 else 0
    med_sub = f"{gold:,} G · {silver:,} S · {bronze:,} B"

    # 4. Sports (disciplines)
    if af["is_unfiltered"]:
        n_sports = int(events["sport"].nunique())
        n_venues = int(len(filtered["venues_coords"]))
    else:
        n_sports = len(filtered["active_disciplines"])
        n_venues = int(sch["venue_canonical"].dropna().nunique())
        if n_venues == 0 and not res.empty:
            n_venues = int(res["venue_canonical"].dropna().nunique())
    n_teams = int(len(teams))
    sports_sub = f"{_plural(n_venues, 'venue')} · {_plural(n_teams, 'team')}"

    # 5. Events
    if af["is_geo_filtered"]:
        n_events = len(extract_unique_pipe_values(ath["events"])) if n_athletes > 0 else 0
    else:
        n_events = int(len(events))
    finished_sessions = int((sch["status"] == "FINISHED").sum()) if not sch.empty else 0
    events_sub = _plural(finished_sessions, "finished session")

    return [
        {
            "key": "athletes",
            "title": "Athletes",
            "value": n_athletes,
            "value_fmt": f"{n_athletes:,}",
            "subtitle": ath_sub,
        },
        {
            "key": "countries",
            "title": "Countries (NOCs)",
            "value": n_countries,
            "value_fmt": f"{n_countries:,}",
            "subtitle": cty_sub,
        },
        {
            "key": "medals",
            "title": "Official Medals",
            "value": n_medals,
            "value_fmt": f"{n_medals:,}",
            "subtitle": med_sub,
        },
        {
            "key": "sports",
            "title": "Sports",
            "value": n_sports,
            "value_fmt": f"{n_sports:,}",
            "subtitle": sports_sub,
        },
        {
            "key": "events",
            "title": "Events",
            "value": n_events,
            "value_fmt": f"{n_events:,}",
            "subtitle": events_sub,
        },
    ]


def render_kpi_cards_html(kpis: list[dict[str, Any]]) -> str:
    """Render 5 flat, compact KPI cards locked on 1 row (~56px tall)."""
    accent_colors = {
        "athletes": PARIS_PALETTE["teal"],
        "countries": PARIS_PALETTE["navy"],
        "medals": PARIS_PALETTE["gold"],
        "sports": PARIS_PALETTE["crimson"],
        "events": PARIS_PALETTE["slate"],
    }
    cards_html = []
    for kpi in kpis:
        accent = accent_colors.get(kpi["key"], PARIS_PALETTE["teal"])
        title = html.escape(str(kpi["title"]))
        value = html.escape(str(kpi["value_fmt"]))
        subtitle = html.escape(str(kpi["subtitle"]))
        cards_html.append(
            f"""
            <div style="
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-top: 2.5px solid {accent};
                border-radius: 3px;
                padding: 5px 10px 5px 10px;
                min-width: 0;
            ">
                <div style="
                    font-size: 9px;
                    font-weight: 700;
                    letter-spacing: 0.06em;
                    text-transform: uppercase;
                    color: #64748B;
                    white-space: nowrap;
                    overflow: hidden;
                    text-overflow: ellipsis;
                    margin-bottom: 1px;
                ">{title}</div>
                <div style="
                    font-size: 19px;
                    font-weight: 700;
                    line-height: 1.08;
                    color: #0F172A;
                    font-variant-numeric: tabular-nums;
                    margin-bottom: 2px;
                ">{value}</div>
                <div style="
                    font-size: 9.5px;
                    font-weight: 400;
                    color: #64748B;
                    white-space: nowrap;
                    overflow: hidden;
                    text-overflow: ellipsis;
                ">{subtitle}</div>
            </div>
            """
        )
    return (
        '<div style="'
        "display: grid;"
        "grid-template-columns: repeat(5, minmax(0, 1fr));"
        "gap: 8px;"
        "margin: 0;"
        'font-family: Segoe UI, Inter, system-ui, sans-serif;">'
        + "".join(cards_html)
        + "</div>"
    )


def plot_top_countries_medals(
    filtered: dict[str, Any], top_n: int = 10, sort_by: str = "olympic"
) -> go.Figure:
    """Top-Left: compact horizontal stacked bar of Top N medal standings."""
    cty = filtered["countries_summary"]
    medalling = cty[cty["total_medals"] > 0].copy()

    if medalling.empty:
        return _empty_figure("Top 10 Medal Standings", "No medals awarded in current selection")

    if sort_by == "total":
        medalling = medalling.sort_values(
            ["total_medals", "gold", "silver", "bronze", "country_code"],
            ascending=[False, False, False, False, True],
        )
    else:
        medalling = medalling.sort_values(
            ["gold", "silver", "bronze", "total_medals", "country_code"],
            ascending=[False, False, False, False, True],
        )

    top_df = medalling.head(top_n).copy().iloc[::-1]
    leader = medalling.iloc[0]
    y_labels = [str(r.country_code) for r in top_df.itertuples(index=False)]
    headline = f"Top {len(top_df)} Medal Standings — {leader['country_code']} #1 ({int(leader['total_medals']):,})"

    fig = go.Figure()
    for medal_label, col in (
        ("Gold Medal", "gold"),
        ("Silver Medal", "silver"),
        ("Bronze Medal", "bronze"),
    ):
        short = medal_label.replace(" Medal", "")
        customdata = list(
            zip(
                top_df["country"].astype(str),
                top_df["medal_rank"].fillna(0).astype(int),
                top_df["total_medals"].astype(int),
                top_df["total_athletes"].astype(int),
                top_df["medals_per_athlete"].astype(float),
            )
        )
        fig.add_trace(
            go.Bar(
                name=short,
                y=y_labels,
                x=top_df[col].astype(int),
                orientation="h",
                marker=dict(color=MEDAL_COLORS[medal_label], line=dict(color="#FFFFFF", width=0.4)),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]} (%{y})</b><br>"
                    f"{short}: " + "%{x:,} · Total: %{customdata[2]:,} (#%{customdata[1]})<br>"
                    "Athletes: %{customdata[3]:,} · Rate: %{customdata[4]:.3f}/ath"
                    "<extra></extra>"
                ),
            )
        )

    max_total = int(top_df["total_medals"].max())
    fig.add_trace(
        go.Scatter(
            x=top_df["total_medals"].astype(int) + max(max_total * 0.018, 0.15),
            y=y_labels,
            mode="text",
            text=[f"{int(t)}" for t in top_df["total_medals"]],
            textposition="middle right",
            textfont=dict(size=8.8, color="#334155"),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    fig.update_layout(
        barmode="stack",
        title=_chart_title(headline),
        template="plotly_white",
        xaxis=dict(
            title="",
            range=[0, max_total * 1.13 + 0.5],
            gridcolor="#EEF2F6",
            zeroline=False,
            tickfont=dict(size=8.8, color="#64748B"),
        ),
        yaxis=dict(
            title="",
            showgrid=False,
            tickfont=dict(size=8.8, color="#334155"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.01,
            xanchor="right",
            x=0.99,
            bgcolor="rgba(255,255,255,0.85)",
            font=dict(size=8.5, color="#475569"),
        ),
        height=CHART_HEIGHT,
        margin=dict(l=34, r=18, t=28, b=18),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Segoe UI, Inter, sans-serif"),
    )
    return fig


def plot_delegation_efficiency(filtered: dict[str, Any]) -> go.Figure:
    """Top-Right: Delegation Size vs. Medals Won bubble quadrant by continent."""
    cty = filtered["countries_summary"]
    medalling = cty[(cty["total_medals"] > 0) & (cty["total_athletes"] > 0)].copy()

    if medalling.empty:
        return _empty_figure("Delegation Efficiency — Medals vs. Athletes", "No medalling NOCs in current selection")

    total_ath = float(medalling["total_athletes"].sum())
    total_med = float(medalling["total_medals"].sum())
    avg_rate = total_med / total_ath if total_ath > 0 else 0.0
    max_x = float(medalling["total_athletes"].max())

    # Choose up to 8 smart labels: top 5 by medals + top 3 efficiency leaders (athletes >= 15)
    top_med_codes = set(medalling.nlargest(5, "total_medals")["country_code"].astype(str))
    eff_pool = medalling[medalling["total_athletes"] >= 15]
    if eff_pool.empty:
        eff_pool = medalling
    top_eff_codes = set(eff_pool.nlargest(3, "medals_per_athlete")["country_code"].astype(str))
    label_codes = top_med_codes | top_eff_codes

    fig = go.Figure()

    # Expected baseline dashed line (overall medalling NOC conversion rate)
    x_line = [0, max_x * 1.06]
    y_line = [0, max_x * 1.06 * avg_rate]
    fig.add_trace(
        go.Scatter(
            x=x_line,
            y=y_line,
            mode="lines",
            name=f"Avg ({avg_rate:.2f}/ath)",
            line=dict(color="#94A3B8", width=1.1, dash="dash"),
            hoverinfo="skip",
        )
    )

    for cont in sorted(medalling["continent"].dropna().unique().tolist()):
        sub = medalling[medalling["continent"] == cont].copy()
        color = CONTINENT_COLORS.get(cont, "#64748B")
        sizes = np.clip(7.0 + np.sqrt(sub["gold"].astype(float)) * 3.1, 7.0, 26.0)
        texts = [
            str(c) if str(c) in label_codes else ""
            for c in sub["country_code"]
        ]
        customdata = list(
            zip(
                sub["country"].astype(str),
                sub["country_code"].astype(str),
                sub["gold"].astype(int),
                sub["silver"].astype(int),
                sub["bronze"].astype(int),
                sub["medals_per_athlete"].astype(float),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=sub["total_athletes"].astype(int),
                y=sub["total_medals"].astype(int),
                mode="markers+text",
                name=cont.replace(" / Special", ""),
                text=texts,
                textposition="top center",
                textfont=dict(size=8.2, color="#0F172A"),
                marker=dict(
                    size=sizes,
                    color=color,
                    opacity=0.82,
                    line=dict(color="#FFFFFF", width=0.8),
                ),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]} (%{customdata[1]})</b><br>"
                    f"Continent: {cont}<br>"
                    "Athletes: %{x:,} · Medals: %{y:,} "
                    "(%{customdata[2]}G / %{customdata[3]}S / %{customdata[4]}B)<br>"
                    "Efficiency: %{customdata[5]:.3f} medals/athlete"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=_chart_title("Delegation Efficiency — Medals vs. Athletes Sent (size = Gold)"),
        template="plotly_white",
        xaxis=dict(
            title=dict(text="Athletes Sent", font=dict(size=9, color="#64748B")),
            gridcolor="#EEF2F6",
            zeroline=False,
            rangemode="tozero",
            tickfont=dict(size=8.8, color="#64748B"),
        ),
        yaxis=dict(
            title=dict(text="Official Medals", font=dict(size=9, color="#64748B")),
            gridcolor="#EEF2F6",
            zeroline=False,
            rangemode="tozero",
            tickfont=dict(size=8.8, color="#64748B"),
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(255,255,255,0.8)",
            font=dict(size=8.0, color="#475569"),
            itemsizing="constant",
        ),
        height=CHART_HEIGHT,
        margin=dict(l=40, r=12, t=28, b=28),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Segoe UI, Inter, sans-serif"),
    )
    return fig


def plot_medal_distribution_donut(
    filtered: dict[str, Any], mode: str = "tier"
) -> go.Figure:
    """Bottom-Left: compact donut switchable between Medal Tier and Continent."""
    med = filtered["medals"]
    if med.empty:
        return _empty_figure("Medal Distribution", "No medals match current selection")

    total = int(len(med))
    if mode == "continent":
        counts = med["continent"].value_counts()
        labels = [str(c) for c in counts.index.tolist()]
        values = [int(v) for v in counts.values.tolist()]
        colors = [CONTINENT_COLORS.get(lbl, "#64748B") for lbl in labels]
        short_labels = [lbl.replace(" / Special", "").replace("North America", "N. Amer").replace("South America", "S. Amer") for lbl in labels]
        headline = "Medals by Continent"
    else:
        counts = med["medal_type"].value_counts()
        raw_labels = [m for m in ALL_MEDAL_TYPES if counts.get(m, 0) > 0]
        values = [int(counts[m]) for m in raw_labels]
        colors = [MEDAL_COLORS[m] for m in raw_labels]
        short_labels = [m.replace(" Medal", "") for m in raw_labels]
        headline = "Medal Share by Tier"

    fig = go.Figure(
        data=[
            go.Pie(
                labels=short_labels,
                values=values,
                hole=0.60,
                sort=False,
                direction="clockwise",
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=1.6)),
                textinfo="percent",
                textfont=dict(size=9.5, color="#FFFFFF"),
                insidetextorientation="horizontal",
                hovertemplate="<b>%{label}</b><br>%{value:,} medals (%{percent})<extra></extra>",
            )
        ]
    )
    fig.add_annotation(
        text=f"<b>{total:,}</b><br><span style='font-size:8.5px;color:#64748B'>Medals</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=16, color="#0F172A"),
    )
    fig.update_layout(
        title=_chart_title(headline),
        template="plotly_white",
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.01,
            xanchor="center",
            x=0.5,
            font=dict(size=8.2, color="#475569"),
        ),
        height=CHART_HEIGHT,
        margin=dict(l=6, r=6, t=28, b=24),
        paper_bgcolor="#FFFFFF",
        font=dict(family="Segoe UI, Inter, sans-serif"),
    )
    return fig


def plot_top_sports_medals(filtered: dict[str, Any], top_n: int = 12) -> go.Figure:
    """Bottom-Right: Top N sports by official medals stacked by Women / Men / Mixed."""
    med = filtered["medals"]
    if med.empty:
        return _empty_figure("Top Sports by Medals & Gender", "No medals in current selection")

    df = med.copy()
    df["gender_group"] = df["gender_label"].map(
        {"Women": "Women", "Men": "Men", "Mixed": "Mixed / Open", "Open": "Mixed / Open"}
    ).fillna("Mixed / Open")

    totals = df["discipline"].value_counts()
    top_sports = totals.head(top_n).index.tolist()
    sub = df[df["discipline"].isin(top_sports)]

    pivot = (
        sub.pivot_table(
            index="discipline",
            columns="gender_group",
            values="medal_type",
            aggfunc="count",
            fill_value=0,
        )
        .reindex(top_sports)
    )
    total_all = int(len(df))
    headline = f"Top {len(top_sports)} Sports by Official Medals & Gender"

    series_meta = [
        ("Women", "#0F5C6E"),
        ("Men", "#1E293B"),
        ("Mixed / Open", "#C59B27"),
    ]
    short_names = [
        s.replace("Artistic Gymnastics", "Art. Gymn.")
        .replace("Rhythmic Gymnastics", "Rhy. Gymn.")
        .replace("Trampoline Gymnastics", "Trampoline")
        .replace("Cycling Track", "Cyc. Track")
        .replace("Cycling Road", "Cyc. Road")
        .replace("Canoe Sprint", "Canoe Spr.")
        .replace("Canoe Slalom", "Canoe Slal.")
        .replace("Weightlifting", "Weightlift.")
        .replace("Table Tennis", "Table Ten.")
        .replace("Beach Volleyball", "Beach VB")
        for s in top_sports
    ]

    fig = go.Figure()
    sport_totals = pivot.sum(axis=1).astype(int).tolist()
    for label, color in series_meta:
        vals = pivot[label].astype(int).tolist() if label in pivot.columns else [0] * len(top_sports)
        if sum(vals) == 0:
            continue
        customdata = [
            (sp, tot, round(tot / total_all * 100.0, 1) if total_all > 0 else 0.0)
            for sp, tot in zip(top_sports, sport_totals)
        ]
        fig.add_trace(
            go.Bar(
                name=label,
                x=short_names,
                y=vals,
                marker=dict(color=color, line=dict(color="#FFFFFF", width=0.4)),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    f"{label}: " + "%{y:,}<br>"
                    "Sport Total: %{customdata[1]:,} (%{customdata[2]:.1f}% of scope)"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        barmode="stack",
        title=_chart_title(headline),
        template="plotly_white",
        xaxis=dict(
            title="",
            tickangle=-24,
            tickfont=dict(size=8.4, color="#334155"),
            showgrid=False,
        ),
        yaxis=dict(
            title="",
            gridcolor="#EEF2F6",
            zeroline=False,
            tickfont=dict(size=8.8, color="#64748B"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.97,
            xanchor="right",
            x=1.0,
            font=dict(size=8.5, color="#475569"),
        ),
        height=CHART_HEIGHT,
        margin=dict(l=30, r=10, t=28, b=46),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Segoe UI, Inter, sans-serif"),
    )
    return fig
