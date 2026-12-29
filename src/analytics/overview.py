"""Tab 1 Executive Overview — Inverted-pyramid KPIs, Standings, Daily/Cumulative/Format, Donut & Stars."""

import html
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from src.analytics.filters import (
    ALL_EVENT_FORMATS,
    ALL_MEDAL_TYPES,
    CONTINENT_COLORS,
    MEDAL_COLORS,
    PARIS_PALETTE,
    extract_unique_pipe_values,
)
from src.ui.chart_theme import (
    PLOTLY_FONT_FAMILY,
    apply_editorial_layout,
    make_empty_figure,
)
from src.ui.components import render_exec_table_html, render_kpi_cards_html

FORMAT_COLORS: dict[str, str] = {
    "Individual": "#0F766E",
    "Team": "#1E293B",
    "Pairs / Doubles": "#D97706",
}


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    word = singular if count == 1 else (plural or f"{singular}s")
    return f"{count:,} {word}"


def _empty_figure(
    headline: str,
    height: int | None = 300,
    message: str = "No data matches current filters",
) -> go.Figure:
    return make_empty_figure(headline, height=height, message=message)


def compute_overview_kpis(filtered: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute the 5 executive KPI cards for Executive Overview."""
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
        parity_delta = female_pct - 50.0
        med_age = ath["age"].median()
        age_txt = f"Median age {med_age:.1f} yrs" if pd.notna(med_age) else "Age N/A"
        ath_sub = f"{female_pct:.1f}% female ({parity_delta:+.1f}pp vs 50%) · {age_txt}"
        ath_chip, ath_tone = f"{female_pct:.1f}% F", "teal"
    else:
        ath_sub = "No matching athletes"
        ath_chip, ath_tone = "—", "neutral"

    # 2. Countries (NOCs)
    n_countries = int(len(cty))
    medalling_nocs = int((cty["total_medals"] > 0).sum()) if n_countries > 0 else 0
    if n_countries > 0:
        med_pct = medalling_nocs / n_countries * 100.0
        cty_sub = f"{medalling_nocs:,} won at least 1 medal ({med_pct:.1f}%)"
        cty_chip, cty_tone = f"{med_pct:.0f}% won", "teal" if medalling_nocs > 0 else "neutral"
    else:
        cty_sub = "No matching NOCs"
        cty_chip, cty_tone = "—", "neutral"

    # 3. Official Medals (event-level, never double-counts team medals)
    n_medals = int(len(med))
    gold = int((med["medal_type"] == "Gold Medal").sum()) if n_medals > 0 else 0
    silver = int((med["medal_type"] == "Silver Medal").sum()) if n_medals > 0 else 0
    bronze = int((med["medal_type"] == "Bronze Medal").sum()) if n_medals > 0 else 0
    med_sub = f"{gold:,} Gold · {silver:,} Silver · {bronze:,} Bronze"
    med_chip, med_tone = f"{gold:,} Gold", "gold" if gold > 0 else "neutral"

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
    sports_chip, sports_tone = f"{n_venues} venues", "neutral"

    # 5. Events & Sessions
    if af["is_geo_filtered"]:
        n_events = len(extract_unique_pipe_values(ath["events"])) if n_athletes > 0 else 0
    else:
        n_events = int(len(events))
    total_sessions = int(len(sch))
    finished_sessions = int((sch["status"] == "FINISHED").sum()) if not sch.empty else 0
    pct_done = (finished_sessions / total_sessions * 100.0) if total_sessions > 0 else 0.0
    events_sub = f"{finished_sessions:,} finished sessions ({pct_done:.1f}%)"
    events_chip, events_tone = f"{pct_done:.0f}% done", "teal" if pct_done >= 95 else "neutral"

    return [
        {"key": "athletes", "title": "Athletes", "value": n_athletes, "value_fmt": f"{n_athletes:,}", "subtitle": ath_sub, "chip": ath_chip, "chip_tone": ath_tone},
        {"key": "countries", "title": "Countries (NOCs)", "value": n_countries, "value_fmt": f"{n_countries:,}", "subtitle": cty_sub, "chip": cty_chip, "chip_tone": cty_tone},
        {"key": "medals", "title": "Official Medals", "value": n_medals, "value_fmt": f"{n_medals:,}", "subtitle": med_sub, "chip": med_chip, "chip_tone": med_tone},
        {"key": "sports", "title": "Sports", "value": n_sports, "value_fmt": f"{n_sports:,}", "subtitle": sports_sub, "chip": sports_chip, "chip_tone": sports_tone},
        {"key": "events", "title": "Events", "value": n_events, "value_fmt": f"{n_events:,}", "subtitle": events_sub, "chip": events_chip, "chip_tone": events_tone},
    ]


def plot_top_countries_medals(
    filtered: dict[str, Any], top_n: int = 10, sort_by: str = "olympic", height: int | None = 370
) -> go.Figure:
    """Top 10 Medal Standings with guaranteed array re-sort between Gold-First and Total."""
    cty = filtered["countries_summary"]
    medalling = cty[cty["total_medals"] > 0].copy()

    if medalling.empty:
        return _empty_figure("Top 10 Medal Standings", height=height, message="No medals awarded in current selection")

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

    # Reverse for horizontal bars so #1 sits at the top of the y-axis
    top_df = medalling.head(top_n).copy().iloc[::-1]

    def _label_country(name: str, code: str) -> str:
        clean = str(name)
        if len(clean) > 18:
            clean = clean[:17].rstrip() + "…"
        return f"{clean} ({code})"

    y_labels = [_label_country(r.country, r.country_code) for r in top_df.itertuples(index=False)]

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
                top_df["country_code"].astype(str),
                top_df["medal_rank"].fillna(0).astype(int),
                top_df["total_medals"].astype(int),
                top_df["total_athletes"].astype(int),
                (top_df["medals_per_athlete"].fillna(0.0) * 100.0).round(1),
            )
        )
        fig.add_trace(
            go.Bar(
                name=short,
                y=y_labels,
                x=top_df[col].astype(int).tolist(),
                orientation="h",
                marker=dict(color=MEDAL_COLORS[medal_label], line=dict(color="#FFFFFF", width=0.6)),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]} (%{customdata[1]})</b><br>"
                    f"{short}: " + "%{x:,} · Total: %{customdata[3]:,} (Rank #%{customdata[2]})<br>"
                    "Athletes: %{customdata[4]:,} · ROI: %{customdata[5]:.1f} medals / 100 ath"
                    "<extra></extra>"
                ),
            )
        )

    max_total = int(top_df["total_medals"].max())
    fig.add_trace(
        go.Scatter(
            x=(top_df["total_medals"].astype(int) + max(max_total * 0.025, 0.2)).tolist(),
            y=y_labels,
            mode="text",
            text=[f"<b>{int(t)}</b>" for t in top_df["total_medals"]],
            textposition="middle right",
            textfont=dict(size=10.5, color="#0F172A", family=PLOTLY_FONT_FAMILY),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    apply_editorial_layout(
        fig,
        height=height,
        show_top_legend=True,
        barmode="stack",
        bargap=0.28,
        margin=dict(l=10, r=38, t=36, b=28),
        xaxis=dict(
            title=dict(text="Official Medals", font=dict(size=10.5, color="#64748B")),
            range=[0, max_total * 1.18 + 1],
            gridcolor="#EDF2F7",
            zeroline=False,
            tickfont=dict(size=10.5, color="#64748B"),
        ),
        yaxis=dict(
            title="",
            showgrid=False,
            categoryorder="array",
            categoryarray=y_labels,
            tickfont=dict(size=11, color="#0F172A"),
            automargin=True,
        ),
    )
    return fig


def plot_daily_medals_or_format(
    filtered: dict[str, Any], mode: str = "daily", height: int | None = 370
) -> go.Figure:
    """Daily stacked bars, Cumulative medal pace curve, or Solo vs. Team format split."""
    med = filtered["medals"]
    if med.empty:
        title_map = {
            "daily": "Daily Medals Awarded",
            "cumulative": "Cumulative Medal Pace",
            "format": "Solo vs. Team Medal Split",
        }
        return _empty_figure(title_map.get(mode, "Daily Medals Awarded"), height=height)

    if mode == "format":
        cty = filtered["countries_summary"]
        top_nocs = cty[cty["total_medals"] > 0].head(10)["country_code"].astype(str).tolist()
        sub = med[med["country_code"].isin(top_nocs)]
        if sub.empty:
            return _empty_figure("Solo vs. Team Medal Split", height=height)

        pivot = (
            sub.pivot_table(
                index="country_code",
                columns="event_format",
                values="medal_type",
                aggfunc="count",
                fill_value=0,
            )
            .reindex(top_nocs)
            .iloc[::-1]
        )
        totals = pivot.sum(axis=1).replace(0, 1)
        pct_df = pivot.div(totals, axis=0) * 100.0
        y_labels = [str(c) for c in pivot.index.tolist()]

        fig = go.Figure()
        for fmt in ALL_EVENT_FORMATS:
            if fmt not in pivot.columns or pivot[fmt].sum() == 0:
                continue
            raw_vals = pivot[fmt].astype(int).tolist()
            pct_vals = pct_df[fmt].round(1).tolist()
            fig.add_trace(
                go.Bar(
                    name=fmt.replace("Pairs / Doubles", "Pairs"),
                    y=y_labels,
                    x=pct_vals,
                    orientation="h",
                    marker=dict(color=FORMAT_COLORS[fmt], line=dict(color="#FFFFFF", width=0.5)),
                    customdata=list(zip(raw_vals, totals.astype(int).tolist())),
                    hovertemplate=(
                        "<b>%{y}</b> — " + fmt + "<br>"
                        "%{x:.1f}% (%{customdata[0]} of %{customdata[1]} medals)<extra></extra>"
                    ),
                )
            )
        apply_editorial_layout(
            fig,
            height=height,
            show_top_legend=True,
            barmode="stack",
            bargap=0.28,
            margin=dict(l=38, r=18, t=36, b=30),
            xaxis=dict(
                title=dict(text="Share of Medals (%)", font=dict(size=10.5, color="#64748B")),
                range=[0, 100],
                tickvals=[0, 20, 40, 60, 80, 100],
                ticktext=["0%", "20%", "40%", "60%", "80%", "100%"],
                gridcolor="#EDF2F7",
                tickfont=dict(size=10.5, color="#64748B"),
            ),
            yaxis=dict(
                showgrid=False,
                categoryorder="array",
                categoryarray=y_labels,
                tickfont=dict(size=10.5, color="#0F172A"),
                automargin=True,
            ),
        )
        return fig

    dated = med[med["medal_date"].notna()].copy()
    if dated.empty:
        return _empty_figure("Daily Medals Awarded", height=height)

    all_days = pd.date_range(dated["medal_date"].min(), dated["medal_date"].max(), freq="D")
    pivot = (
        dated.pivot_table(
            index="medal_date",
            columns="medal_type",
            values="event",
            aggfunc="count",
            fill_value=0,
        )
        .reindex(all_days, fill_value=0)
    )

    if mode == "cumulative":
        cum = pivot.cumsum()
        cum_total = cum.sum(axis=1)
        fig = go.Figure()
        for medal_label in ALL_MEDAL_TYPES:
            if medal_label not in cum.columns or cum[medal_label].max() == 0:
                continue
            short = medal_label.replace(" Medal", "")
            vals = cum[medal_label].astype(int).tolist()
            fig.add_trace(
                go.Scatter(
                    name=short,
                    x=all_days,
                    y=vals,
                    mode="lines+markers",
                    line=dict(color=MEDAL_COLORS[medal_label], width=2.2),
                    marker=dict(size=5),
                    hovertemplate=f"<b>%{{x|%b %d}}</b><br>Cumulative {short}: %{{y:,}}<extra></extra>",
                )
            )
        tot_vals = cum_total.astype(int).tolist()
        fig.add_trace(
            go.Scatter(
                name="Total",
                x=all_days,
                y=tot_vals,
                mode="lines+markers",
                line=dict(color="#0F172A", width=2.5, dash="dash"),
                marker=dict(size=5, color="#0F172A"),
                fill="tozeroy",
                fillcolor="rgba(15, 23, 42, 0.05)",
                hovertemplate="<b>%{x|%b %d}</b><br>Cumulative Total: %{y:,}<extra></extra>",
            )
        )
        final_tot = tot_vals[-1] if tot_vals else 0
        if tot_vals:
            fig.add_annotation(
                x=all_days[-1],
                y=final_tot,
                text=f"<b>{final_tot:,}</b>",
                showarrow=False,
                xshift=-4,
                yshift=12,
                xanchor="right",
                font=dict(size=10.5, color="#0F172A"),
            )
        apply_editorial_layout(
            fig,
            height=height,
            show_top_legend=True,
            margin=dict(l=40, r=20, t=36, b=30),
            xaxis=dict(
                title="",
                tickformat="%b %d",
                showgrid=False,
                linecolor="#E2E8F0",
                tickfont=dict(size=10.5, color="#64748B"),
            ),
            yaxis=dict(
                title=dict(text="Cumulative Medals", font=dict(size=10.5, color="#64748B")),
                range=[0, max(final_tot * 1.15, 5)],
                gridcolor="#EDF2F7",
                zeroline=False,
                tickfont=dict(size=10.5, color="#64748B"),
            ),
        )
        return fig

    # Default: Daily stacked bars
    day_totals = pivot.sum(axis=1)
    peak_day = day_totals.idxmax()
    peak_val = int(day_totals.max())

    fig = go.Figure()
    for medal_label in ALL_MEDAL_TYPES:
        vals = pivot[medal_label].astype(int).tolist() if medal_label in pivot.columns else [0] * len(all_days)
        if sum(vals) == 0:
            continue
        short = medal_label.replace(" Medal", "")
        fig.add_trace(
            go.Bar(
                name=short,
                x=all_days,
                y=vals,
                marker=dict(color=MEDAL_COLORS[medal_label], line=dict(color="#FFFFFF", width=0.4)),
                hovertemplate=f"<b>%{{x|%b %d}}</b><br>{short}: %{{y:,}}<extra></extra>",
            )
        )

    fig.add_annotation(
        x=peak_day,
        y=peak_val,
        text=f"<b>Peak {peak_val}</b>",
        showarrow=False,
        yshift=10,
        font=dict(size=10, color="#0F172A"),
    )

    apply_editorial_layout(
        fig,
        height=height,
        show_top_legend=True,
        barmode="stack",
        bargap=0.22,
        margin=dict(l=38, r=14, t=36, b=30),
        xaxis=dict(
            title="",
            tickformat="%b %d",
            showgrid=False,
            linecolor="#E2E8F0",
            tickfont=dict(size=10.5, color="#64748B"),
        ),
        yaxis=dict(
            title=dict(text="Medals Awarded", font=dict(size=10.5, color="#64748B")),
            range=[0, peak_val * 1.24 + 2],
            gridcolor="#EDF2F7",
            zeroline=False,
            tickfont=dict(size=10.5, color="#64748B"),
        ),
    )
    return fig


def plot_medal_distribution_donut(
    filtered: dict[str, Any], mode: str = "tier", height: int | None = 340
) -> go.Figure:
    """Crisp donut switchable across Tier / Continent / Format with unclipped legend."""
    med = filtered["medals"]
    if med.empty:
        return _empty_figure("Medal Share", height=height, message="No medals match selection")

    total = int(len(med))
    if mode == "continent":
        counts = med["continent"].value_counts()
        labels = [str(c) for c in counts.index.tolist()]
        values = [int(v) for v in counts.values.tolist()]
        colors = [CONTINENT_COLORS.get(lbl, "#64748B") for lbl in labels]
        short_labels = [
            lbl.replace(" / Special", "").replace("North America", "N. America").replace("South America", "S. America")
            for lbl in labels
        ]
    elif mode == "format":
        counts = med["event_format"].value_counts()
        raw_labels = [f for f in ALL_EVENT_FORMATS if counts.get(f, 0) > 0]
        values = [int(counts[f]) for f in raw_labels]
        colors = [FORMAT_COLORS[f] for f in raw_labels]
        short_labels = [f.replace("Pairs / Doubles", "Pairs") for f in raw_labels]
    else:
        counts = med["medal_type"].value_counts()
        raw_labels = [m for m in ALL_MEDAL_TYPES if counts.get(m, 0) > 0]
        values = [int(counts[m]) for m in raw_labels]
        colors = [MEDAL_COLORS[m] for m in raw_labels]
        short_labels = [m.replace(" Medal", "") for m in raw_labels]

    fig = go.Figure(
        data=[
            go.Pie(
                labels=short_labels,
                values=values,
                hole=0.60,
                sort=False,
                direction="clockwise",
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                textinfo="percent",
                textfont=dict(size=10.5, color="#FFFFFF", family=PLOTLY_FONT_FAMILY),
                insidetextorientation="horizontal",
                hovertemplate="<b>%{label}</b><br>%{value:,} medals (%{percent})<extra></extra>",
            )
        ]
    )
    fig.add_annotation(
        text=f"<b>{total:,}</b><br><span style='font-size:10px;color:#64748B'>Medals</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=20, color="#0F172A", family=PLOTLY_FONT_FAMILY),
    )
    apply_editorial_layout(
        fig,
        height=height,
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.04,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=10.5, color="#475569"),
        ),
        margin=dict(l=12, r=12, t=12, b=52),
    )
    return fig


def render_top_stars_table_html(filtered: dict[str, Any], top_n: int = 10) -> str:
    """Full-width executive Top Multi-Medal Stars table (pinned Athlete, zero clipping)."""
    am = filtered["athlete_medals"]
    if am.empty:
        return render_exec_table_html(
            [], [], empty_msg="No medallists match the current filter selection."
        )

    agg = (
        am.assign(
            gold=(am["medal_type"] == "Gold Medal").astype(int),
            silver=(am["medal_type"] == "Silver Medal").astype(int),
            bronze=(am["medal_type"] == "Bronze Medal").astype(int),
        )
        .groupby(["athlete_code", "name", "country_code", "primary_discipline"], as_index=False)
        .agg(
            gold=("gold", "sum"),
            silver=("silver", "sum"),
            bronze=("bronze", "sum"),
            total=("medal_type", "size"),
        )
        .sort_values(
            ["total", "gold", "silver", "bronze", "name"],
            ascending=[False, False, False, False, True],
        )
        .head(top_n)
    )

    def _pill(count: int, cls: str) -> str:
        if count <= 0:
            return '<span class="cell-muted">&mdash;</span>'
        return f'<span class="m-pill {cls}">{count}</span>'

    headers = [
        {"label": "#", "align": "right", "width": "30px"},
        {"label": "Athlete", "pin": True, "min_w": "134px"},
        {"label": "NOC", "min_w": "44px"},
        {"label": "Sport", "min_w": "96px"},
        {"label": "Gold", "align": "right", "min_w": "42px"},
        {"label": "Silver", "align": "right", "min_w": "44px"},
        {"label": "Bronze", "align": "right", "min_w": "48px"},
        {"label": "Total", "align": "right", "min_w": "44px"},
    ]
    rows = []
    for rank, r in enumerate(agg.itertuples(index=False), start=1):
        rows.append(
            [
                {"text": str(rank), "class": "cell-muted"},
                {"text": str(r.name), "class": "cell-strong"},
                {"text": str(r.country_code), "class": "cell-noc"},
                {"text": str(r.primary_discipline), "class": "cell-sport"},
                {"html": _pill(int(r.gold), "m-g")},
                {"html": _pill(int(r.silver), "m-s")},
                {"html": _pill(int(r.bronze), "m-b")},
                {"html": f"<strong>{int(r.total)}</strong>"},
            ]
        )

    return render_exec_table_html(
        headers,
        rows,
        meta_text=f"Top {len(rows)} multi-medal athletes (includes team & relay medals)",
        max_height_px=460,
    )


__all__ = [
    "FORMAT_COLORS",
    "compute_overview_kpis",
    "plot_daily_medals_or_format",
    "plot_medal_distribution_donut",
    "plot_top_countries_medals",
    "render_kpi_cards_html",
    "render_top_stars_table_html",
]
