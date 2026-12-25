"""Tab 1 Executive Overview — Layout A (3-Panel Hero): KPIs, Standings, Daily/Format, Donut & Stars."""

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

FORMAT_COLORS: dict[str, str] = {
    "Individual": "#0F5C6E",
    "Team": "#1E293B",
    "Pairs / Doubles": "#C59B27",
}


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


def _empty_figure(headline: str, height: int = 198, message: str = "No data matches current filters") -> go.Figure:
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
        height=height,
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
        {"key": "athletes", "title": "Athletes", "value": n_athletes, "value_fmt": f"{n_athletes:,}", "subtitle": ath_sub},
        {"key": "countries", "title": "Countries (NOCs)", "value": n_countries, "value_fmt": f"{n_countries:,}", "subtitle": cty_sub},
        {"key": "medals", "title": "Official Medals", "value": n_medals, "value_fmt": f"{n_medals:,}", "subtitle": med_sub},
        {"key": "sports", "title": "Sports", "value": n_sports, "value_fmt": f"{n_sports:,}", "subtitle": sports_sub},
        {"key": "events", "title": "Events", "value": n_events, "value_fmt": f"{n_events:,}", "subtitle": events_sub},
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
        cards_html.append(
            f"""
            <div style="
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-top: 2.5px solid {accent};
                border-radius: 3px;
                padding: 5px 10px;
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
                ">{html.escape(str(kpi['title']))}</div>
                <div style="
                    font-size: 19px;
                    font-weight: 700;
                    line-height: 1.08;
                    color: #0F172A;
                    font-variant-numeric: tabular-nums;
                    margin-bottom: 2px;
                ">{html.escape(str(kpi['value_fmt']))}</div>
                <div style="
                    font-size: 9.5px;
                    color: #64748B;
                    white-space: nowrap;
                    overflow: hidden;
                    text-overflow: ellipsis;
                ">{html.escape(str(kpi['subtitle']))}</div>
            </div>
            """
        )
    return (
        '<div style="display:grid;grid-template-columns:repeat(5,minmax(0,1fr));gap:8px;margin:0;'
        'font-family:Segoe UI,Inter,system-ui,sans-serif;">'
        + "".join(cards_html)
        + "</div>"
    )


def plot_top_countries_medals(
    filtered: dict[str, Any], top_n: int = 10, sort_by: str = "olympic", height: int = 414
) -> go.Figure:
    """Layout A Left Hero: Spacious Top 10 Medal Standings with full country names."""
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

    top_df = medalling.head(top_n).copy().iloc[::-1]
    leader = medalling.iloc[0]

    def _short_country(name: str, code: str) -> str:
        clean = str(name)
        if len(clean) > 15:
            clean = clean[:14].rstrip() + "…"
        return f"{clean} ({code})"

    y_labels = [_short_country(r.country, r.country_code) for r in top_df.itertuples(index=False)]
    headline = f"Top {len(top_df)} Medal Standings — {leader['country']} #1 ({int(leader['total_medals']):,})"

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
                top_df["medals_per_athlete"].astype(float),
            )
        )
        fig.add_trace(
            go.Bar(
                name=short,
                y=y_labels,
                x=top_df[col].astype(int),
                orientation="h",
                marker=dict(color=MEDAL_COLORS[medal_label], line=dict(color="#FFFFFF", width=0.6)),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]} (%{customdata[1]})</b><br>"
                    f"{short}: " + "%{x:,} · Total: %{customdata[3]:,} (#%{customdata[2]})<br>"
                    "Athletes: %{customdata[4]:,} · Rate: %{customdata[5]:.3f}/athlete"
                    "<extra></extra>"
                ),
            )
        )

    max_total = int(top_df["total_medals"].max())
    fig.add_trace(
        go.Scatter(
            x=top_df["total_medals"].astype(int) + max(max_total * 0.02, 0.15),
            y=y_labels,
            mode="text",
            text=[f"<b>{int(t)}</b>" for t in top_df["total_medals"]],
            textposition="middle right",
            textfont=dict(size=9.5, color="#1E293B"),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    fig.update_layout(
        barmode="stack",
        bargap=0.28,
        title=_chart_title(headline),
        template="plotly_white",
        xaxis=dict(
            title="",
            range=[0, max_total * 1.15 + 0.6],
            gridcolor="#EEF2F6",
            zeroline=False,
            tickfont=dict(size=9.5, color="#64748B"),
        ),
        yaxis=dict(
            title="",
            showgrid=False,
            tickfont=dict(size=9.5, color="#1E293B"),
            automargin=True,
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.09,
            xanchor="center",
            x=0.5,
            font=dict(size=9.5, color="#475569"),
        ),
        height=height,
        margin=dict(l=8, r=20, t=34, b=36),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Segoe UI, Inter, sans-serif"),
    )
    return fig


def plot_daily_medals_or_format(
    filtered: dict[str, Any], mode: str = "daily", height: int = 198
) -> go.Figure:
    """Layout A Top-Right: Daily Medals Awarded (#5) OR Solo vs. Team Format Mix (#8)."""
    med = filtered["medals"]
    if med.empty:
        title = "Daily Medals Awarded" if mode == "daily" else "Solo vs. Team Medal Split"
        return _empty_figure(title, height=height)

    if mode == "format":
        cty = filtered["countries_summary"]
        top_nocs = cty[cty["total_medals"] > 0].head(8)["country_code"].astype(str).tolist()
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
        fig.update_layout(
            barmode="stack",
            bargap=0.26,
            title=_chart_title(f"Solo vs. Team Share — Top {len(y_labels)} Nations (%)"),
            template="plotly_white",
            xaxis=dict(
                range=[0, 100],
                ticksuffix="%",
                gridcolor="#EEF2F6",
                tickfont=dict(size=8.8, color="#64748B"),
            ),
            yaxis=dict(showgrid=False, tickfont=dict(size=9, color="#1E293B")),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.16,
                xanchor="center",
                x=0.5,
                font=dict(size=8.6, color="#475569"),
            ),
            height=height,
            margin=dict(l=38, r=14, t=30, b=36),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(family="Segoe UI, Inter, sans-serif"),
        )
        return fig

    # Default: #5 Daily Medals Awarded (Jul 27 – Aug 11) with peak-day callout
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
    day_totals = pivot.sum(axis=1)
    peak_day = day_totals.idxmax()
    peak_val = int(day_totals.max())
    headline = f"Daily Medals Awarded — Peak: {peak_day.strftime('%b %d')} ({peak_val} medals)"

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
        text=f"<b>{peak_val}</b>",
        showarrow=False,
        yshift=8,
        font=dict(size=8.8, color="#0F172A"),
    )

    fig.update_layout(
        barmode="stack",
        bargap=0.2,
        title=_chart_title(headline),
        template="plotly_white",
        xaxis=dict(
            title="",
            tickformat="%b %d",
            showgrid=False,
            linecolor="#CBD5E1",
            tickfont=dict(size=8.5, color="#64748B"),
        ),
        yaxis=dict(
            title="",
            range=[0, peak_val * 1.24 + 1],
            gridcolor="#EEF2F6",
            zeroline=False,
            tickfont=dict(size=8.8, color="#64748B"),
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.19,
            xanchor="center",
            x=0.5,
            font=dict(size=8.6, color="#475569"),
        ),
        height=height,
        margin=dict(l=30, r=12, t=30, b=36),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Segoe UI, Inter, sans-serif"),
    )
    return fig


def plot_medal_distribution_donut(
    filtered: dict[str, Any], mode: str = "tier", height: int = 198
) -> go.Figure:
    """Layout A Bottom-Right-Left [Rubric]: Donut switchable across Tier / Continent / Format."""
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
            lbl.replace(" / Special", "").replace("North America", "N.Am").replace("South America", "S.Am")
            for lbl in labels
        ]
        headline = "By Continent"
    elif mode == "format":
        counts = med["event_format"].value_counts()
        raw_labels = [f for f in ALL_EVENT_FORMATS if counts.get(f, 0) > 0]
        values = [int(counts[f]) for f in raw_labels]
        colors = [FORMAT_COLORS[f] for f in raw_labels]
        short_labels = [f.replace("Pairs / Doubles", "Pairs") for f in raw_labels]
        headline = "By Format"
    else:
        counts = med["medal_type"].value_counts()
        raw_labels = [m for m in ALL_MEDAL_TYPES if counts.get(m, 0) > 0]
        values = [int(counts[m]) for m in raw_labels]
        colors = [MEDAL_COLORS[m] for m in raw_labels]
        short_labels = [m.replace(" Medal", "") for m in raw_labels]
        headline = "Medal Share"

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
                textfont=dict(size=9.2, color="#FFFFFF"),
                insidetextorientation="horizontal",
                hovertemplate="<b>%{label}</b><br>%{value:,} medals (%{percent})<extra></extra>",
            )
        ]
    )
    fig.add_annotation(
        text=f"<b>{total:,}</b><br><span style='font-size:8px;color:#64748B'>Medals</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=15, color="#0F172A"),
    )
    fig.update_layout(
        title=_chart_title(headline),
        template="plotly_white",
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.02,
            xanchor="center",
            x=0.5,
            font=dict(size=8.0, color="#475569"),
        ),
        height=height,
        margin=dict(l=4, r=4, t=28, b=26),
        paper_bgcolor="#FFFFFF",
        font=dict(family="Segoe UI, Inter, sans-serif"),
    )
    return fig


def render_top_stars_table_html(filtered: dict[str, Any], top_n: int = 6) -> str:
    """Layout A Bottom-Right-Right: Compact Power BI Top Multi-Medal Stars leaderboard."""
    am = filtered["athlete_medals"]
    if am.empty:
        return (
            '<div class="stars-card">'
            '<div class="stars-title">Top Multi-Medal Stars</div>'
            '<div style="font-size:10.5px;color:#64748B;padding:20px 0;text-align:center;">'
            "No medallists match the current slicer selection."
            "</div></div>"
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

    rows_html = []
    for rank, r in enumerate(agg.itertuples(index=False), start=1):
        name = html.escape(str(r.name))
        if len(name) > 19:
            name = name[:18].rstrip() + "…"
        sport = (
            str(r.primary_discipline)
            .replace("Artistic Gymnastics", "Art. Gymn.")
            .replace("Rhythmic Gymnastics", "Rhy. Gymn.")
            .replace("Trampoline Gymnastics", "Trampoline")
            .replace("Cycling Track", "Cyc. Track")
            .replace("Canoe Sprint", "Canoe Spr.")
            .replace("Table Tennis", "Table Ten.")
        )
        rows_html.append(
            f"""
            <tr>
                <td class="num muted">{rank}</td>
                <td class="ath-name">{name}</td>
                <td class="noc">{html.escape(str(r.country_code))}</td>
                <td class="sport">{html.escape(sport)}</td>
                <td class="num"><span class="m-pill m-g">{int(r.gold)}</span></td>
                <td class="num"><span class="m-pill m-s">{int(r.silver)}</span></td>
                <td class="num"><span class="m-pill m-b">{int(r.bronze)}</span></td>
                <td class="num tot">{int(r.total)}</td>
            </tr>
            """
        )

    return f"""
    <div class="stars-card">
        <div class="stars-head">
            <span class="stars-title">Top Multi-Medal Stars</span>
            <span class="stars-sub">Athlete-level medals</span>
        </div>
        <table class="stars-table">
            <thead>
                <tr>
                    <th class="num">#</th>
                    <th>Athlete</th>
                    <th>NOC</th>
                    <th>Sport</th>
                    <th class="num">G</th>
                    <th class="num">S</th>
                    <th class="num">B</th>
                    <th class="num">Tot</th>
                </tr>
            </thead>
            <tbody>{"".join(rows_html)}</tbody>
        </table>
    </div>
    """
