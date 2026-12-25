"""Tab 1 executive analytics: 5 flat KPI cards, dynamic findings summary, and compact Plotly visuals."""

import html
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from src.analytics.filters import (
    ALL_MEDAL_TYPES,
    MEDAL_COLORS,
    PARIS_PALETTE,
    extract_unique_pipe_values,
    format_filter_badge,
)


def _plural(count: int, singular: str, plural: str | None = None) -> str:
    word = singular if count == 1 else (plural or f"{singular}s")
    return f"{count:,} {word}"


def _chart_title(headline: str, subtitle: str) -> dict[str, Any]:
    return dict(
        text=(
            f"<b>{headline}</b>"
            f"<br><span style='font-size:10px;color:#64748B;font-weight:400'>{subtitle}</span>"
        ),
        x=0.01,
        xanchor="left",
        y=0.95,
        yanchor="top",
        font=dict(size=12.5, color=PARIS_PALETTE["navy"], family="Segoe UI, Inter, sans-serif"),
    )


def _empty_figure(headline: str, subtitle: str = "No matching data for current slicers") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=subtitle,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=11.5, color=PARIS_PALETTE["muted"]),
    )
    fig.update_layout(
        title=_chart_title(headline, subtitle),
        template="plotly_white",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        height=226,
        margin=dict(l=16, r=16, t=44, b=16),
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
        age_txt = f"Median {med_age:.1f} yrs" if pd.notna(med_age) else "Age N/A"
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
    if not af["is_geo_filtered"] and not af["is_sport_filtered"]:
        n_sports = int(events["sport"].nunique())
        n_venues = int(len(filtered["venues_coords"]))
    else:
        n_sports = len(filtered["active_disciplines"])
        n_venues = int(sch["venue_canonical"].dropna().nunique())
        if n_venues == 0 and not res.empty:
            n_venues = int(res["venue_canonical"].dropna().nunique())
    n_teams = int(len(teams))
    sports_sub = f"{_plural(n_venues, 'venue')} · {_plural(n_teams, 'active team')}"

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
    """Render 5 flat, executive Power BI KPI cards locked to a single row."""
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
                padding: 9px 13px 8px 13px;
                min-width: 0;
            ">
                <div style="
                    font-size: 9.5px;
                    font-weight: 700;
                    letter-spacing: 0.05em;
                    text-transform: uppercase;
                    color: #64748B;
                    white-space: nowrap;
                    overflow: hidden;
                    text-overflow: ellipsis;
                    margin-bottom: 3px;
                ">{title}</div>
                <div style="
                    font-size: 22px;
                    font-weight: 700;
                    line-height: 1.1;
                    color: #0F172A;
                    font-variant-numeric: tabular-nums;
                    margin-bottom: 3px;
                ">{value}</div>
                <div style="
                    font-size: 10px;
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
        "gap: 10px;"
        "margin: 0;"
        'font-family: Segoe UI, Inter, system-ui, sans-serif;">'
        + "".join(cards_html)
        + "</div>"
    )


def render_executive_summary_html(filtered: dict[str, Any]) -> str:
    """Power BI Board Summary card with 5 live-computed key findings for the current scope."""
    ath = filtered["athletes"]
    cty = filtered["countries_summary"]
    med = filtered["medals"]
    badge = html.escape(format_filter_badge(filtered["active_filters"]))

    if ath.empty and med.empty:
        return f"""
        <div class="exec-summary-card">
            <div class="exec-summary-head">
                <div class="exec-summary-title">Executive Summary: Key Findings</div>
                <div class="exec-summary-sub">Scope: {badge}</div>
            </div>
            <p style="font-size:11.5px;color:#64748B;margin:14px 0;">
                No athletes or medals match the active slicer selection. Click <b>Reset</b> to restore all Paris 2024 data.
            </p>
        </div>
        """

    items: list[str] = []

    # 1. Medal leader
    medalling = cty[cty["total_medals"] > 0]
    if not medalling.empty:
        top = medalling.iloc[0]
        total_m = int(len(med))
        share = (int(top["total_medals"]) / total_m * 100.0) if total_m > 0 else 0.0
        items.append(
            f"<b>Medal leader:</b> {html.escape(str(top['country']))} ({top['country_code']}) leads "
            f"with <b>{int(top['total_medals']):,}</b> medals ({int(top['gold'])}G · {int(top['silver'])}S · "
            f"{int(top['bronze'])}B), capturing <b>{share:.1f}%</b> of scope medals."
        )
    else:
        items.append("<b>Medal leader:</b> No medals awarded within the current medal/filter selection.")

    # 2. Highest efficiency
    eff_pool = cty[(cty["total_medals"] > 0) & (cty["total_athletes"] >= 10)]
    if eff_pool.empty:
        eff_pool = cty[(cty["total_medals"] > 0) & (cty["total_athletes"] > 0)]
    if not eff_pool.empty:
        eff = eff_pool.sort_values(
            ["medals_per_athlete", "total_medals"], ascending=[False, False]
        ).iloc[0]
        items.append(
            f"<b>Medal efficiency:</b> {html.escape(str(eff['country']))} ({eff['country_code']}) converts "
            f"highest at <b>{float(eff['medals_per_athlete']):.2f}</b> medals/athlete "
            f"({int(eff['total_medals'])} medals across {int(eff['total_athletes'])} athletes)."
        )
    else:
        items.append("<b>Medal efficiency:</b> Requires at least 1 medalling delegation in scope.")

    # 3. Gender parity & age
    if not ath.empty:
        f_pct = float((ath["gender"] == "Female").mean() * 100.0)
        gap = f_pct - 50.0
        med_age = ath["age"].median()
        age_txt = f"{med_age:.1f} yrs" if pd.notna(med_age) else "N/A"
        items.append(
            f"<b>Gender &amp; age profile:</b> <b>{f_pct:.1f}%</b> female ({gap:+.1f} pp vs. 50% parity goal) "
            f"with a median athlete age of <b>{age_txt}</b> across {len(ath):,} athletes."
        )

    # 4. Dominant sport
    if not med.empty:
        sp_counts = med["discipline"].value_counts()
        top_sp = str(sp_counts.index[0])
        top_sp_n = int(sp_counts.iloc[0])
        items.append(
            f"<b>Top discipline:</b> <b>{html.escape(top_sp)}</b> accounts for <b>{top_sp_n:,}</b> "
            f"official medals ({top_sp_n / len(med) * 100.0:.1f}% of scope total)."
        )
    elif not ath.empty:
        sp_counts = ath["primary_discipline"].value_counts()
        top_sp = str(sp_counts.index[0])
        items.append(
            f"<b>Largest discipline:</b> <b>{html.escape(top_sp)}</b> enters <b>{int(sp_counts.iloc[0]):,}</b> athletes."
        )

    # 5. Talent mobility
    if not ath.empty and ath["is_migrant_birth"].notna().any():
        mig_pct = float(ath["is_migrant_birth"].dropna().mean() * 100.0)
        mig_n = int(ath["is_migrant_birth"].fillna(False).sum())
        items.append(
            f"<b>Talent mobility:</b> <b>{mig_pct:.1f}%</b> ({mig_n:,}) of athletes with known birthplace "
            f"represent a different NOC than their country of birth."
        )

    list_html = "".join(
        f'<li style="margin:0 0 6px 0;line-height:1.35;">{item}</li>' for item in items[:5]
    )
    return f"""
    <div class="exec-summary-card">
        <div class="exec-summary-head">
            <div class="exec-summary-title">Executive Summary: Key Findings</div>
            <div class="exec-summary-sub">Live evidence synthesis · {badge}</div>
        </div>
        <ol class="exec-summary-list">{list_html}</ol>
        <div class="exec-summary-note">
            <b>Note:</b> Event-level <code>medals</code> prevents team double-counting (INA corrected to 3 vs. 2 in raw totals).
        </div>
    </div>
    """


def plot_medals_by_day_cumulative(filtered: dict[str, Any], top_n: int = 6) -> go.Figure:
    """Compact cumulative daily medal race line chart (executive editorial style)."""
    med = filtered["medals"]
    cty = filtered["countries_summary"]
    af = filtered["active_filters"]
    badge = format_filter_badge(af)

    if med.empty:
        return _empty_figure("Cumulative medal race by day", f"No medals · {badge}")

    medalling = cty[cty["total_medals"] > 0]
    if af["countries"] and len(af["countries"]) <= 10:
        focus_nocs = [c for c in medalling["country_code"].tolist() if c in af["countries"]]
    else:
        focus_nocs = medalling.head(top_n)["country_code"].tolist()

    sub = med[med["country_code"].isin(focus_nocs) & med["medal_date"].notna()].copy()
    if sub.empty:
        return _empty_figure("Cumulative medal race by day", f"No dated medals · {badge}")

    leader = medalling.iloc[0]
    headline = f"{leader['country']} leads the cumulative medal pace ({int(leader['total_medals']):,})"
    subtitle = f"Daily cumulative official event medals · Top {len(focus_nocs)} NOCs · {badge}"

    all_days = pd.date_range(sub["medal_date"].min(), sub["medal_date"].max(), freq="D")
    daily = (
        sub.groupby(["country_code", "medal_date"], as_index=False)
        .size()
        .rename(columns={"size": "daily_medals"})
    )
    name_map = dict(zip(cty["country_code"], cty["country"]))
    palette = PARIS_PALETTE["line_cycle"]

    fig = go.Figure()
    for idx, code in enumerate(focus_nocs):
        c_daily = daily[daily["country_code"] == code].set_index("medal_date")["daily_medals"]
        cum = c_daily.reindex(all_days, fill_value=0).cumsum()
        label = str(code)
        full_name = str(name_map.get(code, code))
        fig.add_trace(
            go.Scatter(
                x=all_days,
                y=cum.values,
                mode="lines",
                name=label,
                line=dict(width=2.0 if idx < 2 else 1.5, color=palette[idx % len(palette)]),
                hovertemplate=(
                    f"<b>{full_name} ({code})</b><br>"
                    "%{x|%b %d}: %{y:,} medals<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=_chart_title(headline, subtitle),
        template="plotly_white",
        xaxis=dict(
            title="",
            tickformat="%b %d",
            showgrid=False,
            linecolor="#CBD5E1",
            tickfont=dict(size=9.5, color="#64748B"),
        ),
        yaxis=dict(
            title="",
            gridcolor="#EEF2F6",
            zeroline=False,
            tickfont=dict(size=9.5, color="#64748B"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.98,
            xanchor="right",
            x=1.0,
            font=dict(size=9.5, color="#475569"),
            itemwidth=30,
        ),
        hovermode="x unified",
        height=226,
        margin=dict(l=34, r=14, t=48, b=24),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Segoe UI, Inter, sans-serif"),
    )
    return fig


def plot_top_countries_medals(
    filtered: dict[str, Any], top_n: int = 10, sort_by: str = "olympic"
) -> go.Figure:
    """Compact horizontal stacked bar chart of Top N medal standings."""
    cty = filtered["countries_summary"]
    badge = format_filter_badge(filtered["active_filters"])
    medalling = cty[cty["total_medals"] > 0].copy()

    if medalling.empty:
        return _empty_figure("Top medal standings", f"No medals awarded · {badge}")

    if sort_by == "total":
        medalling = medalling.sort_values(
            ["total_medals", "gold", "silver", "bronze", "country_code"],
            ascending=[False, False, False, False, True],
        )
        sort_label = "sorted by total medals"
    else:
        medalling = medalling.sort_values(
            ["gold", "silver", "bronze", "total_medals", "country_code"],
            ascending=[False, False, False, False, True],
        )
        sort_label = "Olympic gold-first ranking"

    top_df = medalling.head(top_n).copy().iloc[::-1]
    leader = medalling.iloc[0]
    y_labels = [f"{r.country_code}" for r in top_df.itertuples(index=False)]

    headline = f"Top {len(top_df)} nations: {leader['country']} #1 ({int(leader['total_medals']):,} medals)"
    subtitle = f"Gold / Silver / Bronze breakdown · {sort_label} · {badge}"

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
                marker=dict(color=MEDAL_COLORS[medal_label], line=dict(color="#FFFFFF", width=0.5)),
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
            textfont=dict(size=9.5, color="#334155"),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    fig.update_layout(
        barmode="stack",
        title=_chart_title(headline, subtitle),
        template="plotly_white",
        xaxis=dict(
            title="",
            range=[0, max_total * 1.12 + 0.5],
            gridcolor="#EEF2F6",
            zeroline=False,
            tickfont=dict(size=9.5, color="#64748B"),
        ),
        yaxis=dict(
            title="",
            showgrid=False,
            tickfont=dict(size=9.5, color="#334155"),
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.98,
            xanchor="right",
            x=1.0,
            font=dict(size=9.5, color="#475569"),
        ),
        height=226,
        margin=dict(l=38, r=18, t=48, b=22),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Segoe UI, Inter, sans-serif"),
    )
    return fig


def plot_medal_distribution_donut(filtered: dict[str, Any]) -> go.Figure:
    """Compact metallic Gold / Silver / Bronze distribution donut."""
    med = filtered["medals"]
    badge = format_filter_badge(filtered["active_filters"])

    if med.empty:
        return _empty_figure("Medal share by type", f"No medals · {badge}")

    counts = med["medal_type"].value_counts()
    labels = [m for m in ALL_MEDAL_TYPES if counts.get(m, 0) > 0]
    values = [int(counts[m]) for m in labels]
    colors = [MEDAL_COLORS[m] for m in labels]
    total = sum(values)
    bronze_n = int(counts.get("Bronze Medal", 0))
    headline = "Medal mix reflects multi-bronze combat events" if bronze_n > int(counts.get("Gold Medal", 0)) else "Medal mix by awarded tier"
    subtitle = f"Share of official event medals · {badge}"

    fig = go.Figure(
        data=[
            go.Pie(
                labels=[m.replace(" Medal", "") for m in labels],
                values=values,
                hole=0.62,
                sort=False,
                direction="clockwise",
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                textinfo="percent",
                textfont=dict(size=10.5, color="#FFFFFF"),
                insidetextorientation="horizontal",
                hovertemplate="<b>%{label}</b><br>%{value:,} medals (%{percent})<extra></extra>",
            )
        ]
    )
    fig.add_annotation(
        text=f"<b>{total:,}</b><br><span style='font-size:9.5px;color:#64748B'>Medals</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=18, color="#0F172A"),
    )
    fig.update_layout(
        title=_chart_title(headline, subtitle),
        template="plotly_white",
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.02,
            xanchor="center",
            x=0.5,
            font=dict(size=10, color="#475569"),
        ),
        height=226,
        margin=dict(l=12, r=12, t=46, b=24),
        paper_bgcolor="#FFFFFF",
        font=dict(family="Segoe UI, Inter, sans-serif"),
    )
    return fig


def render_footer_html(filtered: dict[str, Any]) -> str:
    """Micro Power BI–style 1-line source & scope strip at bottom of canvas."""
    badge = html.escape(format_filter_badge(filtered["active_filters"]))
    return (
        '<div class="canvas-footer">'
        "<span>Paris 2024 Olympic Summer Games · Source: Kaggle official tables · W&amp;B Dataset v3</span>"
        f"<span>Scope: <b>{badge}</b></span>"
        "</div>"
    )
