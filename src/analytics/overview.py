"""Tab 1 analytics: 5 core KPI cards and overview medal visuals."""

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


def _empty_figure(title: str, message: str = "No data matches the current filters.") -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(size=14, color=PARIS_PALETTE["muted"]),
    )
    fig.update_layout(
        title=dict(text=title, x=0.02, font=dict(size=16, color=PARIS_PALETTE["navy"])),
        template="plotly_white",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        height=380,
        margin=dict(l=24, r=24, t=64, b=24),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    return fig


def compute_overview_kpis(filtered: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute the 5 rubric-aligned KPI cards for Tab 1 (Overview)."""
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
        ath_sub = f"{female_pct:.1f}% Female · {age_txt}"
    else:
        ath_sub = "No matching athletes"

    # 2. Countries (NOCs)
    n_countries = int(len(cty))
    medalling_nocs = int((cty["total_medals"] > 0).sum()) if n_countries > 0 else 0
    if n_countries > 0:
        med_pct = medalling_nocs / n_countries * 100.0
        cty_sub = f"{medalling_nocs:,} Won Medals ({med_pct:.1f}%)"
    else:
        cty_sub = "No matching NOCs"

    # 3. Official Medals (event-level, never double-counts team medals)
    n_medals = int(len(med))
    gold = int((med["medal_type"] == "Gold Medal").sum()) if n_medals > 0 else 0
    silver = int((med["medal_type"] == "Silver Medal").sum()) if n_medals > 0 else 0
    bronze = int((med["medal_type"] == "Bronze Medal").sum()) if n_medals > 0 else 0
    med_sub = f"{gold:,} Gold · {silver:,} Silver · {bronze:,} Bronze"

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
    sports_sub = f"{_plural(n_venues, 'Venue')} · {_plural(n_teams, 'Active Team')}"

    # 5. Events
    if af["is_geo_filtered"]:
        n_events = len(extract_unique_pipe_values(ath["events"])) if n_athletes > 0 else 0
    else:
        n_events = int(len(events))
    finished_sessions = int((sch["status"] == "FINISHED").sum()) if not sch.empty else 0
    events_sub = _plural(finished_sessions, "Finished Session")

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
    """Render the 5 KPI cards as a responsive Paris 2024 HTML strip for Gradio."""
    accent_colors = {
        "athletes": PARIS_PALETTE["royal_blue"],
        "countries": PARIS_PALETTE["teal"],
        "medals": PARIS_PALETTE["gold"],
        "sports": PARIS_PALETTE["coral"],
        "events": PARIS_PALETTE["navy"],
    }
    cards_html = []
    for kpi in kpis:
        accent = accent_colors.get(kpi["key"], PARIS_PALETTE["gold"])
        title = html.escape(str(kpi["title"]))
        value = html.escape(str(kpi["value_fmt"]))
        subtitle = html.escape(str(kpi["subtitle"]))
        cards_html.append(
            f"""
            <div style="
                background: #FFFFFF;
                border: 1px solid #E2E8F0;
                border-top: 4px solid {accent};
                border-radius: 12px;
                padding: 16px 18px;
                box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05);
                min-width: 0;
            ">
                <div style="
                    font-size: 12px;
                    font-weight: 700;
                    letter-spacing: 0.06em;
                    text-transform: uppercase;
                    color: #64748B;
                    margin-bottom: 6px;
                ">{title}</div>
                <div style="
                    font-size: 30px;
                    font-weight: 800;
                    line-height: 1.1;
                    color: #0F172A;
                    font-variant-numeric: tabular-nums;
                    margin-bottom: 8px;
                ">{value}</div>
                <div style="
                    font-size: 12px;
                    font-weight: 500;
                    color: #475569;
                    line-height: 1.35;
                ">{subtitle}</div>
            </div>
            """
        )
    return (
        '<div style="'
        "display: grid;"
        "grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));"
        "gap: 14px;"
        "margin: 6px 0 12px 0;"
        'font-family: Inter, system-ui, -apple-system, sans-serif;">'
        + "".join(cards_html)
        + "</div>"
    )


def plot_medal_distribution_donut(filtered: dict[str, Any]) -> go.Figure:
    """Donut chart showing official Gold, Silver, and Bronze medal distribution."""
    med = filtered["medals"]
    badge = format_filter_badge(filtered["active_filters"])
    title = f"Medal Distribution<br><sup>{badge}</sup>"

    if med.empty:
        return _empty_figure(title, "No medals match the current filters.")

    counts = med["medal_type"].value_counts()
    labels = [m for m in ALL_MEDAL_TYPES if counts.get(m, 0) > 0]
    values = [int(counts[m]) for m in labels]
    colors = [MEDAL_COLORS[m] for m in labels]
    total = sum(values)

    fig = go.Figure(
        data=[
            go.Pie(
                labels=[m.replace(" Medal", "") for m in labels],
                values=values,
                hole=0.58,
                sort=False,
                direction="clockwise",
                marker=dict(colors=colors, line=dict(color="#FFFFFF", width=2)),
                textinfo="label+percent",
                textfont=dict(size=13, color=PARIS_PALETTE["navy"]),
                hovertemplate="<b>%{label}</b><br>Medals: %{value:,}<br>Share: %{percent}<extra></extra>",
            )
        ]
    )
    fig.add_annotation(
        text=f"<b>{total:,}</b><br><span style='font-size:12px;color:#64748B'>Medals</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=22, color=PARIS_PALETTE["navy"]),
    )
    fig.update_layout(
        title=dict(text=title, x=0.02, font=dict(size=16, color=PARIS_PALETTE["navy"])),
        template="plotly_white",
        showlegend=True,
        legend=dict(orientation="h", yanchor="bottom", y=-0.08, xanchor="center", x=0.5),
        height=390,
        margin=dict(l=20, r=20, t=70, b=40),
        paper_bgcolor="white",
    )
    return fig


def plot_top_countries_medals(
    filtered: dict[str, Any], top_n: int = 10, sort_by: str = "olympic"
) -> go.Figure:
    """Horizontal stacked bar chart of Top N medal standings (Gold, Silver, Bronze)."""
    cty = filtered["countries_summary"]
    badge = format_filter_badge(filtered["active_filters"])
    sort_label = "Gold-First" if sort_by == "olympic" else "Total Medals"
    title = f"Top {top_n} Medal Standings ({sort_label})<br><sup>{badge}</sup>"

    medalling = cty[cty["total_medals"] > 0].copy()
    if medalling.empty:
        return _empty_figure(title, "No countries won medals for the current filters.")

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
    y_labels = [f"{r.country} ({r.country_code})" for r in top_df.itertuples(index=False)]

    fig = go.Figure()
    medal_cols = [("Gold Medal", "gold"), ("Silver Medal", "silver"), ("Bronze Medal", "bronze")]
    for medal_label, col in medal_cols:
        short = medal_label.replace(" Medal", "")
        customdata = list(
            zip(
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
                    "<b>%{y}</b><br>"
                    f"{short}: " + "%{x:,}<br>"
                    "Total: %{customdata[1]:,} (Rank #%{customdata[0]})<br>"
                    "Athletes: %{customdata[2]:,} · Medals/Athlete: %{customdata[3]:.3f}"
                    "<extra></extra>"
                ),
            )
        )

    max_total = int(top_df["total_medals"].max())
    fig.add_trace(
        go.Scatter(
            x=top_df["total_medals"].astype(int) + max(max_total * 0.02, 0.2),
            y=y_labels,
            mode="text",
            text=[f"{int(t)}" for t in top_df["total_medals"]],
            textposition="middle right",
            textfont=dict(size=12, color=PARIS_PALETTE["navy"]),
            showlegend=False,
            hoverinfo="skip",
        )
    )

    fig.update_layout(
        barmode="stack",
        title=dict(text=title, x=0.02, font=dict(size=16, color=PARIS_PALETTE["navy"])),
        template="plotly_white",
        xaxis=dict(
            title="Official Event Medals",
            range=[0, max_total * 1.14 + 0.5],
            gridcolor="#F1F5F9",
        ),
        yaxis=dict(title="", automargin=True),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
        height=max(390, 32 * len(top_df) + 120),
        margin=dict(l=16, r=28, t=84, b=44),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    return fig


def plot_medals_by_day_cumulative(filtered: dict[str, Any], top_n: int = 8) -> go.Figure:
    """Cumulative daily medal race across Paris 2024 for top countries."""
    med = filtered["medals"]
    cty = filtered["countries_summary"]
    af = filtered["active_filters"]
    badge = format_filter_badge(af)
    title = f"Cumulative Medal Race by Day<br><sup>{badge}</sup>"

    if med.empty:
        return _empty_figure(title, "No daily medal data matches the current filters.")

    medalling = cty[cty["total_medals"] > 0]
    if af["countries"] and len(af["countries"]) <= 12:
        focus_nocs = [c for c in medalling["country_code"].tolist() if c in af["countries"]]
    else:
        focus_nocs = medalling.head(top_n)["country_code"].tolist()

    sub = med[med["country_code"].isin(focus_nocs) & med["medal_date"].notna()].copy()
    if sub.empty:
        return _empty_figure(title, "No dated medal records match the current filters.")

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
        label = f"{name_map.get(code, code)} ({code})"
        fig.add_trace(
            go.Scatter(
                x=all_days,
                y=cum.values,
                mode="lines+markers",
                name=label,
                line=dict(width=2.5, color=palette[idx % len(palette)]),
                marker=dict(size=5),
                hovertemplate=(
                    f"<b>{label}</b><br>"
                    "Date: %{x|%b %d}<br>"
                    "Cumulative Medals: %{y:,}<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=dict(text=title, x=0.02, font=dict(size=16, color=PARIS_PALETTE["navy"])),
        template="plotly_white",
        xaxis=dict(title="Competition Date", tickformat="%b %d", gridcolor="#F1F5F9"),
        yaxis=dict(title="Cumulative Official Medals", gridcolor="#F1F5F9"),
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
        hovermode="x unified",
        height=430,
        margin=dict(l=48, r=24, t=72, b=96),
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    return fig
