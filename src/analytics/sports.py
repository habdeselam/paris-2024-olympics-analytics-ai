"""Tab 4 Sports, Teams & Results — Dominance, Team Ecosystem, IRM Outcomes & Stage Table."""

import html
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from src.analytics.filters import ALL_EVENT_FORMATS, PARIS_PALETTE

_FONT_FAMILY = "Segoe UI, Inter, sans-serif"

_FORMAT_COLORS: dict[str, str] = {
    "Individual": "#0F5C6E",
    "Team": "#1E293B",
    "Pairs / Doubles": "#C59B27",
}

_IRM_LABELS: dict[str, str] = {
    "DNF": "Did Not Finish",
    "DNS": "Did Not Start",
    "DSQ": "Disqualified",
    "BFD": "Black Flag Disqualification",
    "NM": "No Mark",
    "RET": "Retired",
    "EL": "Eliminated",
    "UFD": "U-Flag Disqualification",
    "LAP": "Lapped",
    "WDR": "Withdrawn",
    "STP": "Stopped",
    "OTL": "Outside Time Limit",
}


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
    height: int = 200,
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
        font=dict(family=_FONT_FAMILY),
    )
    return fig


def _clean_text(val: Any) -> str:
    if val is None or pd.isna(val):
        return ""
    s = str(val).strip()
    if s.lower() in ("nan", "<na>", "none", "nat"):
        return ""
    return s


def _short_sport(name: str, max_len: int = 18) -> str:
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
        .replace("Beach Volleyball", "Beach Volley.")
    )
    return s if len(s) <= max_len else s[: max_len - 1].rstrip() + "…"


def _compute_concentration_df(med: pd.DataFrame) -> pd.DataFrame:
    """Compute per-sport medal concentration (Top-3 NOC share % and #1 NOC)."""
    if med.empty:
        return pd.DataFrame()
    sp_noc = (
        med.groupby(["discipline", "country_code"], as_index=False)
        .size()
        .rename(columns={"size": "cnt"})
        .sort_values(["discipline", "cnt", "country_code"], ascending=[True, False, True])
    )
    totals = med.groupby("discipline").size().rename("total_medals")
    noc_counts = med.groupby("discipline")["country_code"].nunique().rename("unique_nocs")
    top3_sum = sp_noc.groupby("discipline").head(3).groupby("discipline")["cnt"].sum().rename("top3_cnt")
    top1 = sp_noc.groupby("discipline").first().rename(columns={"country_code": "top1_noc", "cnt": "top1_cnt"})

    out = pd.concat([totals, noc_counts, top3_sum, top1], axis=1).reset_index()
    out["top3_share"] = (out["top3_cnt"] / out["total_medals"] * 100.0).round(1)
    return out


def compute_sports_kpis(filtered: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute 5 KPI cards for Sports, Teams & Results."""
    med = filtered["medals"]
    res = filtered["results"]
    teams = filtered["teams"]
    events = filtered["events"]
    af = filtered["active_filters"]

    # 1. Sports & Events
    if af.get("is_unfiltered"):
        n_sports = int(events["sport"].nunique())
    else:
        n_sports = len(filtered["active_disciplines"])
    n_events = int(len(events))
    se_val = f"{n_sports} / {n_events:,}"
    se_sub = f"{len(med):,} medals across {n_sports} sports"

    # 2. Stage Results
    n_res = int(len(res))
    if n_res > 0:
        n_solo = int((res["participant_type"] == "Person").sum())
        n_team_res = int((res["participant_type"] == "Team").sum())
        res_sub = f"{n_solo:,} solo · {n_team_res:,} team entries"
    else:
        res_sub = "No matching results"

    # 3. Active Teams
    n_teams = int(len(teams))
    if n_teams > 0 and teams["num_athletes"].notna().any():
        med_roster = float(teams["num_athletes"].median())
        max_roster = float(teams["num_athletes"].max())
        team_sub = f"Med roster {med_roster:.0f} · Max {max_roster:.0f} ath"
    else:
        team_sub = "No teams in selection"

    # 4. Most Open Sport
    conc = _compute_concentration_df(med)
    if not conc.empty:
        pool = conc[conc["total_medals"] >= 6]
        if pool.empty:
            pool = conc[conc["total_medals"] >= 3]
        if pool.empty:
            pool = conc
        open_row = pool.sort_values(["top3_share", "total_medals"], ascending=[True, False]).iloc[0]
        open_name = _short_sport(str(open_row["discipline"]), 14)
        open_share = float(open_row["top3_share"])
        open_sub = f"Top-3 NOCs hold {open_share:.1f}% of medals"
    else:
        open_name = "—"
        open_share = 0.0
        open_sub = "No medals in selection"

    # 5. Disruptions (IRM)
    irm_s = res["result_irm_clean"].dropna() if not res.empty else pd.Series(dtype=str)
    n_irm = int(len(irm_s))
    if n_irm > 0:
        top_irm = irm_s.value_counts().head(3)
        irm_sub = " · ".join(f"{k} {int(v)}" for k, v in top_irm.items())
    else:
        irm_sub = "0 IRM codes"

    return [
        {"key": "sports", "title": "Sports & Events", "value": n_sports, "value_fmt": se_val, "subtitle": se_sub},
        {"key": "events", "title": "Stage Results", "value": n_res, "value_fmt": f"{n_res:,}", "subtitle": res_sub},
        {"key": "athletes", "title": "Active Teams", "value": n_teams, "value_fmt": f"{n_teams:,}", "subtitle": team_sub},
        {"key": "medals", "title": "Most Open Sport", "value": open_share, "value_fmt": open_name, "subtitle": open_sub},
        {"key": "countries", "title": "Disruptions (IRM)", "value": n_irm, "value_fmt": f"{n_irm:,}", "subtitle": irm_sub},
    ]


def plot_sport_dominance(
    filtered: dict[str, Any],
    mode: str = "open",
    height: int = 215,
) -> go.Figure:
    """Sport dominance: Most Open, Most Concentrated (Top-3 NOC Share), or Medal Volume."""
    med = filtered["medals"]
    mode = mode if mode in ("open", "concentrated", "volume") else "open"
    if med.empty:
        return _empty_figure("Sport Dominance", height=height, message="No medals match selection")

    if mode == "volume":
        top_sports = med["discipline"].value_counts().head(10).index.tolist()
        sub = med[med["discipline"].isin(top_sports)]
        pivot = (
            sub.pivot_table(
                index="discipline",
                columns="event_format",
                values="medal_type",
                aggfunc="count",
                fill_value=0,
            )
            .reindex(top_sports)
            .iloc[::-1]
        )
        y_labels = [_short_sport(s, 17) for s in pivot.index]
        fig = go.Figure()
        for fmt in ALL_EVENT_FORMATS:
            if fmt not in pivot.columns or pivot[fmt].sum() == 0:
                continue
            fig.add_trace(
                go.Bar(
                    name=fmt.replace("Pairs / Doubles", "Pairs"),
                    y=y_labels,
                    x=pivot[fmt].astype(int),
                    orientation="h",
                    marker=dict(color=_FORMAT_COLORS[fmt], line=dict(color="#FFFFFF", width=0.5)),
                    customdata=pivot.index.tolist(),
                    hovertemplate=(
                        "<b>%{customdata}</b> — " + fmt + "<br>"
                        "%{x:,} medals<extra></extra>"
                    ),
                )
            )
        fig.update_layout(
            barmode="stack",
            bargap=0.26,
            title=_chart_title(f"Top {len(pivot)} Sports by Medal Volume"),
            template="plotly_white",
            xaxis=dict(gridcolor="#EEF2F6", zeroline=False, tickfont=dict(size=8.5, color="#64748B")),
            yaxis=dict(showgrid=False, tickfont=dict(size=8.5, color="#1E293B"), automargin=True),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.16,
                xanchor="center",
                x=0.5,
                font=dict(size=8.3, color="#475569"),
            ),
            height=height,
            margin=dict(l=6, r=12, t=28, b=34),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(family=_FONT_FAMILY),
        )
        return fig

    conc = _compute_concentration_df(med)
    if conc.empty:
        return _empty_figure("Sport Dominance", height=height)

    pool = conc[conc["total_medals"] >= 6]
    if len(pool) < 12:
        pool = conc[conc["total_medals"] >= 1]
    if mode == "concentrated":
        top = pool.sort_values(["top3_share", "total_medals"], ascending=[False, False]).head(10).iloc[::-1]
        title = "Most Concentrated Sports (Top-3 %)"
    else:
        top = pool.sort_values(["top3_share", "total_medals"], ascending=[True, False]).head(10).iloc[::-1]
        title = "Most Open Sports (Top-3 NOC %)"

    colors = [
        PARIS_PALETTE["crimson"] if s >= 65 else (PARIS_PALETTE["gold"] if s >= 45 else PARIS_PALETTE["teal"])
        for s in top["top3_share"]
    ]
    y_labels = [_short_sport(s, 17) for s in top["discipline"]]
    text_labels = [f"{r.top1_noc} · {r.top3_share:.0f}%" for r in top.itertuples(index=False)]
    customdata = list(
        zip(
            top["discipline"].astype(str),
            top["total_medals"].astype(int),
            top["unique_nocs"].astype(int),
            top["top1_noc"].astype(str),
            top["top1_cnt"].astype(int),
        )
    )

    fig = go.Figure(
        go.Bar(
            y=y_labels,
            x=top["top3_share"],
            orientation="h",
            marker=dict(color=colors, line=dict(color="#FFFFFF", width=0.5)),
            text=text_labels,
            textposition="outside",
            textfont=dict(size=8.2, color="#1E293B"),
            customdata=customdata,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Top-3 NOC share: %{x:.1f}%<br>"
                "Total medals: %{customdata[1]:,} across %{customdata[2]:,} NOCs<br>"
                "#1 NOC: %{customdata[3]} (%{customdata[4]} medals)"
                "<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        bargap=0.28,
        title=_chart_title(title),
        template="plotly_white",
        xaxis=dict(
            range=[0, 118],
            ticksuffix="%",
            gridcolor="#EEF2F6",
            zeroline=False,
            tickfont=dict(size=8.5, color="#64748B"),
        ),
        yaxis=dict(showgrid=False, tickfont=dict(size=8.5, color="#1E293B"), automargin=True),
        height=height,
        margin=dict(l=6, r=14, t=28, b=24),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family=_FONT_FAMILY),
    )
    return fig


def plot_team_ecosystem(
    filtered: dict[str, Any],
    mode: str = "rosters",
    height: int = 215,
) -> go.Figure:
    """Team ecosystem: Team counts & median roster sizes, or 100% format mix by sport."""
    mode = "format_mix" if mode == "format_mix" else "rosters"

    if mode == "format_mix":
        med = filtered["medals"]
        if med.empty:
            return _empty_figure("Medal Format Mix (%)", height=height, message="No medals match selection")
        top_sports = med["discipline"].value_counts().head(10).index.tolist()
        sub = med[med["discipline"].isin(top_sports)]
        pivot = (
            sub.pivot_table(
                index="discipline",
                columns="event_format",
                values="medal_type",
                aggfunc="count",
                fill_value=0,
            )
            .reindex(top_sports)
            .iloc[::-1]
        )
        totals = pivot.sum(axis=1).replace(0, 1)
        pct_df = pivot.div(totals, axis=0) * 100.0
        y_labels = [_short_sport(s, 17) for s in pivot.index]

        fig = go.Figure()
        for fmt in ALL_EVENT_FORMATS:
            if fmt not in pivot.columns or pivot[fmt].sum() == 0:
                continue
            fig.add_trace(
                go.Bar(
                    name=fmt.replace("Pairs / Doubles", "Pairs"),
                    y=y_labels,
                    x=pct_df[fmt].round(1),
                    orientation="h",
                    marker=dict(color=_FORMAT_COLORS[fmt], line=dict(color="#FFFFFF", width=0.5)),
                    customdata=list(zip(pivot.index.tolist(), pivot[fmt].astype(int), totals.astype(int))),
                    hovertemplate=(
                        "<b>%{customdata[0]}</b> — " + fmt + "<br>"
                        "%{x:.1f}% (%{customdata[1]} of %{customdata[2]} medals)<extra></extra>"
                    ),
                )
            )
        fig.update_layout(
            barmode="stack",
            bargap=0.26,
            title=_chart_title(f"Medal Format Mix — Top {len(pivot)} (%)"),
            template="plotly_white",
            xaxis=dict(range=[0, 100], ticksuffix="%", gridcolor="#EEF2F6", tickfont=dict(size=8.5, color="#64748B")),
            yaxis=dict(showgrid=False, tickfont=dict(size=8.5, color="#1E293B"), automargin=True),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.16,
                xanchor="center",
                x=0.5,
                font=dict(size=8.3, color="#475569"),
            ),
            height=height,
            margin=dict(l=6, r=12, t=28, b=34),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(family=_FONT_FAMILY),
        )
        return fig

    teams = filtered["teams"]
    if teams.empty:
        return _empty_figure("Team Ecosystem — Teams & Roster", height=height, message="No teams match selection")

    agg = (
        teams.groupby("discipline", as_index=False)
        .agg(
            team_count=("code", "size"),
            unique_nocs=("country_code", "nunique"),
            med_roster=("num_athletes", "median"),
            max_roster=("num_athletes", "max"),
        )
        .sort_values(["team_count", "unique_nocs"], ascending=[False, False])
        .head(10)
        .iloc[::-1]
    )
    y_labels = [_short_sport(s, 17) for s in agg["discipline"]]
    text_labels = [
        f"{int(r.team_count)} (med {float(r.med_roster):.0f})" if pd.notna(r.med_roster) else f"{int(r.team_count)}"
        for r in agg.itertuples(index=False)
    ]
    customdata = list(
        zip(
            agg["discipline"].astype(str),
            agg["unique_nocs"].astype(int),
            agg["med_roster"].fillna(0).astype(float),
            agg["max_roster"].fillna(0).astype(int),
        )
    )
    max_cnt = int(agg["team_count"].max())

    fig = go.Figure(
        go.Bar(
            y=y_labels,
            x=agg["team_count"].astype(int),
            orientation="h",
            marker=dict(color=PARIS_PALETTE["navy"], line=dict(color="#FFFFFF", width=0.5)),
            text=text_labels,
            textposition="outside",
            textfont=dict(size=8.2, color="#1E293B"),
            customdata=customdata,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Active teams: %{x:,} (%{customdata[1]:,} NOCs)<br>"
                "Median roster: %{customdata[2]:.0f} · Max: %{customdata[3]:,}"
                "<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        bargap=0.28,
        title=_chart_title("Team Ecosystem — Teams & Med. Roster"),
        template="plotly_white",
        xaxis=dict(
            range=[0, max_cnt * 1.32 + 1],
            gridcolor="#EEF2F6",
            zeroline=False,
            tickfont=dict(size=8.5, color="#64748B"),
        ),
        yaxis=dict(showgrid=False, tickfont=dict(size=8.5, color="#1E293B"), automargin=True),
        height=height,
        margin=dict(l=6, r=14, t=28, b=24),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family=_FONT_FAMILY),
    )
    return fig


def plot_irm_and_outcomes(
    filtered: dict[str, Any],
    mode: str = "by_sport",
    height: int = 198,
) -> go.Figure:
    """Disruptions & outcomes: IRM by Sport, IRM Status Codes, or Qualification Marks."""
    res = filtered["results"]
    mode = mode if mode in ("by_sport", "irm_types", "qual_marks") else "by_sport"
    if res.empty:
        return _empty_figure("IRM Disruptions & Outcomes", height=height)

    if mode == "qual_marks":
        qm = res[res["qualification_mark"].notna()].copy()
        if qm.empty:
            return _empty_figure("Qualification Marks (Top 8)", height=height, message="No qualification marks in selection")
        qm["qm_str"] = qm["qualification_mark"].astype(str).str.strip()
        counts = qm["qm_str"].value_counts().head(8).iloc[::-1]
        top_sports = []
        for code in counts.index:
            sub_sp = qm.loc[qm["qm_str"] == code, "discipline_name"].value_counts()
            top_sports.append(f"{sub_sp.index[0]} ({int(sub_sp.iloc[0]):,})" if not sub_sp.empty else "—")
        fig = go.Figure(
            go.Bar(
                y=counts.index.astype(str),
                x=counts.values.astype(int),
                orientation="h",
                marker=dict(color=PARIS_PALETTE["teal"], line=dict(color="#FFFFFF", width=0.5)),
                text=[f"{int(v):,}" for v in counts.values],
                textposition="outside",
                textfont=dict(size=8.4, color="#1E293B"),
                customdata=top_sports,
                hovertemplate="<b>Mark: %{y}</b><br>Count: %{x:,}<br>Top sport: %{customdata}<extra></extra>",
            )
        )
        max_v = int(counts.max())
        fig.update_layout(
            bargap=0.28,
            title=_chart_title("Qualification Marks (Top 8)"),
            template="plotly_white",
            xaxis=dict(range=[0, max_v * 1.2 + 1], gridcolor="#EEF2F6", zeroline=False, tickfont=dict(size=8.5, color="#64748B")),
            yaxis=dict(showgrid=False, tickfont=dict(size=8.8, color="#1E293B"), automargin=True),
            height=height,
            margin=dict(l=8, r=14, t=28, b=24),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(family=_FONT_FAMILY),
        )
        return fig

    irm_df = res[res["result_irm_clean"].notna()].copy()
    if irm_df.empty:
        title = "IRM Breakdown by Code" if mode == "irm_types" else "IRM Disruptions by Sport"
        return _empty_figure(title, height=height, message="Zero IRM disruptions in selection")

    if mode == "irm_types":
        counts = irm_df["result_irm_clean"].astype(str).value_counts().head(8).iloc[::-1]
        full_labels = [_IRM_LABELS.get(str(c), str(c)) for c in counts.index]
        fig = go.Figure(
            go.Bar(
                y=counts.index.astype(str),
                x=counts.values.astype(int),
                orientation="h",
                marker=dict(color=PARIS_PALETTE["crimson"], line=dict(color="#FFFFFF", width=0.5)),
                text=[f"{int(v):,}" for v in counts.values],
                textposition="outside",
                textfont=dict(size=8.4, color="#1E293B"),
                customdata=full_labels,
                hovertemplate="<b>%{y}</b> — %{customdata}<br>Count: %{x:,}<extra></extra>",
            )
        )
        max_v = int(counts.max())
        fig.update_layout(
            bargap=0.28,
            title=_chart_title("IRM Breakdown by Status Code"),
            template="plotly_white",
            xaxis=dict(range=[0, max_v * 1.2 + 1], gridcolor="#EEF2F6", zeroline=False, tickfont=dict(size=8.5, color="#64748B")),
            yaxis=dict(showgrid=False, tickfont=dict(size=8.8, color="#1E293B"), automargin=True),
            height=height,
            margin=dict(l=8, r=14, t=28, b=24),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(family=_FONT_FAMILY),
        )
        return fig

    # Default: IRM Disruptions by Sport (stacked DNF / DNS / DSQ / Other)
    irm_df["irm_bucket"] = irm_df["result_irm_clean"].astype(str).where(
        irm_df["result_irm_clean"].astype(str).isin(["DNF", "DNS", "DSQ"]), "Other"
    )
    sport_totals = res.groupby("discipline_name").size().to_dict()
    top_sports = irm_df["discipline_name"].value_counts().head(8).index.tolist()
    sub = irm_df[irm_df["discipline_name"].isin(top_sports)]
    pivot = (
        sub.pivot_table(
            index="discipline_name",
            columns="irm_bucket",
            values="participant_code",
            aggfunc="count",
            fill_value=0,
        )
        .reindex(top_sports)
        .iloc[::-1]
    )
    row_sums = pivot.sum(axis=1)
    y_labels = [_short_sport(s, 17) for s in pivot.index]
    bucket_colors = {
        "DNF": PARIS_PALETTE["crimson"],
        "DNS": "#64748B",
        "DSQ": PARIS_PALETTE["gold"],
        "Other": PARIS_PALETTE["teal"],
    }
    rates = [
        round(int(row_sums[sp]) / max(int(sport_totals.get(sp, 1)), 1) * 100.0, 1)
        for sp in pivot.index
    ]

    fig = go.Figure()
    for bkt in ("DNF", "DNS", "DSQ", "Other"):
        if bkt not in pivot.columns or pivot[bkt].sum() == 0:
            continue
        fig.add_trace(
            go.Bar(
                name=bkt,
                y=y_labels,
                x=pivot[bkt].astype(int),
                orientation="h",
                marker=dict(color=bucket_colors[bkt], line=dict(color="#FFFFFF", width=0.5)),
                customdata=list(zip(pivot.index.tolist(), row_sums.astype(int).tolist(), rates)),
                hovertemplate=(
                    "<b>%{customdata[0]}</b> — " + bkt + "<br>"
                    "Count: %{x:,} of %{customdata[1]:,} IRM (%{customdata[2]:.1f}% of entries)"
                    "<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        barmode="stack",
        bargap=0.26,
        title=_chart_title(f"IRM Disruptions by Sport (Top {len(pivot)})"),
        template="plotly_white",
        xaxis=dict(gridcolor="#EEF2F6", zeroline=False, tickfont=dict(size=8.5, color="#64748B")),
        yaxis=dict(showgrid=False, tickfont=dict(size=8.5, color="#1E293B"), automargin=True),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.19,
            xanchor="center",
            x=0.5,
            font=dict(size=8.2, color="#475569"),
        ),
        height=height,
        margin=dict(l=6, r=12, t=28, b=34),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family=_FONT_FAMILY),
    )
    return fig


def render_results_table_html(
    filtered: dict[str, Any],
    stage_filter: str = "finals",
    max_rows: int = 25,
) -> str:
    """Render scrollable Power BI event stage results drill-down table (zero NaN strings)."""
    res = filtered["results"]
    stage_filter = stage_filter if stage_filter in ("finals", "semis", "irm", "all") else "finals"

    if res.empty:
        return (
            '<div class="results-card">'
            '<div class="results-head"><span class="results-title">Stage Results Drill-Down</span>'
            '<span class="results-sub">0 rows</span></div>'
            '<div style="font-size:10.5px;color:#64748B;padding:24px 0;text-align:center;">'
            "No stage results match the current filter selection."
            "</div></div>"
        )

    stage_txt = res["stage"].fillna("").astype(str)
    if stage_filter == "finals":
        sub = res[
            stage_txt.str.contains(r"Final|Gold|Bronze", case=False, regex=True)
            & (~stage_txt.str.contains(r"Quarterfinal|Semifinal|1/8|1/16|1/32", case=False, regex=True))
        ].copy()
        sub = sub.sort_values(
            by=["rank_num", "date", "discipline_name"],
            ascending=[True, False, True],
            na_position="last",
        )
    elif stage_filter == "semis":
        sub = res[stage_txt.str.contains(r"Semifinal", case=False, regex=True)].copy()
        sub = sub.sort_values(
            by=["rank_num", "date", "discipline_name"],
            ascending=[True, False, True],
            na_position="last",
        )
    elif stage_filter == "irm":
        sub = res[res["result_irm_clean"].notna()].copy()
        sub = sub.sort_values(by=["date", "discipline_name"], ascending=[False, True])
    else:
        sub = res.sort_values(
            by=["rank_num", "date", "discipline_name"],
            ascending=[True, False, True],
            na_position="last",
        ).copy()

    total_matching = int(len(sub))
    if total_matching == 0:
        return (
            '<div class="results-card">'
            '<div class="results-head"><span class="results-title">Stage Results Drill-Down</span>'
            '<span class="results-sub">0 matching rows</span></div>'
            '<div style="font-size:10.5px;color:#64748B;padding:24px 0;text-align:center;">'
            "No rows match this stage view."
            "</div></div>"
        )

    shown = sub.head(max_rows)
    rows_html: list[str] = []
    for r in shown.itertuples(index=False):
        sport = html.escape(_short_sport(_clean_text(r.discipline_name), 13))
        event = html.escape(_clean_text(r.event_name)[:18] + ("…" if len(_clean_text(r.event_name)) > 18 else ""))
        stage = html.escape(_clean_text(r.stage)[:14] + ("…" if len(_clean_text(r.stage)) > 14 else ""))
        part = html.escape(_clean_text(r.participant_name)[:20] + ("…" if len(_clean_text(r.participant_name)) > 20 else ""))
        noc = html.escape(_clean_text(r.participant_country_code))
        rank_val = r.rank_num
        rank_txt = f"#{int(rank_val)}" if pd.notna(rank_val) else "—"
        result_txt = html.escape(_clean_text(r.result)[:11] or "—")

        irm = _clean_text(r.result_irm_clean)
        wlt = _clean_text(r.result_WLT)
        qm = _clean_text(r.qualification_mark)
        if irm:
            tag_html = f'<span class="r-pill r-irm">{html.escape(irm)}</span>'
        elif stage_filter == "finals" and pd.notna(rank_val) and int(rank_val) in (1, 2, 3):
            rk = int(rank_val)
            cls = {1: "r-g", 2: "r-s", 3: "r-b"}[rk]
            lbl = {1: "G", 2: "S", 3: "B"}[rk]
            tag_html = f'<span class="r-pill {cls}">{lbl}</span>'
        elif wlt in ("W", "L", "T"):
            cls = "r-w" if wlt == "W" else "r-s"
            tag_html = f'<span class="r-pill {cls}">{html.escape(wlt)}</span>'
        elif qm:
            tag_html = f'<span class="r-pill r-q">{html.escape(qm[:4])}</span>'
        else:
            tag_html = '<span class="r-muted">—</span>'

        rows_html.append(
            f"<tr>"
            f'<td class="r-sport">{sport}</td>'
            f"<td>{event}</td>"
            f'<td class="r-muted">{stage}</td>'
            f'<td class="r-part">{part}</td>'
            f'<td class="r-noc">{noc}</td>'
            f'<td class="num">{rank_txt}</td>'
            f'<td class="num">{result_txt}</td>'
            f'<td class="num">{tag_html}</td>'
            f"</tr>"
        )

    return (
        '<div class="results-card">'
        '<div class="results-head">'
        '<span class="results-title">Stage Results Drill-Down</span>'
        f'<span class="results-sub">Showing {len(shown):,} of {total_matching:,} rows</span>'
        "</div>"
        '<div class="results-scroll">'
        '<table class="results-table">'
        "<thead><tr>"
        "<th>Sport</th><th>Event</th><th>Stage</th><th>Participant</th>"
        '<th>NOC</th><th class="num">Rank</th><th class="num">Result</th><th class="num">Tag</th>'
        "</tr></thead>"
        f'<tbody>{"".join(rows_html)}</tbody>'
        "</table></div></div>"
    )
