"""Tab 4 Sports, Teams & Results — Dominance, Ecosystem, IRM/Qual Marks & Safe Medal Tagging."""

import html
import re
from typing import Any

import pandas as pd
import plotly.graph_objects as go

from src.analytics.filters import ALL_EVENT_FORMATS, PARIS_PALETTE
from src.ui.chart_theme import (
    PLOTLY_FONT_FAMILY,
    apply_editorial_layout,
    make_empty_figure,
)
from src.ui.components import render_exec_table_html

_FONT_FAMILY = PLOTLY_FONT_FAMILY

_FORMAT_COLORS: dict[str, str] = {
    "Individual": "#0F766E",
    "Team": "#1E293B",
    "Pairs / Doubles": "#D97706",
}

_IRM_LABELS: dict[str, str] = {
    "DNF": "DNF · Did Not Finish",
    "DNS": "DNS · Did Not Start",
    "DSQ": "DSQ · Disqualified",
    "BFD": "BFD · Black Flag DSQ",
    "NM": "NM · No Mark",
    "RET": "RET · Retired",
    "EL": "EL · Eliminated",
    "UFD": "UFD · U-Flag DSQ",
    "LAP": "LAP · Lapped",
    "WDR": "WDR · Withdrawn",
    "STP": "STP · Stopped",
    "OTL": "OTL · Outside Time Limit",
}

_QUAL_MARK_LABELS: dict[str, str] = {
    "Q": "Q · Direct Qual.",
    "q": "q · Time/Score Qual.",
    "qR": "qR · Ref. Advance",
    "FA": "FA · Final A",
    "FB": "FB · Final B",
    "FC": "FC · Final C",
    "FD": "FD · Final D",
    "SF": "SF · Semifinal",
    "QF": "QF · Quarterfinal",
    "R": "R · Repechage",
    "Re": "Re · Repechage",
    "WR": "WR · World Record",
    "OR": "OR · Olympic Record",
    "AB": "AB · Final A/B",
}

_NON_MEDAL_FINAL_RE = re.compile(
    r"Final\s+[B-Z]\b|Classification|Ranking|Consolation|Play-off\s+[5-9]|"
    r"5th|7th|9th|11th|13th|Quarterfinal|Semifinal|1/8|1/16|1/32",
    re.IGNORECASE,
)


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
        .replace("Beach Volleyball", "Beach Volley.")
    )
    return s if len(s) <= max_len else s[: max_len - 1].rstrip() + "…"


def _compute_concentration_df(med: pd.DataFrame) -> pd.DataFrame:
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
    """Compute 5 crisp KPI cards for Sports, Teams & Results."""
    med = filtered["medals"]
    res = filtered["results"]
    teams = filtered["teams"]
    events = filtered["events"]
    af = filtered["active_filters"]

    n_sports = int(events["sport"].nunique()) if af.get("is_unfiltered") else len(filtered["active_disciplines"])
    n_events = int(len(events))
    se_val = f"{n_sports} / {n_events:,}"
    se_sub = f"{len(med):,} medals across {n_events:,} events"

    n_res = int(len(res))
    if n_res > 0:
        n_solo = int((res["participant_type"] == "Person").sum())
        n_team_res = int((res["participant_type"] == "Team").sum())
        res_sub = f"{n_solo:,} individual · {n_team_res:,} team"
        res_chip = f"{n_team_res:,} team"
    else:
        res_sub, res_chip = "No matching results", "—"

    n_teams = int(len(teams))
    if n_teams > 0 and teams["num_athletes"].notna().any():
        med_roster = float(teams["num_athletes"].median())
        max_roster = float(teams["num_athletes"].max())
        team_sub = f"Median {med_roster:.0f} · Max {max_roster:.0f} athletes"
        team_chip = f"Med {med_roster:.0f}"
    else:
        team_sub, team_chip = "No teams in selection", "—"

    conc = _compute_concentration_df(med)
    if not conc.empty:
        pool = conc[conc["total_medals"] >= 6]
        if pool.empty:
            pool = conc[conc["total_medals"] >= 3]
        if pool.empty:
            pool = conc
        open_row = pool.sort_values(["top3_share", "total_medals"], ascending=[True, False]).iloc[0]
        open_name = _short_sport(str(open_row["discipline"]), 18)
        open_share = float(open_row["top3_share"])
        open_sub = f"Top-3 NOCs hold {open_share:.1f}% of medals"
        open_chip, open_tone = f"{open_share:.0f}% top-3", "gold"
    else:
        open_name, open_share, open_sub, open_chip, open_tone = "—", 0.0, "No medals in selection", "—", "neutral"

    irm_s = res["result_irm_clean"].dropna() if not res.empty else pd.Series(dtype=str)
    n_irm = int(len(irm_s))
    if n_irm > 0:
        top_irm = irm_s.value_counts().head(3)
        irm_sub = " · ".join(f"{k} {int(v)}" for k, v in top_irm.items())
        irm_chip, irm_tone = f"{n_irm:,} flags", "alert"
    else:
        irm_sub, irm_chip, irm_tone = "0 IRM codes recorded", "Clean", "teal"

    return [
        {"key": "sports", "title": "Sports & Events", "value": n_sports, "value_fmt": se_val, "subtitle": se_sub, "chip": f"{n_sports} sports", "chip_tone": "neutral"},
        {"key": "events", "title": "Stage Results", "value": n_res, "value_fmt": f"{n_res:,}", "subtitle": res_sub, "chip": res_chip, "chip_tone": "neutral"},
        {"key": "athletes", "title": "Active Teams", "value": n_teams, "value_fmt": f"{n_teams:,}", "subtitle": team_sub, "chip": team_chip, "chip_tone": "neutral"},
        {"key": "medals", "title": "Most Open Sport", "value": open_share, "value_fmt": open_name, "subtitle": open_sub, "chip": open_chip, "chip_tone": open_tone},
        {"key": "countries", "title": "Disruptions (IRM)", "value": n_irm, "value_fmt": f"{n_irm:,}", "subtitle": irm_sub, "chip": irm_chip, "chip_tone": irm_tone},
    ]


def plot_sport_dominance(
    filtered: dict[str, Any],
    mode: str = "open",
    height: int | None = 360,
) -> go.Figure:
    """Sport dominance with clean 0–100% axis ticks (never 120%)."""
    med = filtered["medals"]
    mode = mode if mode in ("open", "concentrated", "volume") else "open"
    if med.empty:
        return _empty_figure("Sport Dominance", height=height, message="No medals match selection")

    if mode == "volume":
        top_sports = med["discipline"].value_counts().head(10).index.tolist()
        sub = med[med["discipline"].isin(top_sports)]
        pivot = (
            sub.pivot_table(index="discipline", columns="event_format", values="medal_type", aggfunc="count", fill_value=0)
            .reindex(top_sports)
            .iloc[::-1]
        )
        y_labels = [_short_sport(s, 18) for s in pivot.index]
        fig = go.Figure()
        for fmt in ALL_EVENT_FORMATS:
            if fmt not in pivot.columns or pivot[fmt].sum() == 0:
                continue
            fig.add_trace(
                go.Bar(
                    name=fmt.replace("Pairs / Doubles", "Pairs"),
                    y=y_labels, x=pivot[fmt].astype(int), orientation="h",
                    marker=dict(color=_FORMAT_COLORS[fmt], line=dict(color="#FFFFFF", width=0.5)),
                    customdata=pivot.index.tolist(),
                    hovertemplate="<b>%{customdata}</b> — " + fmt + "<br>%{x:,} medals<extra></extra>",
                )
            )
        apply_editorial_layout(
            fig, height=height, show_top_legend=True, barmode="stack", bargap=0.28,
            margin=dict(l=8, r=18, t=36, b=30),
            xaxis=dict(title=dict(text="Official Medals", font=dict(size=10.5, color="#64748B")), gridcolor="#EDF2F7", zeroline=False, tickfont=dict(size=10, color="#64748B")),
            yaxis=dict(showgrid=False, categoryorder="array", categoryarray=y_labels, tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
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
    else:
        top = pool.sort_values(["top3_share", "total_medals"], ascending=[True, False]).head(10).iloc[::-1]

    colors = [
        PARIS_PALETTE["crimson"] if s >= 65 else (PARIS_PALETTE["gold"] if s >= 45 else PARIS_PALETTE["teal"])
        for s in top["top3_share"]
    ]
    y_labels = [_short_sport(s, 18) for s in top["discipline"]]
    text_labels = [f"{r.top1_noc} · {r.top3_share:.0f}%" for r in top.itertuples(index=False)]
    customdata = list(
        zip(top["discipline"].astype(str), top["total_medals"].astype(int), top["unique_nocs"].astype(int), top["top1_noc"].astype(str), top["top1_cnt"].astype(int))
    )

    fig = go.Figure(
        go.Bar(
            y=y_labels, x=top["top3_share"], orientation="h",
            marker=dict(color=colors, line=dict(color="#FFFFFF", width=0.5)),
            text=text_labels, textposition="outside", cliponaxis=False,
            textfont=dict(size=9.5, color="#0F172A"),
            customdata=customdata,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Top-3 NOC share: %{x:.1f}%<br>"
                "Total medals: %{customdata[1]:,} across %{customdata[2]:,} NOCs<br>"
                "#1 NOC: %{customdata[3]} (%{customdata[4]} medals)<extra></extra>"
            ),
        )
    )
    apply_editorial_layout(
        fig, height=height, bargap=0.28,
        margin=dict(l=8, r=56, t=18, b=30),
        xaxis=dict(
            title=dict(text="Top-3 NOC Share of Medals (%)", font=dict(size=10.5, color="#64748B")),
            range=[0, 108],
            tickvals=[0, 20, 40, 60, 80, 100],
            ticktext=["0%", "20%", "40%", "60%", "80%", "100%"],
            gridcolor="#EDF2F7", zeroline=False, tickfont=dict(size=10, color="#64748B"),
        ),
        yaxis=dict(showgrid=False, categoryorder="array", categoryarray=y_labels, tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
    )
    return fig


def plot_team_ecosystem(
    filtered: dict[str, Any],
    mode: str = "rosters",
    height: int | None = 360,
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
            sub.pivot_table(index="discipline", columns="event_format", values="medal_type", aggfunc="count", fill_value=0)
            .reindex(top_sports)
            .iloc[::-1]
        )
        totals = pivot.sum(axis=1).replace(0, 1)
        pct_df = pivot.div(totals, axis=0) * 100.0
        y_labels = [_short_sport(s, 18) for s in pivot.index]

        fig = go.Figure()
        for fmt in ALL_EVENT_FORMATS:
            if fmt not in pivot.columns or pivot[fmt].sum() == 0:
                continue
            fig.add_trace(
                go.Bar(
                    name=fmt.replace("Pairs / Doubles", "Pairs"),
                    y=y_labels, x=pct_df[fmt].round(1), orientation="h",
                    marker=dict(color=_FORMAT_COLORS[fmt], line=dict(color="#FFFFFF", width=0.5)),
                    customdata=list(zip(pivot.index.tolist(), pivot[fmt].astype(int), totals.astype(int))),
                    hovertemplate="<b>%{customdata[0]}</b> — " + fmt + "<br>%{x:.1f}% (%{customdata[1]} of %{customdata[2]} medals)<extra></extra>",
                )
            )
        apply_editorial_layout(
            fig, height=height, show_top_legend=True, barmode="stack", bargap=0.28,
            margin=dict(l=8, r=18, t=36, b=30),
            xaxis=dict(
                title=dict(text="Share of Medals (%)", font=dict(size=10.5, color="#64748B")),
                range=[0, 100],
                tickvals=[0, 20, 40, 60, 80, 100],
                ticktext=["0%", "20%", "40%", "60%", "80%", "100%"],
                gridcolor="#EDF2F7", tickfont=dict(size=10, color="#64748B"),
            ),
            yaxis=dict(showgrid=False, categoryorder="array", categoryarray=y_labels, tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
        )
        return fig

    teams = filtered["teams"]
    if teams.empty:
        return _empty_figure("Team Ecosystem — Teams & Roster", height=height, message="No teams match selection")

    agg = (
        teams.groupby("discipline", as_index=False)
        .agg(team_count=("code", "size"), unique_nocs=("country_code", "nunique"), med_roster=("num_athletes", "median"), max_roster=("num_athletes", "max"))
        .sort_values(["team_count", "unique_nocs"], ascending=[False, False])
        .head(10)
        .iloc[::-1]
    )
    y_labels = [_short_sport(s, 18) for s in agg["discipline"]]
    text_labels = [
        f"{int(r.team_count)} (med {float(r.med_roster):.0f})" if pd.notna(r.med_roster) else f"{int(r.team_count)}"
        for r in agg.itertuples(index=False)
    ]
    customdata = list(zip(agg["discipline"].astype(str), agg["unique_nocs"].astype(int), agg["med_roster"].fillna(0).astype(float), agg["max_roster"].fillna(0).astype(int)))
    max_cnt = int(agg["team_count"].max())

    fig = go.Figure(
        go.Bar(
            y=y_labels, x=agg["team_count"].astype(int), orientation="h",
            marker=dict(color=PARIS_PALETTE["navy"], line=dict(color="#FFFFFF", width=0.5)),
            text=text_labels, textposition="outside", cliponaxis=False,
            textfont=dict(size=9.5, color="#0F172A"),
            customdata=customdata,
            hovertemplate="<b>%{customdata[0]}</b><br>Active teams: %{x:,} (%{customdata[1]:,} NOCs)<br>Median roster: %{customdata[2]:.0f} · Max: %{customdata[3]:,}<extra></extra>",
        )
    )
    apply_editorial_layout(
        fig, height=height, bargap=0.28,
        margin=dict(l=8, r=56, t=18, b=30),
        xaxis=dict(title=dict(text="Active Teams", font=dict(size=10.5, color="#64748B")), range=[0, max_cnt * 1.32 + 2], gridcolor="#EDF2F7", zeroline=False, tickfont=dict(size=10, color="#64748B")),
        yaxis=dict(showgrid=False, categoryorder="array", categoryarray=y_labels, tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
    )
    return fig


def plot_irm_and_outcomes(
    filtered: dict[str, Any],
    mode: str = "by_sport",
    height: int | None = 340,
) -> go.Figure:
    """Disruptions & outcomes with human-readable Qual Marks and IRM code labels."""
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
        y_labels = [_QUAL_MARK_LABELS.get(str(c), f"{c} · Status") for c in counts.index]
        top_sports = []
        for code in counts.index:
            sub_sp = qm.loc[qm["qm_str"] == code, "discipline_name"].value_counts()
            top_sports.append(f"{sub_sp.index[0]} ({int(sub_sp.iloc[0]):,})" if not sub_sp.empty else "—")
        fig = go.Figure(
            go.Bar(
                y=y_labels, x=counts.values.astype(int), orientation="h",
                marker=dict(color=PARIS_PALETTE["teal"], line=dict(color="#FFFFFF", width=0.5)),
                text=[f"{int(v):,}" for v in counts.values],
                textposition="outside", cliponaxis=False,
                textfont=dict(size=9.5, color="#0F172A"),
                customdata=top_sports,
                hovertemplate="<b>%{y}</b><br>Count: %{x:,}<br>Top sport: %{customdata}<extra></extra>",
            )
        )
        max_v = int(counts.max())
        apply_editorial_layout(
            fig, height=height, bargap=0.28,
            margin=dict(l=8, r=38, t=18, b=30),
            xaxis=dict(title=dict(text="Occurrences", font=dict(size=10.5, color="#64748B")), range=[0, max_v * 1.24 + 1], gridcolor="#EDF2F7", zeroline=False, tickfont=dict(size=10, color="#64748B")),
            yaxis=dict(showgrid=False, categoryorder="array", categoryarray=y_labels, tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
        )
        return fig

    irm_df = res[res["result_irm_clean"].notna()].copy()
    if irm_df.empty:
        return _empty_figure("IRM Breakdown" if mode == "irm_types" else "IRM Disruptions by Sport", height=height, message="Zero IRM disruptions in selection")

    if mode == "irm_types":
        counts = irm_df["result_irm_clean"].astype(str).value_counts().head(8).iloc[::-1]
        y_labels = [_IRM_LABELS.get(str(c), str(c)) for c in counts.index]
        fig = go.Figure(
            go.Bar(
                y=y_labels, x=counts.values.astype(int), orientation="h",
                marker=dict(color=PARIS_PALETTE["crimson"], line=dict(color="#FFFFFF", width=0.5)),
                text=[f"{int(v):,}" for v in counts.values],
                textposition="outside", cliponaxis=False,
                textfont=dict(size=9.5, color="#0F172A"),
                hovertemplate="<b>%{y}</b><br>Count: %{x:,}<extra></extra>",
            )
        )
        max_v = int(counts.max())
        apply_editorial_layout(
            fig, height=height, bargap=0.28,
            margin=dict(l=8, r=38, t=18, b=30),
            xaxis=dict(title=dict(text="Disruptions", font=dict(size=10.5, color="#64748B")), range=[0, max_v * 1.24 + 1], gridcolor="#EDF2F7", zeroline=False, tickfont=dict(size=10, color="#64748B")),
            yaxis=dict(showgrid=False, categoryorder="array", categoryarray=y_labels, tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
        )
        return fig

    irm_df["irm_bucket"] = irm_df["result_irm_clean"].astype(str).where(
        irm_df["result_irm_clean"].astype(str).isin(["DNF", "DNS", "DSQ"]), "Other"
    )
    sport_totals = res.groupby("discipline_name").size().to_dict()
    top_sports = irm_df["discipline_name"].value_counts().head(8).index.tolist()
    sub = irm_df[irm_df["discipline_name"].isin(top_sports)]
    pivot = (
        sub.pivot_table(index="discipline_name", columns="irm_bucket", values="participant_code", aggfunc="count", fill_value=0)
        .reindex(top_sports)
        .iloc[::-1]
    )
    row_sums = pivot.sum(axis=1)
    y_labels = [_short_sport(s, 18) for s in pivot.index]
    bucket_colors = {"DNF": PARIS_PALETTE["crimson"], "DNS": "#64748B", "DSQ": PARIS_PALETTE["gold"], "Other": PARIS_PALETTE["teal"]}
    rates = [round(int(row_sums[sp]) / max(int(sport_totals.get(sp, 1)), 1) * 100.0, 1) for sp in pivot.index]

    fig = go.Figure()
    for bkt in ("DNF", "DNS", "DSQ", "Other"):
        if bkt not in pivot.columns or pivot[bkt].sum() == 0:
            continue
        fig.add_trace(
            go.Bar(
                name=bkt, y=y_labels, x=pivot[bkt].astype(int), orientation="h",
                marker=dict(color=bucket_colors[bkt], line=dict(color="#FFFFFF", width=0.5)),
                customdata=list(zip(pivot.index.tolist(), row_sums.astype(int).tolist(), rates)),
                hovertemplate="<b>%{customdata[0]}</b> — " + bkt + "<br>Count: %{x:,} of %{customdata[1]:,} IRM (%{customdata[2]:.1f}% of entries)<extra></extra>",
            )
        )
    apply_editorial_layout(
        fig, height=height, show_top_legend=True, barmode="stack", bargap=0.28,
        margin=dict(l=8, r=18, t=36, b=30),
        xaxis=dict(title=dict(text="IRM Occurrences", font=dict(size=10.5, color="#64748B")), gridcolor="#EDF2F7", zeroline=False, tickfont=dict(size=10, color="#64748B")),
        yaxis=dict(showgrid=False, categoryorder="array", categoryarray=y_labels, tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
    )
    return fig


def _is_true_medal_final(stage_raw: str) -> bool:
    """Return True only if a stage awards Gold/Silver/Bronze (never Final B–Z or classifications)."""
    if not stage_raw:
        return False
    if _NON_MEDAL_FINAL_RE.search(stage_raw):
        return False
    return bool(re.search(r"Final\s*A\b|\bFinal\b|Gold\s+Medal|Bronze\s+Medal", stage_raw, re.IGNORECASE))


def render_results_table_html(
    filtered: dict[str, Any],
    stage_filter: str = "finals",
    max_rows: int = 30,
) -> str:
    """Executive Stage Results drill-down table with accurate medal-tag logic (Final B never Gold)."""
    res = filtered["results"]
    stage_filter = stage_filter if stage_filter in ("finals", "semis", "irm", "all") else "finals"

    if res.empty:
        return render_exec_table_html([], [], empty_msg="No stage results match the current filter selection.")

    stage_txt = res["stage"].fillna("").astype(str)
    if stage_filter == "finals":
        sub = res[
            stage_txt.str.contains(r"Final|Gold|Bronze", case=False, regex=True)
            & (~stage_txt.str.contains(r"Quarterfinal|Semifinal|1/8|1/16|1/32", case=False, regex=True))
        ].copy()
        # Sort true medal finals ahead of Final B / classifications
        sub["_is_medal_final"] = sub["stage"].fillna("").astype(str).map(_is_true_medal_final)
        sub = sub.sort_values(
            by=["_is_medal_final", "rank_num", "date", "discipline_name"],
            ascending=[False, True, False, True],
            na_position="last",
        )
    elif stage_filter == "semis":
        sub = res[stage_txt.str.contains(r"Semifinal", case=False, regex=True)].copy()
        sub = sub.sort_values(by=["rank_num", "date", "discipline_name"], ascending=[True, False, True], na_position="last")
    elif stage_filter == "irm":
        sub = res[res["result_irm_clean"].notna()].copy()
        sub = sub.sort_values(by=["date", "discipline_name"], ascending=[False, True])
    else:
        sub = res.sort_values(by=["rank_num", "date", "discipline_name"], ascending=[True, False, True], na_position="last").copy()

    total_matching = int(len(sub))
    if total_matching == 0:
        return render_exec_table_html([], [], meta_text="0 matching rows", empty_msg="No rows match this stage view.")

    headers = [
        {"label": "Sport", "pin": True, "min_w": "125px"},
        {"label": "Event", "min_w": "175px"},
        {"label": "Stage", "min_w": "125px"},
        {"label": "Participant", "min_w": "185px"},
        {"label": "NOC", "min_w": "56px"},
        {"label": "Rank", "align": "right", "min_w": "56px"},
        {"label": "Result", "align": "right", "min_w": "86px"},
        {"label": "Outcome", "align": "center", "min_w": "74px"},
    ]

    rows = []
    for r in sub.head(max_rows).itertuples(index=False):
        st_raw = _clean_text(r.stage)
        rank_val = r.rank_num
        rank_txt = f"#{int(rank_val)}" if pd.notna(rank_val) else "—"
        result_txt = _clean_text(r.result) or "—"
        irm = _clean_text(r.result_irm_clean)
        wlt = _clean_text(r.result_WLT)
        qm = _clean_text(r.qualification_mark)

        if irm:
            tag_html = f'<span class="r-pill r-irm">{html.escape(irm)}</span>'
        elif stage_filter == "finals" and _is_true_medal_final(st_raw) and pd.notna(rank_val):
            rk = int(rank_val)
            if "bronze medal" in st_raw.lower():
                tag_html = '<span class="r-pill r-b">B</span>' if rk == 1 else '<span class="cell-muted">—</span>'
            elif rk in (1, 2, 3):
                cls = {1: "r-g", 2: "r-s", 3: "r-b"}[rk]
                lbl = {1: "G", 2: "S", 3: "B"}[rk]
                tag_html = f'<span class="r-pill {cls}">{lbl}</span>'
            else:
                tag_html = '<span class="cell-muted">—</span>'
        elif wlt in ("W", "L", "T"):
            cls = "r-w" if wlt == "W" else "r-s"
            tag_html = f'<span class="r-pill {cls}">{html.escape(wlt)}</span>'
        elif qm:
            tag_html = f'<span class="r-pill r-q">{html.escape(qm[:5])}</span>'
        else:
            tag_html = '<span class="cell-muted">—</span>'

        rows.append(
            [
                {"text": _clean_text(r.discipline_name), "class": "cell-sport"},
                {"text": _clean_text(r.event_name)},
                {"text": st_raw, "class": "cell-muted"},
                {"text": _clean_text(r.participant_name), "class": "cell-strong"},
                {"text": _clean_text(r.participant_country_code), "class": "cell-noc"},
                {"text": rank_txt},
                {"text": result_txt},
                {"html": tag_html},
            ]
        )

    return render_exec_table_html(
        headers,
        rows,
        meta_text=f"Showing {len(rows):,} of {total_matching:,} matching stage results · true medal finals tagged G/S/B",
        max_height_px=370,
    )
