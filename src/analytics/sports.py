"""Tab 4 Sports, Teams & Results — Dominance, Ecosystem, IRM/Qual Marks & Safe Medal Tagging."""

from functools import lru_cache
import html
import re
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.analytics.filters import ALL_EVENT_FORMATS, PARIS_PALETTE, load_datasets
from src.ml.advancement import (
    _FINAL_NEG_RE,
    _FINAL_POS_RE,
    _SUMMARY_RE,
    classify_stage_bucket,
)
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
    """Team ecosystem: Team counts & median roster sizes, 100% format mix, or 45-sport DNA scatter."""
    mode = mode if mode in ("rosters", "format_mix", "sport_dna") else "rosters"
    if mode == "sport_dna":
        ath = filtered["athletes"]
        if ath.empty:
            return _empty_figure("Sport Structural DNA", height=height, message="No athletes match selection")
        judged_sports = _get_judged_sports()
        work = ath.copy()
        work["_is_fem"] = (work["gender"] == "Female").astype(float)
        work["_is_team"] = work["is_team_athlete"].fillna(False).astype(bool).astype(float)
        agg = work.groupby("primary_discipline", as_index=False).agg(
            n_athletes=("code", "size"),
            mean_age=("age", "mean"),
            n_nocs=("country_code", "nunique"),
            female_pct=("_is_fem", lambda s: float(s.mean() * 100.0)),
            team_share_pct=("_is_team", lambda s: float(s.mean() * 100.0)),
        ).dropna(subset=["mean_age"])
        if agg.empty:
            return _empty_figure("Sport Structural DNA", height=height, message="No age data matches selection")

        agg["archetype"] = [
            "Judged / Artistic"
            if sp in judged_sports
            else ("Team-Heavy (≥50%)" if tm >= 50.0 else "Individual / Race & Combat")
            for sp, tm in zip(agg["primary_discipline"].astype(str), agg["team_share_pct"])
        ]
        # Greedy collision-free landmark labels (suppressed on small/flat country slices)
        label_positions: dict[str, str] = {}
        if len(agg) > 15 and int(agg["n_nocs"].nunique()) > 3:
            x_span = max(float(agg["mean_age"].max() - agg["mean_age"].min()), 1.0)
            y_span = max(float(agg["n_nocs"].max() - agg["n_nocs"].min()), 1.0)
            candidates = pd.concat(
                [
                    agg.nlargest(2, "n_nocs"),
                    agg.nlargest(1, "mean_age"),
                    agg.nsmallest(1, "mean_age"),
                    agg.nlargest(4, "n_athletes"),
                ],
                ignore_index=True,
            ).drop_duplicates(subset=["primary_discipline"])
            placed: list[tuple[float, float]] = []
            for row in candidates.itertuples(index=False):
                nx = float(row.mean_age) / x_span
                ny = float(row.n_nocs) / y_span
                if any(abs(nx - px) < 0.22 and abs(ny - py) < 0.16 for px, py in placed):
                    continue
                placed.append((nx, ny))
                sp_name = str(row.primary_discipline)
                # Put lowest-edge points below bubble so text never enters the middle cluster
                label_positions[sp_name] = "bottom center" if float(row.n_nocs) < float(agg["n_nocs"].max()) * 0.22 else "top center"
        max_n = max(float(agg["n_athletes"].max()), 1.0)
        arch_colors = {
            "Individual / Race & Combat": PARIS_PALETTE["teal"],
            "Team-Heavy (≥50%)": PARIS_PALETTE["navy"],
            "Judged / Artistic": PARIS_PALETTE["gold"],
        }
        fig = go.Figure()
        for arch_name in ("Individual / Race & Combat", "Team-Heavy (≥50%)", "Judged / Artistic"):
            sub = agg[agg["archetype"] == arch_name]
            if sub.empty:
                continue
            sizes = 10.0 + np.sqrt(sub["n_athletes"].to_numpy(dtype=float) / max_n) * 24.0
            texts = [_short_sport(sp, 14) if sp in label_positions else "" for sp in sub["primary_discipline"]]
            text_pos = [label_positions.get(str(sp), "top center") for sp in sub["primary_discipline"]]
            customdata = list(
                zip(
                    sub["primary_discipline"].astype(str),
                    sub["n_athletes"].astype(int),
                    sub["female_pct"].round(1),
                    sub["team_share_pct"].round(1),
                )
            )
            fig.add_trace(
                go.Scatter(
                    name=arch_name,
                    x=sub["mean_age"].round(2),
                    y=sub["n_nocs"].astype(int),
                    mode="markers+text" if any(texts) else "markers",
                    text=texts if any(texts) else None,
                    textposition=text_pos if any(texts) else None,
                    textfont=dict(size=9.5, color="#334155"),
                    marker=dict(
                        size=sizes,
                        color=arch_colors[arch_name],
                        opacity=0.84,
                        line=dict(color="#FFFFFF", width=1.0),
                    ),
                    customdata=customdata,
                    hovertemplate=(
                        "<b>%{customdata[0]}</b> (" + arch_name + ")<br>"
                        "Mean age: %{x:.1f} yrs · Competing NOCs: %{y:,}<br>"
                        "Athletes: %{customdata[1]:,} · Female: %{customdata[2]:.1f}% · Team: %{customdata[3]:.1f}%<extra></extra>"
                    ),
                )
            )
        max_y = max(int(agg["n_nocs"].max()), 5)
        min_y = int(agg["n_nocs"].min())
        y_lo = min(-8.0, min_y - max_y * 0.12) if label_positions else min(0.0, min_y - 1.0)
        apply_editorial_layout(
            fig,
            height=height,
            show_top_legend=True,
            margin=dict(l=46, r=24, t=38, b=34),
            xaxis=dict(
                title=dict(text="Mean Athlete Age (years)", font=dict(size=10.5, color="#64748B")),
                gridcolor="#EDF2F7",
                zeroline=False,
                tickfont=dict(size=10, color="#64748B"),
            ),
            yaxis=dict(
                title=dict(text="Competing Countries (NOC Reach)", font=dict(size=10.5, color="#64748B")),
                range=[y_lo, max_y * 1.18 + 2],
                gridcolor="#EDF2F7",
                zeroline=False,
                tickfont=dict(size=10, color="#64748B"),
            ),
        )
        return fig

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


@lru_cache(maxsize=1)
def _get_multi_stage_event_codes() -> frozenset[str]:
    """Compute true multi-stage events once on the full results table (prevents country-slice bias)."""
    res = load_datasets()["results"]
    stage_str = res["stage"].fillna("").astype(str)
    is_summary = stage_str.str.contains(_SUMMARY_RE)
    is_true_final = stage_str.str.contains(_FINAL_POS_RE) & ~stage_str.str.contains(_FINAL_NEG_RE)
    fin_events = set(res.loc[is_true_final, "event_code"].dropna().astype(str).unique())
    nonfin_events = set(res.loc[~is_true_final & ~is_summary, "event_code"].dropna().astype(str).unique())
    return frozenset(fin_events & nonfin_events)


@lru_cache(maxsize=1)
def _get_judged_sports() -> frozenset[str]:
    """Identify judged/subjective disciplines once from full technical officials table."""
    tech = load_datasets()["technical_officials"]
    out: set[str] = set()
    for row in tech.itertuples(index=False):
        if "judge" in str(getattr(row, "function", "") or "").lower():
            raw = getattr(row, "disciplines", None)
            if pd.notna(raw):
                for tok in str(raw).split("|"):
                    t = tok.strip()
                    if t:
                        out.add(t)
    return frozenset(out)


def plot_road_to_final_funnel(
    filtered: dict[str, Any],
    mode: str = "by_round",
    height: int | None = 350,
) -> go.Figure:
    """Stage-to-final pass-through rates across multi-stage events (setup for Road to Final)."""
    mode = "by_sport" if mode == "by_sport" else "by_round"
    res = filtered["results"]
    if res.empty:
        return _empty_figure("Road-to-Final Advancement Funnel", height=height)

    multi_events = _get_multi_stage_event_codes()
    sub = res[res["event_code"].astype(str).isin(multi_events)].copy()
    if sub.empty:
        return _empty_figure("Road-to-Final Advancement Funnel", height=height, message="No multi-stage events match selection")

    stage_str = sub["stage"].fillna("").astype(str)
    is_summary = stage_str.str.contains(_SUMMARY_RE)
    is_true_final = stage_str.str.contains(_FINAL_POS_RE) & ~stage_str.str.contains(_FINAL_NEG_RE)

    fin_pairs = set(
        zip(
            sub.loc[is_true_final, "event_code"].astype(str),
            sub.loc[is_true_final, "participant_code"].astype(str),
        )
    )
    non_fin = sub.loc[(~is_true_final) & (~is_summary)].copy()
    if non_fin.empty:
        return _empty_figure("Road-to-Final Advancement Funnel", height=height, message="No qualifying rounds match selection")

    non_fin["event_code_str"] = non_fin["event_code"].astype(str)
    non_fin["participant_code_str"] = non_fin["participant_code"].astype(str)
    non_fin["stage_bucket"] = stage_str.loc[non_fin.index].map(classify_stage_bucket)
    non_fin["reached_final"] = [
        1 if (ec, pc) in fin_pairs else 0
        for ec, pc in zip(non_fin["event_code_str"], non_fin["participant_code_str"])
    ]

    if mode == "by_sport":
        per_entry = non_fin.drop_duplicates(subset=["event_code_str", "participant_code_str"], keep="first")
        agg = per_entry.groupby("discipline_name", as_index=False).agg(
            entries=("reached_final", "size"),
            advanced=("reached_final", "sum"),
        )
        agg["rate_pct"] = agg["advanced"] / np.maximum(agg["entries"], 1) * 100.0
        pool = agg[agg["entries"] >= 20]
        if len(pool) < 6:
            pool = agg[agg["entries"] >= 5]
        if pool.empty:
            pool = agg
        ordered = pool.sort_values(["rate_pct", "entries", "discipline_name"], ascending=[True, False, True])
        if len(ordered) > 12:
            sel = pd.concat([ordered.head(6), ordered.tail(6)], ignore_index=True).drop_duplicates(subset=["discipline_name"])
            sel = sel.sort_values(["rate_pct", "discipline_name"], ascending=[False, True])
        else:
            sel = ordered.sort_values(["rate_pct", "discipline_name"], ascending=[False, True])
        y_labels = [_short_sport(s, 18) for s in sel["discipline_name"]]
        colors = [
            PARIS_PALETTE["crimson"] if r < 20.0 else (PARIS_PALETTE["gold"] if r < 40.0 else PARIS_PALETTE["teal"])
            for r in sel["rate_pct"]
        ]
        text_labels = [f"{r.rate_pct:.0f}% ({int(r.advanced)}/{int(r.entries)})" for r in sel.itertuples(index=False)]
        customdata = list(zip(sel["discipline_name"].astype(str), sel["advanced"].astype(int), sel["entries"].astype(int)))
        fig = go.Figure(
            go.Bar(
                y=y_labels,
                x=sel["rate_pct"].round(1),
                orientation="h",
                marker=dict(color=colors, line=dict(color="#FFFFFF", width=0.5)),
                text=text_labels,
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=9.5, color="#0F172A"),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Event entries reaching Final: %{x:.1f}% (%{customdata[1]:,}/%{customdata[2]:,})<extra></extra>"
                ),
            )
        )
        apply_editorial_layout(
            fig,
            height=height,
            bargap=0.28,
            margin=dict(l=8, r=92, t=18, b=32),
            xaxis=dict(
                title=dict(text="Entries Reaching Medal Final (%) · tightest vs most open", font=dict(size=10.5, color="#64748B")),
                range=[0, 112],
                tickvals=[0, 25, 50, 75, 100],
                ticktext=["0%", "25%", "50%", "75%", "100%"],
                gridcolor="#EDF2F7",
                zeroline=False,
                tickfont=dict(size=10, color="#64748B"),
            ),
            yaxis=dict(showgrid=False, categoryorder="array", categoryarray=y_labels[::-1], tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
        )
        return fig

    # Default: by_round
    dedup = non_fin.drop_duplicates(subset=["event_code_str", "stage_bucket", "participant_code_str"], keep="first")
    stage_order = [
        "Elimination Round",
        "Heat / Qualification",
        "Pool / Preliminary",
        "Repechage / Playoff",
        "Round of 16",
        "Quarterfinal",
        "Semifinal",
    ]
    agg = dedup.groupby("stage_bucket", as_index=False).agg(
        entries=("reached_final", "size"),
        advanced=("reached_final", "sum"),
    )
    agg["rate_pct"] = agg["advanced"] / np.maximum(agg["entries"], 1) * 100.0
    agg = agg.set_index("stage_bucket").reindex([s for s in stage_order if s in set(agg["stage_bucket"])]).reset_index()
    if agg.empty:
        return _empty_figure("Road-to-Final Advancement Funnel", height=height)

    # Display progression top-to-bottom: early rounds top -> Semifinal bottom
    y_labels = agg["stage_bucket"].astype(str).tolist()
    palette_ramp = {
        "Elimination Round": "#64748B",
        "Heat / Qualification": "#475569",
        "Pool / Preliminary": "#334155",
        "Repechage / Playoff": "#0284C7",
        "Round of 16": "#0F766E",
        "Quarterfinal": "#0D9488",
        "Semifinal": PARIS_PALETTE["gold"],
    }
    colors = [palette_ramp.get(s, PARIS_PALETTE["teal"]) for s in y_labels]
    text_labels = [f"{r.rate_pct:.1f}% ({int(r.advanced):,}/{int(r.entries):,})" for r in agg.itertuples(index=False)]
    customdata = list(zip(agg["advanced"].astype(int), agg["entries"].astype(int)))

    fig = go.Figure(
        go.Bar(
            y=y_labels,
            x=agg["rate_pct"].round(1),
            orientation="h",
            marker=dict(color=colors, line=dict(color="#FFFFFF", width=0.5)),
            text=text_labels,
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=9.5, color="#0F172A"),
            customdata=customdata,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Advanced to Final: %{x:.1f}% (%{customdata[0]:,} of %{customdata[1]:,})<extra></extra>"
            ),
        )
    )
    max_x = max(float(agg["rate_pct"].max()), 20.0)
    apply_editorial_layout(
        fig,
        height=height,
        bargap=0.30,
        margin=dict(l=8, r=104, t=18, b=32),
        xaxis=dict(
            title=dict(text="Round Entrants Advancing to Medal Final (%)", font=dict(size=10.5, color="#64748B")),
            range=[0, min(115.0, max_x * 1.32 + 6.0)],
            tickvals=[0, 25, 50, 75, 100],
            ticktext=["0%", "25%", "50%", "75%", "100%"],
            gridcolor="#EDF2F7",
            zeroline=False,
            tickfont=dict(size=10, color="#64748B"),
        ),
        yaxis=dict(showgrid=False, categoryorder="array", categoryarray=y_labels[::-1], tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
    )
    return fig


def plot_head_to_head_analytics(
    filtered: dict[str, Any],
    mode: str = "by_noc",
    height: int | None = 350,
) -> go.Figure:
    """Head-to-head W/L win rates & bout volume (setup for Match Winner A vs. B)."""
    mode = "by_sport" if mode == "by_sport" else "by_noc"
    res = filtered["results"]
    if res.empty or "result_WLT" not in res.columns:
        return _empty_figure("Head-to-Head Match Win Rates", height=height)

    wl = res[res["result_WLT"].isin(["W", "L"])].copy()
    if wl.empty:
        return _empty_figure("Head-to-Head Match Win Rates", height=height, message="No W/L head-to-head bouts match selection")

    wl["_w"] = (wl["result_WLT"] == "W").astype(int)
    wl["_l"] = (wl["result_WLT"] == "L").astype(int)
    n_active_nocs = int(wl["participant_country_code"].dropna().nunique())

    if mode == "by_sport":
        if n_active_nocs <= 3:
            agg = (
                wl.groupby("discipline_name", as_index=False)
                .agg(wins=("_w", "sum"), losses=("_l", "sum"))
            )
            agg["bouts"] = agg["wins"] + agg["losses"]
            agg["win_pct"] = agg["wins"] / np.maximum(agg["bouts"], 1) * 100.0
            agg = agg.sort_values(["bouts", "wins", "discipline_name"], ascending=[True, True, False]).tail(12)
            y_labels = [_short_sport(s, 18) for s in agg["discipline_name"]]
            fig = go.Figure()
            fig.add_trace(
                go.Bar(
                    name="Wins",
                    y=y_labels,
                    x=agg["wins"].astype(int),
                    orientation="h",
                    marker=dict(color=PARIS_PALETTE["teal"], line=dict(color="#FFFFFF", width=0.5)),
                    customdata=list(zip(agg["discipline_name"].astype(str), agg["bouts"].astype(int), agg["win_pct"].round(1))),
                    hovertemplate="<b>%{customdata[0]}</b><br>Wins: %{x:,} of %{customdata[1]:,} (%{customdata[2]:.1f}%)<extra></extra>",
                )
            )
            fig.add_trace(
                go.Bar(
                    name="Losses",
                    y=y_labels,
                    x=agg["losses"].astype(int),
                    orientation="h",
                    marker=dict(color=PARIS_PALETTE["crimson"], line=dict(color="#FFFFFF", width=0.5)),
                    customdata=list(zip(agg["discipline_name"].astype(str), agg["bouts"].astype(int), agg["win_pct"].round(1))),
                    hovertemplate="<b>%{customdata[0]}</b><br>Losses: %{x:,} of %{customdata[1]:,} (Win rate %{customdata[2]:.1f}%)<extra></extra>",
                )
            )
            apply_editorial_layout(
                fig,
                height=height,
                show_top_legend=True,
                barmode="stack",
                bargap=0.28,
                margin=dict(l=8, r=28, t=36, b=32),
                xaxis=dict(title=dict(text="Head-to-Head Bouts (selected NOCs)", font=dict(size=10.5, color="#64748B")), gridcolor="#EDF2F7", zeroline=False, tickfont=dict(size=10, color="#64748B")),
                yaxis=dict(showgrid=False, categoryorder="array", categoryarray=y_labels, tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
            )
            return fig

        wl["_is_team"] = (wl["participant_type"] == "Team").astype(float)
        agg = wl.groupby("discipline_name", as_index=False).agg(
            bouts=("_w", "sum"),
            team_share=("_is_team", "mean"),
            n_nocs=("participant_country_code", "nunique"),
        )
        agg = agg[agg["bouts"] > 0].sort_values(["bouts", "discipline_name"], ascending=[False, True]).head(12).iloc[::-1]
        if agg.empty:
            return _empty_figure("Head-to-Head Match Win Rates", height=height)
        y_labels = [_short_sport(s, 18) for s in agg["discipline_name"]]
        is_tm = agg["team_share"] >= 0.5
        colors = [PARIS_PALETTE["navy"] if t else PARIS_PALETTE["teal"] for t in is_tm]
        text_labels = [f"{int(b):,} bouts" for b in agg["bouts"]]
        customdata = list(
            zip(
                agg["discipline_name"].astype(str),
                ["Team" if t else "Individual" for t in is_tm],
                agg["n_nocs"].astype(int),
            )
        )
        max_b = max(int(agg["bouts"].max()), 1)
        fig = go.Figure(
            go.Bar(
                y=y_labels,
                x=agg["bouts"].astype(int),
                orientation="h",
                marker=dict(color=colors, line=dict(color="#FFFFFF", width=0.5)),
                text=text_labels,
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=9.5, color="#0F172A"),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                    "Total W/L matches: %{x:,} · NOCs: %{customdata[2]:,}<extra></extra>"
                ),
            )
        )
        apply_editorial_layout(
            fig,
            height=height,
            bargap=0.28,
            margin=dict(l=8, r=78, t=18, b=32),
            xaxis=dict(
                title=dict(text="Head-to-Head Bouts (teal = Individual · navy = Team)", font=dict(size=10.5, color="#64748B")),
                range=[0, max_b * 1.28 + 1],
                gridcolor="#EDF2F7",
                zeroline=False,
                tickfont=dict(size=10, color="#64748B"),
            ),
            yaxis=dict(showgrid=False, categoryorder="array", categoryarray=y_labels, tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
        )
        return fig

    # Default: by_noc
    agg = wl.groupby("participant_country_code", as_index=False).agg(
        wins=("_w", "sum"),
        losses=("_l", "sum"),
    )
    agg["bouts"] = agg["wins"] + agg["losses"]
    agg = agg[agg["bouts"] > 0].copy()
    if agg.empty:
        return _empty_figure("Head-to-Head Match Win Rates", height=height)
    agg["win_pct"] = agg["wins"] / agg["bouts"] * 100.0

    for min_b in (15, 8, 3, 1):
        pool = agg[agg["bouts"] >= min_b]
        if len(pool) >= 8 or min_b == 1:
            break
    top = (
        pool.sort_values(["win_pct", "wins", "participant_country_code"], ascending=[False, False, True])
        .head(12)
        .iloc[::-1]
    )
    y_labels = top["participant_country_code"].astype(str).tolist()
    colors = [PARIS_PALETTE["teal"] if w >= 50.0 else "#64748B" for w in top["win_pct"]]
    text_labels = [f"{r.win_pct:.0f}% ({int(r.wins)}W–{int(r.losses)}L)" for r in top.itertuples(index=False)]
    customdata = list(zip(top["wins"].astype(int), top["losses"].astype(int), top["bouts"].astype(int)))

    fig = go.Figure(
        go.Bar(
            y=y_labels,
            x=top["win_pct"].round(1),
            orientation="h",
            marker=dict(color=colors, line=dict(color="#FFFFFF", width=0.5)),
            text=text_labels,
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=9.5, color="#0F172A"),
            customdata=customdata,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Win rate: %{x:.1f}%<br>"
                "Record: %{customdata[0]}W–%{customdata[1]}L (%{customdata[2]} bouts)<extra></extra>"
            ),
        )
    )
    fig.add_vline(x=50, line_width=1.1, line_dash="dash", line_color="#94A3B8")
    apply_editorial_layout(
        fig,
        height=height,
        bargap=0.28,
        margin=dict(l=8, r=98, t=18, b=32),
        xaxis=dict(
            title=dict(text="Match Win Rate (%) · dashed = 50% parity", font=dict(size=10.5, color="#64748B")),
            range=[0, 114],
            tickvals=[0, 25, 50, 75, 100],
            ticktext=["0%", "25%", "50%", "75%", "100%"],
            gridcolor="#EDF2F7",
            zeroline=False,
            tickfont=dict(size=10, color="#64748B"),
        ),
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
