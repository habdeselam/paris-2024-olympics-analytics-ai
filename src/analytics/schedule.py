"""Tab 5 Venues & Schedule Ops — Venue Map, Gantt, Peak Load, Fixed Sort & Utilization Table."""

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.analytics.filters import PARIS_PALETTE
from src.ui.chart_theme import (
    PLOTLY_FONT_FAMILY,
    apply_editorial_layout,
    make_empty_figure,
)
from src.ui.components import render_exec_table_html

_FONT_FAMILY = PLOTLY_FONT_FAMILY

_REGION_COLORS: dict[str, str] = {
    "Paris": "#0F766E",
    "Île-de-France": "#D97706",
    "Other France": "#1E293B",
    "French Polynesia (Tahiti)": "#B91C1C",
}

_REGION_SHORT: dict[str, str] = {
    "Paris": "Paris",
    "Île-de-France": "ÎdF",
    "Other France": "Other FR",
    "French Polynesia (Tahiti)": "Tahiti",
}

_HOUR_BLOCKS: list[str] = [
    "00–07 (Tahiti)",
    "08–09",
    "10–11",
    "12–13",
    "14–15",
    "16–17",
    "18–19",
    "20–23",
]


def _empty_figure(
    headline: str,
    height: int | None = 320,
    message: str = "No data matches current filters",
) -> go.Figure:
    return make_empty_figure(headline, height=height, message=message)


def _short_venue(name: str, max_len: int = 20) -> str:
    s = (
        str(name)
        .replace("Vaires-sur-Marne Nautical Stadium", "Vaires-sur-Marne")
        .replace("Champ de Mars Arena", "Champ de Mars")
        .replace("Paris La Defense Arena", "La Defense Arena")
        .replace("Porte de La Chapelle Arena", "La Chapelle Arena")
        .replace("Saint-Quentin-en-Yvelines", "St-Quentin")
        .replace("Geoffroy-Guichard Stadium", "St-Étienne")
        .replace("Marseille Marina", "Marseille Marina")
        .replace("St-Quentin Velodrome", "St-Quentin Vel.")
        .replace("Stade Roland-Garros", "Roland-Garros")
    )
    return s if len(s) <= max_len else s[: max_len - 1].rstrip() + "…"


def _hour_to_block(hour: int) -> str:
    if hour < 8:
        return "00–07 (Tahiti)"
    if hour < 10:
        return "08–09"
    if hour < 12:
        return "10–11"
    if hour < 14:
        return "12–13"
    if hour < 16:
        return "14–15"
    if hour < 18:
        return "16–17"
    if hour < 20:
        return "18–19"
    return "20–23"


def compute_schedule_kpis(filtered: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute 5 operational KPI cards for Venues & Schedule Ops."""
    sch = filtered["schedules"]
    vc = filtered["venues_coords"]
    total_venues = int(len(vc))

    n_sess = int(len(sch))
    if n_sess > 0:
        n_fin = int((sch["status"] == "FINISHED").sum())
        n_days = int(sch["day"].dropna().nunique())
        pct = n_fin / n_sess * 100.0
        sess_sub = f"{n_fin:,} completed ({pct:.1f}%) across {n_days} days"
        sess_chip = f"{n_days} days"
    else:
        sess_sub, sess_chip = "No matching sessions", "—"

    if n_sess > 0:
        med_sch = sch[sch["is_medal_session"].fillna(False).astype(bool)]
        n_med = int(len(med_sch))
        med_pct = n_med / n_sess * 100.0
        peak_str = f"Peak {pd.Timestamp(med_sch['day'].value_counts().idxmax()).strftime('%b %d')}" if (not med_sch.empty and med_sch["day"].notna().any()) else "No finals"
        med_sub = f"{med_pct:.1f}% of sessions · {peak_str}"
        med_chip, med_tone = f"{med_pct:.0f}% finals", "gold" if n_med > 0 else "neutral"
    else:
        n_med, med_sub, med_chip, med_tone = 0, "No matching sessions", "—", "neutral"

    if n_sess > 0:
        active_set = set(sch["venue_canonical"].dropna().astype(str).unique())
        active_vc = vc[vc["venue"].astype(str).isin(active_set)]
        n_active = int(len(active_vc))
        reg_counts = active_vc["region"].value_counts().to_dict()
        parts = [f"{reg_counts[r]} {short}" for r, short in (("Paris", "PAR"), ("Île-de-France", "ÎdF"), ("Other France", "FR"), ("French Polynesia (Tahiti)", "TH")) if reg_counts.get(r, 0) > 0]
        ven_sub = " · ".join(parts) if parts else "No geocoded venues"
        ven_chip, ven_tone = f"{n_active}/{total_venues}", "teal" if n_active > 0 else "neutral"
    else:
        n_active, ven_sub, ven_chip, ven_tone = 0, "No active venues", f"0/{total_venues}", "neutral"

    non_cer = sch[~sch["is_ceremony"].fillna(False).astype(bool)] if n_sess > 0 else sch
    if not non_cer.empty and non_cer["venue_canonical"].notna().any():
        v_grp = (
            non_cer.groupby("venue_canonical", as_index=False)
            .agg(tot=("status", "size"), med=("is_medal_session", lambda s: int(s.fillna(False).astype(bool).sum())))
            .sort_values(["tot", "med"], ascending=[False, False])
            .iloc[0]
        )
        busy_name = _short_venue(str(v_grp["venue_canonical"]), 18)
        busy_tot = int(v_grp["tot"])
        busy_sub = f"{busy_tot:,} sessions · {int(v_grp['med']):,} medal finals"
        busy_chip = f"{busy_tot:,} sess"
    else:
        busy_name, busy_tot, busy_sub, busy_chip = "—", 0, "No venue sessions", "—"

    if n_sess > 0:
        canc = sch[sch["is_cancelled"].fillna(False).astype(bool)]
        n_canc = int(len(canc))
        canc_pct = n_canc / n_sess * 100.0
        if n_canc > 0:
            top_sp = canc["discipline"].value_counts()
            canc_sub = f"{canc_pct:.1f}% rate · Mostly {top_sp.index[0]} ({int(top_sp.iloc[0])})"
            canc_chip, canc_tone = f"{canc_pct:.1f}%", "alert"
        else:
            canc_sub, canc_chip, canc_tone = "0% · No cancellations", "0%", "teal"
    else:
        n_canc, canc_sub, canc_chip, canc_tone = 0, "No matching sessions", "—", "neutral"

    return [
        {"key": "events", "title": "Total Sessions", "value": n_sess, "value_fmt": f"{n_sess:,}", "subtitle": sess_sub, "chip": sess_chip, "chip_tone": "neutral"},
        {"key": "medals", "title": "Medal Sessions", "value": n_med, "value_fmt": f"{n_med:,}", "subtitle": med_sub, "chip": med_chip, "chip_tone": med_tone},
        {"key": "countries", "title": "Active Venues", "value": n_active, "value_fmt": f"{n_active} / {total_venues}", "subtitle": ven_sub, "chip": ven_chip, "chip_tone": ven_tone},
        {"key": "athletes", "title": "Busiest Venue", "value": busy_tot, "value_fmt": busy_name, "subtitle": busy_sub, "chip": busy_chip, "chip_tone": "neutral"},
        {"key": "sports", "title": "Cancelled Sessions", "value": n_canc, "value_fmt": f"{n_canc:,}", "subtitle": canc_sub, "chip": canc_chip, "chip_tone": canc_tone},
    ]


def plot_venue_map(
    filtered: dict[str, Any],
    region_view: str = "paris",
    height: int | None = 360,
) -> go.Figure:
    """Interactive Scattermap of the 35 geocoded venues (Paris / All France / Tahiti)."""
    sch = filtered["schedules"]
    vc = filtered["venues_coords"].copy()
    region_view = region_view if region_view in ("paris", "france", "tahiti") else "paris"

    presets = {
        "paris": (dict(lat=48.865, lon=2.31), 9.9, "Venue Map — Paris & Île-de-France"),
        "france": (dict(lat=45.9, lon=2.4), 4.0, "Venue Map — All France Footprint"),
        "tahiti": (dict(lat=-17.847, lon=-149.267), 9.8, "Venue Map — Teahupo'o, Tahiti"),
    }
    center, zoom, title = presets[region_view]

    non_cer = sch[~sch["is_ceremony"].fillna(False).astype(bool)] if not sch.empty else sch
    if not non_cer.empty:
        v_agg = (
            non_cer.dropna(subset=["venue_canonical"])
            .groupby("venue_canonical", as_index=False)
            .agg(
                total_sessions=("status", "size"),
                medal_sessions=("is_medal_session", lambda s: int(s.fillna(False).astype(bool).sum())),
                cancelled_sessions=("is_cancelled", lambda s: int(s.fillna(False).astype(bool).sum())),
                sports=("discipline", lambda s: ", ".join(sorted(s.dropna().astype(str).unique())[:4])),
            )
        )
        merged = vc.merge(v_agg, left_on="venue", right_on="venue_canonical", how="left")
    else:
        merged = vc.copy()
        merged["total_sessions"] = 0
        merged["medal_sessions"] = 0
        merged["cancelled_sessions"] = 0
        merged["sports"] = ""

    for col in ("total_sessions", "medal_sessions", "cancelled_sessions"):
        merged[col] = merged[col].fillna(0).astype(int)
    merged["sports"] = merged["sports"].fillna("Ceremony / Non-comp.").replace("", "—")

    if not filtered["active_filters"]["is_unfiltered"]:
        merged = merged[merged["total_sessions"] > 0]
    if merged.empty:
        return _empty_figure(title, height=height, message="No active venues match selection")

    max_sess = max(int(merged["total_sessions"].max()), 1)
    merged["_size"] = 9.0 + np.sqrt(merged["total_sessions"].astype(float) / max_sess) * 15.0

    fig = go.Figure()
    for reg in ("Paris", "Île-de-France", "Other France", "French Polynesia (Tahiti)"):
        sub = merged[merged["region"] == reg]
        if sub.empty:
            continue
        customdata = list(
            zip(sub["venue"].astype(str), sub["city"].astype(str), sub["region"].astype(str), sub["sports"].astype(str), sub["total_sessions"].astype(int), sub["medal_sessions"].astype(int), sub["cancelled_sessions"].astype(int))
        )
        fig.add_trace(
            go.Scattermap(
                name=_REGION_SHORT.get(reg, reg),
                lat=sub["latitude"], lon=sub["longitude"], mode="markers",
                marker=dict(size=sub["_size"], color=_REGION_COLORS.get(reg, PARIS_PALETTE["teal"]), opacity=0.88),
                customdata=customdata,
                hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} · %{customdata[2]}<br>Sports: %{customdata[3]}<br>Sessions: <b>%{customdata[4]:,}</b> · Finals: %{customdata[5]:,} · Canc.: %{customdata[6]:,}<extra></extra>",
            )
        )

    apply_editorial_layout(
        fig, height=height, margin=dict(l=4, r=4, t=4, b=4),
        map=dict(style="carto-positron", center=center, zoom=zoom),
        legend=dict(
            orientation="h", yanchor="top", y=0.98, xanchor="left", x=0.01,
            bgcolor="rgba(255,255,255,0.94)", bordercolor="#E2E8F0", borderwidth=1,
            font=dict(size=10, color="#334155"),
        ),
    )
    return fig


def plot_schedule_gantt(
    filtered: dict[str, Any],
    mode: str = "spans",
    height: int | None = 360,
) -> go.Figure:
    """Competition Schedule Gantt or Daily Sessions Pace."""
    sch = filtered["schedules"]
    mode = "daily" if mode == "daily" else "spans"
    non_cer = sch[(~sch["is_ceremony"].fillna(False).astype(bool)) & sch["day"].notna()].copy()
    if non_cer.empty:
        return _empty_figure("Daily Sessions" if mode == "daily" else "Competition Timeline", height=height)

    if mode == "daily":
        all_days = pd.date_range(non_cer["day"].min(), non_cer["day"].max(), freq="D")
        non_cer["_cat"] = np.where(
            non_cer["is_cancelled"].fillna(False).astype(bool), "Cancelled",
            np.where(non_cer["is_medal_session"].fillna(False).astype(bool), "Medal Sessions", "Regular"),
        )
        pivot = non_cer.pivot_table(index="day", columns="_cat", values="status", aggfunc="count", fill_value=0).reindex(all_days, fill_value=0)
        cat_colors = {"Regular": PARIS_PALETTE["teal"], "Medal Sessions": PARIS_PALETTE["gold"], "Cancelled": PARIS_PALETTE["crimson"]}
        fig = go.Figure()
        for cat in ("Regular", "Medal Sessions", "Cancelled"):
            if cat not in pivot.columns or pivot[cat].sum() == 0:
                continue
            fig.add_trace(
                go.Bar(name=cat, x=all_days, y=pivot[cat].astype(int), marker=dict(color=cat_colors[cat], line=dict(color="#FFFFFF", width=0.4)), hovertemplate=f"<b>%{{x|%b %d}}</b><br>{cat}: %{{y:,}}<extra></extra>")
            )
        apply_editorial_layout(
            fig, height=height, show_top_legend=True, barmode="stack", bargap=0.22,
            margin=dict(l=40, r=14, t=36, b=30),
            xaxis=dict(tickformat="%b %d", showgrid=False, tickfont=dict(size=10, color="#64748B")),
            yaxis=dict(title=dict(text="Sessions", font=dict(size=10.5, color="#64748B")), gridcolor="#EDF2F7", zeroline=False, tickfont=dict(size=10, color="#64748B")),
        )
        return fig

    top_sports = non_cer["discipline"].value_counts().head(12).index.tolist()
    sub = non_cer[non_cer["discipline"].isin(top_sports)].copy()
    agg = (
        sub.groupby("discipline", as_index=False)
        .agg(
            start_day=("day", "min"),
            end_day=("day", "max"),
            total_sessions=("status", "size"),
            medal_sessions=("is_medal_session", lambda s: int(s.fillna(False).astype(bool).sum())),
            venues=("venue_canonical", "nunique"),
        )
        .sort_values(["start_day", "end_day", "discipline"], ascending=[True, True, True])
        .iloc[::-1]
    )
    dur_ms = ((agg["end_day"] - agg["start_day"]) + pd.Timedelta(hours=18)).dt.total_seconds() * 1000.0
    label_map = {str(sp): (str(sp)[:18].rstrip() + "…" if len(str(sp)) > 19 else str(sp)) for sp in agg["discipline"]}
    y_labels = [label_map[str(sp)] for sp in agg["discipline"]]
    customdata = list(zip(agg["discipline"].astype(str), agg["start_day"].dt.strftime("%b %d"), agg["end_day"].dt.strftime("%b %d"), agg["total_sessions"].astype(int), agg["medal_sessions"].astype(int), agg["venues"].astype(int)))

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Competition Span", y=y_labels, x=dur_ms, base=agg["start_day"], orientation="h",
            marker=dict(color="rgba(15, 118, 110, 0.72)", line=dict(color="#FFFFFF", width=0.5)),
            customdata=customdata,
            hovertemplate="<b>%{customdata[0]}</b><br>Span: %{customdata[1]} – %{customdata[2]}<br>Sessions: %{customdata[3]:,} · Finals: %{customdata[4]:,} · Venues: %{customdata[5]}<extra></extra>",
        )
    )
    med_days = sub[sub["is_medal_session"].fillna(False).astype(bool)].groupby(["discipline", "day"], as_index=False).size()
    if not med_days.empty:
        fig.add_trace(
            go.Scatter(
                name="Medal Day",
                x=med_days["day"] + pd.Timedelta(hours=9),
                y=[label_map[str(sp)] for sp in med_days["discipline"]],
                mode="markers",
                marker=dict(symbol="diamond", size=6.5, color=PARIS_PALETTE["gold"], line=dict(color="#FFFFFF", width=0.6)),
                customdata=list(zip(med_days["discipline"].astype(str), med_days["size"].astype(int))),
                hovertemplate="<b>%{customdata[0]}</b> — %{x|%b %d}<br>%{customdata[1]} medal session(s)<extra></extra>",
            )
        )
    apply_editorial_layout(
        fig, height=height, show_top_legend=True, bargap=0.30,
        margin=dict(l=8, r=14, t=36, b=30),
        xaxis=dict(type="date", tickformat="%b %d", gridcolor="#EDF2F7", tickfont=dict(size=10, color="#64748B")),
        yaxis=dict(showgrid=False, categoryorder="array", categoryarray=y_labels, tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
    )
    return fig


def plot_schedule_load_heatmap(
    filtered: dict[str, Any],
    mode: str = "all",
    height: int | None = 340,
) -> go.Figure:
    """Day × Paris local-hour heatmap of scheduled sessions."""
    sch = filtered["schedules"]
    mode = "medal" if mode == "medal" else "all"
    sub = sch[(~sch["is_ceremony"].fillna(False).astype(bool)) & sch["start_date"].notna()].copy()
    if mode == "medal":
        sub = sub[sub["is_medal_session"].fillna(False).astype(bool)]
    if sub.empty:
        return _empty_figure("Peak Load — Day × Paris Hour", height=height)

    paris_dt = sub["start_date"].dt.tz_convert("Europe/Paris")
    sub["hour_block"] = paris_dt.dt.hour.map(_hour_to_block)
    sub["paris_day"] = paris_dt.dt.strftime("%b %d")
    day_order = sub.assign(_d=paris_dt.dt.date).sort_values("_d")["paris_day"].drop_duplicates().tolist()

    pivot = sub.pivot_table(index="hour_block", columns="paris_day", values="status", aggfunc="count", fill_value=0).reindex(index=_HOUR_BLOCKS, columns=day_order, fill_value=0)
    colorscale = (
        [[0.0, "#F8FAFC"], [0.2, "#FEF3C7"], [0.6, "#D97706"], [1.0, "#92400E"]]
        if mode == "medal"
        else [[0.0, "#F8FAFC"], [0.2, "#B8DDD9"], [0.6, "#0F766E"], [1.0, "#134E4A"]]
    )

    fig = go.Figure(
        data=[
            go.Heatmap(
                z=pivot.values, x=pivot.columns.tolist(), y=pivot.index.tolist(),
                colorscale=colorscale, xgap=2, ygap=2,
                colorbar=dict(title=dict(text="Sessions", font=dict(size=9.5, color="#475569")), thickness=10, len=0.76, y=0.48, x=1.01, tickfont=dict(size=9.5, color="#64748B"), outlinewidth=0),
                hovertemplate="<b>%{x}</b> · Paris %{y}<br>%{z:,} session(s)<extra></extra>",
            )
        ]
    )
    apply_editorial_layout(
        fig, height=height, margin=dict(l=8, r=50, t=12, b=50),
        xaxis=dict(showgrid=False, tickangle=-35, tickfont=dict(size=9.5, color="#64748B")),
        yaxis=dict(showgrid=False, tickfont=dict(size=10, color="#0F172A"), autorange="reversed", automargin=True),
    )
    return fig


def plot_venue_load_or_cancellations(
    filtered: dict[str, Any],
    mode: str = "venues",
    height: int | None = 340,
) -> go.Figure:
    """Top 10 Venues (Regular + Medal + Cancelled so Marseille never outranks Invalides!) or Cancelled Audit."""
    sch = filtered["schedules"]
    mode = "cancellations" if mode == "cancellations" else "venues"
    non_cer = sch[~sch["is_ceremony"].fillna(False).astype(bool)].copy() if not sch.empty else sch
    if non_cer.empty:
        return _empty_figure("Cancelled Sessions Audit" if mode == "cancellations" else "Top 10 Venues by Load", height=height)

    if mode == "cancellations":
        canc = non_cer[non_cer["is_cancelled"].fillna(False).astype(bool)].copy()
        if canc.empty:
            return _empty_figure("Cancelled Sessions Audit", height=height, message="Zero cancelled sessions in selection")
        sp_tot = non_cer.groupby("discipline").size().to_dict()
        grp = (
            canc.assign(venue_name=canc["venue_canonical"].fillna("Unknown Venue"))
            .groupby(["discipline", "venue_name"], as_index=False)
            .size()
            .rename(columns={"size": "cancelled"})
            .sort_values("cancelled", ascending=False)
            .head(8)
            .iloc[::-1]
        )
        y_labels = [f"{str(r.discipline).replace('Cycling Track', 'Cyc. Track')} · {_short_venue(r.venue_name, 16)}" for r in grp.itertuples(index=False)]
        rates = [round(int(r.cancelled) / max(int(sp_tot.get(r.discipline, 1)), 1) * 100.0, 1) for r in grp.itertuples(index=False)]
        customdata = list(zip(grp["discipline"], grp["venue_name"], [sp_tot.get(s, 0) for s in grp["discipline"]], rates))
        max_c = int(grp["cancelled"].max())

        fig = go.Figure(
            go.Bar(
                y=y_labels, x=grp["cancelled"].astype(int), orientation="h",
                marker=dict(color=PARIS_PALETTE["crimson"], line=dict(color="#FFFFFF", width=0.5)),
                text=[f"{int(v)}" for v in grp["cancelled"]], textposition="outside", cliponaxis=False,
                textfont=dict(size=10, color="#0F172A"),
                customdata=customdata,
                hovertemplate="<b>%{customdata[0]}</b> @ %{customdata[1]}<br>Cancelled: %{x:,} (%{customdata[3]:.1f}% of %{customdata[2]:,} sport sessions)<extra></extra>",
            )
        )
        apply_editorial_layout(
            fig, height=height, bargap=0.28, margin=dict(l=8, r=32, t=18, b=30),
            xaxis=dict(title=dict(text="Cancelled Sessions", font=dict(size=10.5, color="#64748B")), range=[0, max_c * 1.24 + 1], gridcolor="#EDF2F7", zeroline=False, tickfont=dict(size=10, color="#64748B")),
            yaxis=dict(showgrid=False, categoryorder="array", categoryarray=y_labels, tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
        )
        return fig

    city_map = filtered["venues_coords"].set_index("venue")["city"].to_dict()
    agg = (
        non_cer.dropna(subset=["venue_canonical"])
        .groupby("venue_canonical", as_index=False)
        .agg(
            total=("status", "size"),
            medal=("is_medal_session", lambda s: int(s.fillna(False).astype(bool).sum())),
            cancelled=("is_cancelled", lambda s: int(s.fillna(False).astype(bool).sum())),
        )
        .sort_values(["total", "medal"], ascending=[False, False])
        .head(10)
        .iloc[::-1]
    )
    if agg.empty:
        return _empty_figure("Top 10 Venues by Session Load", height=height)

    agg["regular"] = (agg["total"] - agg["medal"] - agg["cancelled"]).clip(lower=0)
    y_labels = [_short_venue(v, 20) for v in agg["venue_canonical"]]
    cities = [city_map.get(v, "—") for v in agg["venue_canonical"]]

    fig = go.Figure()
    for col, lbl, color in (
        ("regular", "Regular", PARIS_PALETTE["teal"]),
        ("medal", "Medal Finals", PARIS_PALETTE["gold"]),
        ("cancelled", "Cancelled", PARIS_PALETTE["crimson"]),
    ):
        if int(agg[col].sum()) == 0:
            continue
        fig.add_trace(
            go.Bar(
                name=lbl, y=y_labels, x=agg[col].astype(int).tolist(), orientation="h",
                marker=dict(color=color, line=dict(color="#FFFFFF", width=0.5)),
                customdata=list(zip(agg["venue_canonical"].astype(str), cities, agg["total"].astype(int))),
                hovertemplate=f"<b>%{{customdata[0]}}</b> (%{{customdata[1]}})<br>{lbl}: %{{x:,}} of %{{customdata[2]:,}} total sessions<extra></extra>",
            )
        )

    max_tot = int(agg["total"].max())
    apply_editorial_layout(
        fig, height=height, show_top_legend=True, barmode="stack", bargap=0.28,
        margin=dict(l=8, r=24, t=36, b=30),
        xaxis=dict(title=dict(text="Total Scheduled Sessions", font=dict(size=10.5, color="#64748B")), range=[0, max_tot * 1.12 + 5], gridcolor="#EDF2F7", zeroline=False, tickfont=dict(size=10, color="#64748B")),
        yaxis=dict(showgrid=False, categoryorder="array", categoryarray=y_labels, tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
    )
    return fig


def render_venue_ops_table_html(filtered: dict[str, Any], top_n: int = 20) -> str:
    """Row 3/4 Power BI drill-through table: Venue Utilization & Completion Matrix."""
    sch = filtered["schedules"]
    vc = filtered["venues_coords"]
    non_cer = sch[~sch["is_ceremony"].fillna(False).astype(bool)].copy() if not sch.empty else sch
    if non_cer.empty:
        return render_exec_table_html([], [], empty_msg="No venue sessions match current filters.")

    agg = (
        non_cer.dropna(subset=["venue_canonical"])
        .groupby("venue_canonical", as_index=False)
        .agg(
            total=("status", "size"),
            finished=("status", lambda s: int((s == "FINISHED").sum())),
            medal=("is_medal_session", lambda s: int(s.fillna(False).astype(bool).sum())),
            cancelled=("is_cancelled", lambda s: int(s.fillna(False).astype(bool).sum())),
            sports=("discipline", lambda s: ", ".join(sorted(s.dropna().astype(str).unique())[:3])),
            n_sports=("discipline", "nunique"),
        )
        .merge(vc[["venue", "city", "region"]], left_on="venue_canonical", right_on="venue", how="left")
        .sort_values(["total", "medal"], ascending=[False, False])
        .head(top_n)
    )

    headers = [
        {"label": "Venue", "pin": True, "min_w": "175px"},
        {"label": "City", "min_w": "95px"},
        {"label": "Region", "min_w": "86px"},
        {"label": "Sports Hosted", "min_w": "150px"},
        {"label": "Sessions", "align": "right", "min_w": "74px"},
        {"label": "Finals", "align": "right", "min_w": "60px"},
        {"label": "Cancelled", "align": "right", "min_w": "74px"},
        {"label": "Completion %", "align": "right", "min_w": "124px"},
    ]
    rows = []
    for r in agg.itertuples(index=False):
        comp_pct = (int(r.finished) / max(int(r.total), 1)) * 100.0
        extra = f" +{int(r.n_sports) - 3}" if int(r.n_sports) > 3 else ""
        sp_txt = f"{r.sports}{extra}" if r.sports else "—"
        canc_html = f'<span class="r-pill r-irm">{int(r.cancelled)}</span>' if int(r.cancelled) > 0 else '<span class="cell-muted">0</span>'
        bar_html = (
            f'<div class="inline-bar-cell">'
            f'<span class="inline-bar-track"><span class="inline-bar-fill" style="width:{min(comp_pct, 100):.0f}%;"></span></span>'
            f"<span>{comp_pct:.1f}%</span></div>"
        )
        rows.append(
            [
                {"text": str(r.venue_canonical), "class": "cell-strong"},
                {"text": str(r.city) if pd.notna(r.city) else "—"},
                {"text": _REGION_SHORT.get(str(r.region), str(r.region)) if pd.notna(r.region) else "—"},
                {"text": sp_txt, "class": "cell-muted"},
                {"html": f"<strong>{int(r.total):,}</strong>"},
                {"html": f'<span class="m-pill m-g">{int(r.medal)}</span>' if int(r.medal) > 0 else '<span class="cell-muted">0</span>'},
                {"html": canc_html},
                {"html": bar_html},
            ]
        )

    return render_exec_table_html(
        headers,
        rows,
        meta_text=f"Showing top {len(rows)} active competition venues · sorted by total scheduled sessions",
        max_height_px=340,
    )
