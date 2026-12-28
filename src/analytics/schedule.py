"""Tab 5 Venues & Schedule Ops — 35-Venue Map, Gantt Timeline, Peak Heatmap & Cancellations."""

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.analytics.filters import PARIS_PALETTE

_FONT_FAMILY = "Segoe UI, Inter, sans-serif"

_REGION_COLORS: dict[str, str] = {
    "Paris": "#0F5C6E",
    "Île-de-France": "#C59B27",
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


def _short_venue(name: str, max_len: int = 22) -> str:
    s = (
        str(name)
        .replace("Vaires-sur-Marne Nautical Stadium", "Vaires-sur-Marne Nautical")
        .replace("Champ de Mars Arena", "Champ de Mars")
        .replace("Paris La Defense Arena", "La Defense Arena")
        .replace("Porte de La Chapelle Arena", "La Chapelle Arena")
        .replace("Saint-Quentin-en-Yvelines", "St-Quentin")
        .replace("Geoffroy-Guichard Stadium", "Geoffroy-Guichard")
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
    # 1. Total Sessions
    if n_sess > 0:
        n_fin = int((sch["status"] == "FINISHED").sum())
        n_days = int(sch["day"].dropna().nunique())
        sess_sub = f"{n_fin:,} finished · {n_days} competition days"
    else:
        sess_sub = "No matching sessions"

    # 2. Medal Sessions
    if n_sess > 0:
        med_sch = sch[sch["is_medal_session"].fillna(False).astype(bool)]
        n_med = int(len(med_sch))
        med_pct = n_med / n_sess * 100.0
        if not med_sch.empty and med_sch["day"].notna().any():
            pk_day = med_sch["day"].value_counts().idxmax()
            peak_str = f"Peak: {pd.Timestamp(pk_day).strftime('%b %d')}"
        else:
            peak_str = "No finals"
        med_sub = f"{med_pct:.1f}% of schedule · {peak_str}"
    else:
        n_med = 0
        med_sub = "No matching sessions"

    # 3. Active Venues
    if n_sess > 0:
        active_set = set(sch["venue_canonical"].dropna().astype(str).unique())
        active_vc = vc[vc["venue"].astype(str).isin(active_set)]
        n_active = int(len(active_vc))
        reg_counts = active_vc["region"].value_counts().to_dict()
        parts = [
            f"{reg_counts[r]} {short}"
            for r, short in (
                ("Paris", "Paris"),
                ("Île-de-France", "ÎdF"),
                ("Other France", "France"),
                ("French Polynesia (Tahiti)", "Tahiti"),
            )
            if reg_counts.get(r, 0) > 0
        ]
        ven_sub = " · ".join(parts) if parts else "No geocoded venues"
    else:
        n_active = 0
        ven_sub = "No active venues"

    # 4. Busiest Venue
    non_cer = sch[~sch["is_ceremony"].fillna(False).astype(bool)] if n_sess > 0 else sch
    if not non_cer.empty and non_cer["venue_canonical"].notna().any():
        v_grp = (
            non_cer.groupby("venue_canonical", as_index=False)
            .agg(
                tot=("status", "size"),
                med=("is_medal_session", lambda s: int(s.fillna(False).astype(bool).sum())),
            )
            .sort_values(["tot", "med"], ascending=[False, False])
            .iloc[0]
        )
        busy_name = _short_venue(str(v_grp["venue_canonical"]), 15)
        busy_tot = int(v_grp["tot"])
        busy_sub = f"{busy_tot:,} sessions · {int(v_grp['med']):,} medal sessions"
    else:
        busy_name = "—"
        busy_tot = 0
        busy_sub = "No venue sessions"

    # 5. Cancelled Sessions
    if n_sess > 0:
        canc = sch[sch["is_cancelled"].fillna(False).astype(bool)]
        n_canc = int(len(canc))
        canc_pct = n_canc / n_sess * 100.0
        if n_canc > 0:
            top_sp = canc["discipline"].value_counts()
            canc_sub = f"{canc_pct:.1f}% rate · Top: {top_sp.index[0]} ({int(top_sp.iloc[0])})"
        else:
            canc_sub = "0% rate · No cancellations"
    else:
        n_canc = 0
        canc_sub = "No matching sessions"

    return [
        {"key": "events", "title": "Total Sessions", "value": n_sess, "value_fmt": f"{n_sess:,}", "subtitle": sess_sub},
        {"key": "medals", "title": "Medal Sessions", "value": n_med, "value_fmt": f"{n_med:,}", "subtitle": med_sub},
        {"key": "countries", "title": "Active Venues", "value": n_active, "value_fmt": f"{n_active} / {total_venues}", "subtitle": ven_sub},
        {"key": "athletes", "title": "Busiest Venue", "value": busy_tot, "value_fmt": busy_name, "subtitle": busy_sub},
        {"key": "sports", "title": "Cancelled Sessions", "value": n_canc, "value_fmt": f"{n_canc:,}", "subtitle": canc_sub},
    ]


def plot_venue_map(
    filtered: dict[str, Any],
    region_view: str = "paris",
    height: int = 218,
) -> go.Figure:
    """Interactive Scattermap of the 35 geocoded venues (Paris / All France / Tahiti)."""
    sch = filtered["schedules"]
    vc = filtered["venues_coords"].copy()
    region_view = region_view if region_view in ("paris", "france", "tahiti") else "paris"

    presets = {
        "paris": (dict(lat=48.862, lon=2.33), 10.2, "Venue Map — Paris & Île-de-France"),
        "france": (dict(lat=46.6, lon=2.3), 4.4, "Venue Map — All France Footprint"),
        "tahiti": (dict(lat=-17.847, lon=-149.267), 9.5, "Venue Map — Teahupo'o, Tahiti"),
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
    merged["_size"] = 8.0 + np.sqrt(merged["total_sessions"].astype(float) / max_sess) * 14.0

    fig = go.Figure()
    for reg in ("Paris", "Île-de-France", "Other France", "French Polynesia (Tahiti)"):
        sub = merged[merged["region"] == reg]
        if sub.empty:
            continue
        customdata = list(
            zip(
                sub["venue"].astype(str),
                sub["city"].astype(str),
                sub["region"].astype(str),
                sub["sports"].astype(str),
                sub["total_sessions"].astype(int),
                sub["medal_sessions"].astype(int),
                sub["cancelled_sessions"].astype(int),
            )
        )
        fig.add_trace(
            go.Scattermap(
                name=_REGION_SHORT.get(reg, reg),
                lat=sub["latitude"],
                lon=sub["longitude"],
                mode="markers",
                marker=dict(
                    size=sub["_size"],
                    color=_REGION_COLORS.get(reg, PARIS_PALETTE["teal"]),
                    opacity=0.88,
                ),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "%{customdata[1]} · %{customdata[2]}<br>"
                    "Sports: %{customdata[3]}<br>"
                    "Sessions: <b>%{customdata[4]:,}</b> · Medal: %{customdata[5]:,} · Canc.: %{customdata[6]:,}"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title=_chart_title(title),
        map=dict(style="carto-positron", center=center, zoom=zoom),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=0.01,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(255,255,255,0.86)",
            font=dict(size=8.0, color="#334155"),
        ),
        height=height,
        margin=dict(l=4, r=4, t=28, b=4),
        paper_bgcolor="#FFFFFF",
        font=dict(family=_FONT_FAMILY),
    )
    return fig


def plot_schedule_gantt(
    filtered: dict[str, Any],
    mode: str = "spans",
    height: int = 218,
) -> go.Figure:
    """Competition Schedule Gantt (sport spans + gold final diamonds) or Daily Sessions Pace."""
    sch = filtered["schedules"]
    mode = "daily" if mode == "daily" else "spans"
    non_cer = sch[(~sch["is_ceremony"].fillna(False).astype(bool)) & sch["day"].notna()].copy()
    if non_cer.empty:
        title = "Daily Sessions — Regular vs. Medal" if mode == "daily" else "Competition Timeline — Gantt"
        return _empty_figure(title, height=height)

    if mode == "daily":
        all_days = pd.date_range(non_cer["day"].min(), non_cer["day"].max(), freq="D")
        non_cer["_cat"] = np.where(
            non_cer["is_cancelled"].fillna(False).astype(bool),
            "Cancelled",
            np.where(non_cer["is_medal_session"].fillna(False).astype(bool), "Medal Sessions", "Regular"),
        )
        pivot = (
            non_cer.pivot_table(
                index="day",
                columns="_cat",
                values="status",
                aggfunc="count",
                fill_value=0,
            )
            .reindex(all_days, fill_value=0)
        )
        cat_colors = {
            "Regular": PARIS_PALETTE["teal"],
            "Medal Sessions": PARIS_PALETTE["gold"],
            "Cancelled": PARIS_PALETTE["crimson"],
        }
        fig = go.Figure()
        for cat in ("Regular", "Medal Sessions", "Cancelled"):
            if cat not in pivot.columns or pivot[cat].sum() == 0:
                continue
            fig.add_trace(
                go.Bar(
                    name=cat,
                    x=all_days,
                    y=pivot[cat].astype(int),
                    marker=dict(color=cat_colors[cat], line=dict(color="#FFFFFF", width=0.4)),
                    hovertemplate=f"<b>%{{x|%b %d}}</b><br>{cat}: %{{y:,}}<extra></extra>",
                )
            )
        fig.update_layout(
            barmode="stack",
            bargap=0.2,
            title=_chart_title("Daily Sessions — Regular vs. Medal"),
            template="plotly_white",
            xaxis=dict(tickformat="%b %d", showgrid=False, tickfont=dict(size=8.4, color="#64748B")),
            yaxis=dict(gridcolor="#EEF2F6", zeroline=False, tickfont=dict(size=8.5, color="#64748B")),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.19,
                xanchor="center",
                x=0.5,
                font=dict(size=8.2, color="#475569"),
            ),
            height=height,
            margin=dict(l=30, r=10, t=28, b=36),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(family=_FONT_FAMILY),
        )
        return fig

    # Default: Competition Gantt spans (Top 12 sports by session count, ordered by start day)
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
    # Add 18h so single-day sports always render a visible horizontal bar
    dur_ms = ((agg["end_day"] - agg["start_day"]) + pd.Timedelta(hours=18)).dt.total_seconds() * 1000.0
    label_map = {
        str(sp): (str(sp)[:16].rstrip() + "…" if len(str(sp)) > 17 else str(sp))
        for sp in agg["discipline"]
    }
    y_labels = [label_map[str(sp)] for sp in agg["discipline"]]
    customdata = list(
        zip(
            agg["discipline"].astype(str),
            agg["start_day"].dt.strftime("%b %d"),
            agg["end_day"].dt.strftime("%b %d"),
            agg["total_sessions"].astype(int),
            agg["medal_sessions"].astype(int),
            agg["venues"].astype(int),
        )
    )

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Competition Span",
            y=y_labels,
            x=dur_ms,
            base=agg["start_day"],
            orientation="h",
            marker=dict(color="rgba(15, 92, 110, 0.72)", line=dict(color="#FFFFFF", width=0.5)),
            customdata=customdata,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Span: %{customdata[1]} – %{customdata[2]}<br>"
                "Sessions: %{customdata[3]:,} · Medal: %{customdata[4]:,} · Venues: %{customdata[5]}"
                "<extra></extra>"
            ),
        )
    )

    med_days = (
        sub[sub["is_medal_session"].fillna(False).astype(bool)]
        .groupby(["discipline", "day"], as_index=False)
        .size()
    )
    if not med_days.empty:
        fig.add_trace(
            go.Scatter(
                name="Medal Day",
                x=med_days["day"] + pd.Timedelta(hours=9),
                y=[label_map[str(sp)] for sp in med_days["discipline"]],
                mode="markers",
                marker=dict(
                    symbol="diamond",
                    size=6.2,
                    color=PARIS_PALETTE["gold"],
                    line=dict(color="#FFFFFF", width=0.6),
                ),
                customdata=list(zip(med_days["discipline"].astype(str), med_days["size"].astype(int))),
                hovertemplate="<b>%{customdata[0]}</b> — %{x|%b %d}<br>%{customdata[1]} medal session(s)<extra></extra>",
            )
        )

    fig.update_layout(
        bargap=0.30,
        title=_chart_title(f"Competition Timeline — Top {len(agg)} Sports"),
        template="plotly_white",
        xaxis=dict(
            type="date",
            tickformat="%b %d",
            gridcolor="#EEF2F6",
            tickfont=dict(size=8.4, color="#64748B"),
        ),
        yaxis=dict(showgrid=False, tickfont=dict(size=8.2, color="#1E293B"), automargin=True),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.16,
            xanchor="center",
            x=0.5,
            font=dict(size=8.2, color="#475569"),
        ),
        height=height,
        margin=dict(l=6, r=10, t=28, b=34),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family=_FONT_FAMILY),
    )
    return fig


def plot_schedule_load_heatmap(
    filtered: dict[str, Any],
    mode: str = "all",
    height: int = 196,
) -> go.Figure:
    """Day × Paris local-hour heatmap of scheduled sessions (All vs. Medal Sessions)."""
    sch = filtered["schedules"]
    mode = "medal" if mode == "medal" else "all"
    sub = sch[(~sch["is_ceremony"].fillna(False).astype(bool)) & sch["start_date"].notna()].copy()
    if mode == "medal":
        sub = sub[sub["is_medal_session"].fillna(False).astype(bool)]
    title = "Medal Sessions — Day × Paris Hour" if mode == "medal" else "Peak Load — Day × Paris Hour"
    if sub.empty:
        return _empty_figure(title, height=height)

    paris_dt = sub["start_date"].dt.tz_convert("Europe/Paris")
    sub["hour_block"] = paris_dt.dt.hour.map(_hour_to_block)
    sub["paris_day"] = paris_dt.dt.strftime("%b %d")
    day_order = sub.assign(_d=paris_dt.dt.date).sort_values("_d")["paris_day"].drop_duplicates().tolist()

    pivot = (
        sub.pivot_table(
            index="hour_block",
            columns="paris_day",
            values="status",
            aggfunc="count",
            fill_value=0,
        )
        .reindex(index=_HOUR_BLOCKS, columns=day_order, fill_value=0)
    )
    colorscale = (
        [[0.0, "#F8FAFC"], [0.2, "#F3E8C6"], [0.6, "#C59B27"], [1.0, "#7C5B0B"]]
        if mode == "medal"
        else [[0.0, "#F8FAFC"], [0.2, "#CBE0E6"], [0.6, "#2E8496"], [1.0, "#0B3B47"]]
    )

    fig = go.Figure(
        data=[
            go.Heatmap(
                z=pivot.values,
                x=pivot.columns.tolist(),
                y=pivot.index.tolist(),
                colorscale=colorscale,
                xgap=1,
                ygap=1,
                colorbar=dict(
                    thickness=8,
                    len=0.72,
                    y=0.45,
                    x=1.0,
                    tickfont=dict(size=8.0, color="#64748B"),
                    outlinewidth=0,
                ),
                hovertemplate="<b>%{x}</b> · Paris %{y}<br>%{z:,} session(s)<extra></extra>",
            )
        ]
    )
    fig.update_layout(
        title=_chart_title(title),
        template="plotly_white",
        xaxis=dict(showgrid=False, tickangle=-35, tickfont=dict(size=7.8, color="#64748B")),
        yaxis=dict(showgrid=False, tickfont=dict(size=8.0, color="#1E293B"), autorange="reversed", automargin=True),
        height=height,
        margin=dict(l=6, r=28, t=28, b=36),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family=_FONT_FAMILY),
    )
    return fig


def plot_venue_load_or_cancellations(
    filtered: dict[str, Any],
    mode: str = "venues",
    height: int = 196,
) -> go.Figure:
    """Top 10 Venues by Session Load OR Cancelled Sessions audit by Sport & Venue."""
    sch = filtered["schedules"]
    mode = "cancellations" if mode == "cancellations" else "venues"
    non_cer = sch[~sch["is_ceremony"].fillna(False).astype(bool)].copy() if not sch.empty else sch
    if non_cer.empty:
        title = "Cancelled Sessions Audit" if mode == "cancellations" else "Top 10 Venues by Load"
        return _empty_figure(title, height=height)

    if mode == "cancellations":
        canc = non_cer[non_cer["is_cancelled"].fillna(False).astype(bool)].copy()
        if canc.empty:
            return _empty_figure(
                "Cancelled Sessions Audit",
                height=height,
                message="Zero cancelled sessions in selection",
            )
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
        y_labels = [f"{r.discipline} · {_short_venue(r.venue_name, 14)}" for r in grp.itertuples(index=False)]
        rates = [
            round(int(r.cancelled) / max(int(sp_tot.get(r.discipline, 1)), 1) * 100.0, 1)
            for r in grp.itertuples(index=False)
        ]
        customdata = list(zip(grp["discipline"], grp["venue_name"], [sp_tot.get(s, 0) for s in grp["discipline"]], rates))
        max_c = int(grp["cancelled"].max())

        fig = go.Figure(
            go.Bar(
                y=y_labels,
                x=grp["cancelled"].astype(int),
                orientation="h",
                marker=dict(color=PARIS_PALETTE["crimson"], line=dict(color="#FFFFFF", width=0.5)),
                text=[f"{int(v)}" for v in grp["cancelled"]],
                textposition="outside",
                textfont=dict(size=8.6, color="#1E293B"),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]}</b> @ %{customdata[1]}<br>"
                    "Cancelled: %{x:,} (%{customdata[3]:.1f}% of %{customdata[2]:,} sport sessions)"
                    "<extra></extra>"
                ),
            )
        )
        fig.update_layout(
            bargap=0.28,
            title=_chart_title("Cancelled Sessions — Sport & Venue"),
            template="plotly_white",
            xaxis=dict(range=[0, max_c * 1.2 + 1], gridcolor="#EEF2F6", zeroline=False, tickfont=dict(size=8.5, color="#64748B")),
            yaxis=dict(showgrid=False, tickfont=dict(size=8.3, color="#1E293B"), automargin=True),
            height=height,
            margin=dict(l=6, r=14, t=28, b=24),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(family=_FONT_FAMILY),
        )
        return fig

    # Default: Top 10 Venues by Session Load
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
    y_labels = [_short_venue(v, 22) for v in agg["venue_canonical"]]
    cities = [city_map.get(v, "—") for v in agg["venue_canonical"]]

    fig = go.Figure()
    for col, lbl, color in (
        ("regular", "Regular", PARIS_PALETTE["teal"]),
        ("medal", "Medal Sessions", PARIS_PALETTE["gold"]),
    ):
        fig.add_trace(
            go.Bar(
                name=lbl,
                y=y_labels,
                x=agg[col].astype(int),
                orientation="h",
                marker=dict(color=color, line=dict(color="#FFFFFF", width=0.5)),
                customdata=list(zip(agg["venue_canonical"].astype(str), cities, agg["total"].astype(int))),
                hovertemplate=(
                    "<b>%{customdata[0]}</b> (%{customdata[1]})<br>"
                    f"{lbl}: " + "%{x:,} of %{customdata[2]:,} sessions"
                    "<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        barmode="stack",
        bargap=0.26,
        title=_chart_title(f"Top {len(agg)} Venues by Session Load"),
        template="plotly_white",
        xaxis=dict(gridcolor="#EEF2F6", zeroline=False, tickfont=dict(size=8.5, color="#64748B")),
        yaxis=dict(showgrid=False, tickfont=dict(size=8.2, color="#1E293B"), automargin=True),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.19,
            xanchor="center",
            x=0.5,
            font=dict(size=8.2, color="#475569"),
        ),
        height=height,
        margin=dict(l=6, r=10, t=28, b=34),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family=_FONT_FAMILY),
    )
    return fig
