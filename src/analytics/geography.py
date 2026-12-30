"""Tab 2 Global & Delegation ROI — Choropleth, Clean Log Scatter, ROI Ranking, Hierarchy & Matrix."""

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.analytics.filters import CONTINENT_COLORS, MEDAL_COLORS, PARIS_PALETTE
from src.ui.chart_theme import (
    PLOTLY_FONT_FAMILY,
    apply_editorial_layout,
    clean_log_axis,
    make_empty_figure,
)
from src.ui.components import render_exec_table_html

_FONT_FAMILY = PLOTLY_FONT_FAMILY

_SHORT_CONTINENT: dict[str, str] = {
    "North America": "N. America",
    "South America": "S. America",
    "Neutral / Special": "Neutral",
}


def _empty_figure(
    headline: str,
    height: int | None = 320,
    message: str = "No data matches current filters",
) -> go.Figure:
    return make_empty_figure(headline, height=height, message=message)


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return f"rgba(100,116,139,{alpha})"
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _clean_country_name(name: str, code: str) -> str:
    raw = str(name or "").strip()
    cc = str(code or "").strip().upper()
    if cc == "EOR" and (raw.upper() == "EOR" or not raw):
        return "Refugee Olympic Team"
    if cc == "AIN" and (raw.upper() == "AIN" or not raw):
        return "Individual Neutral Athletes"
    if raw == "UA Emirates":
        return "United Arab Emirates"
    return raw or cc


def compute_geography_kpis(filtered: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute 5 executive KPI cards for Global & Delegation ROI."""
    cty = filtered["countries_summary"]
    ath = filtered["athletes"]
    am = filtered["athlete_medals"]
    af = filtered["active_filters"]

    # 1. Medalling NOCs
    total_nocs = int(len(cty))
    medalling_nocs = int((cty["total_medals"] > 0).sum()) if total_nocs > 0 else 0
    n_continents = int(cty["continent"].nunique()) if total_nocs > 0 else 0
    if total_nocs > 0:
        med_pct = medalling_nocs / total_nocs * 100.0
        noc_sub = f"{med_pct:.1f}% won medals · {n_continents} regions"
        noc_chip, noc_tone = f"{med_pct:.0f}% won", "teal" if medalling_nocs > 0 else "neutral"
    else:
        noc_sub = "No matching NOCs"
        noc_chip, noc_tone = "—", "neutral"

    # 2. Leading Continent
    total_medals_all = int(cty["total_medals"].sum()) if total_nocs > 0 else 0
    if total_nocs > 0 and total_medals_all > 0:
        cont_agg = (
            cty.groupby("continent", as_index=False)
            .agg(medals=("total_medals", "sum"), athletes=("total_athletes", "sum"))
            .sort_values(["medals", "athletes"], ascending=[False, False])
        )
        lead = cont_agg.iloc[0]
        lead_name = _SHORT_CONTINENT.get(str(lead["continent"]), str(lead["continent"]))
        lead_m = int(lead["medals"])
        lead_a = int(lead["athletes"])
        lead_share = lead_m / total_medals_all * 100.0
        lead_sub = f"{lead_m:,} medals ({lead_share:.1f}%) · {lead_a:,} athletes"
        lead_chip, lead_tone = f"{lead_share:.0f}% share", "teal"
    else:
        lead_name = "—"
        lead_m = 0
        lead_sub = "No medals in selection"
        lead_chip, lead_tone = "—", "neutral"

    # 3. Top Delegation ROI (>=5 athletes preferred)
    roi_pool = cty[(cty["total_medals"] > 0) & (cty["total_athletes"] >= 5)]
    if roi_pool.empty:
        roi_pool = cty[(cty["total_medals"] > 0) & (cty["total_athletes"] >= 1)]
    if not roi_pool.empty:
        best = roi_pool.sort_values(
            ["medals_per_athlete", "total_medals", "total_athletes"],
            ascending=[False, False, False],
        ).iloc[0]
        roi_val = str(best["country_code"])
        rate_100 = float(best["medals_per_athlete"]) * 100.0
        roi_num = rate_100
        roi_sub = f"{int(best['total_medals'])} medals from {int(best['total_athletes'])} athletes"
        roi_chip, roi_tone = f"{rate_100:.1f} / 100", "gold"
    else:
        roi_val = "—"
        roi_num = 0.0
        roi_sub = "No medals in selection"
        roi_chip, roi_tone = "—", "neutral"

    # 4. Most Efficient Region
    if total_nocs > 0 and total_medals_all > 0:
        cont_eff = (
            cty.groupby("continent", as_index=False)
            .agg(medals=("total_medals", "sum"), athletes=("total_athletes", "sum"))
        )
        cont_eff = cont_eff[cont_eff["athletes"] > 0]
        non_neutral = cont_eff[cont_eff["continent"] != "Neutral / Special"]
        if not non_neutral.empty and non_neutral["medals"].sum() > 0:
            cont_eff = non_neutral
        cont_eff["rate_100"] = cont_eff["medals"] / cont_eff["athletes"] * 100.0
        eff_lead = cont_eff.sort_values(["rate_100", "medals"], ascending=[False, False]).iloc[0]
        eff_name = _SHORT_CONTINENT.get(str(eff_lead["continent"]), str(eff_lead["continent"]))
        eff_rate = float(eff_lead["rate_100"])
        eff_sub = f"{eff_rate:.1f} medals per 100 athletes"
        eff_chip, eff_tone = f"{eff_rate:.1f} / 100", "teal"
    else:
        eff_name = "—"
        eff_rate = 0.0
        eff_sub = "No medals in selection"
        eff_chip, eff_tone = "—", "neutral"

    # 5. Talent Mobility
    if not ath.empty:
        mig_mask = ath["is_migrant_birth"].fillna(False).astype(bool)
        known_mask = ath["is_migrant_birth"].notna()
        mig_count = int(mig_mask.sum())
        known_count = int(known_mask.sum())
        mig_pct = (mig_count / known_count * 100.0) if known_count > 0 else 0.0
        if (
            af.get("is_medal_filtered")
            or af.get("is_sport_filtered")
            or af.get("is_format_filtered")
            or af.get("is_gender_filtered")
        ):
            mig_codes = set(ath.loc[mig_mask, "code"].astype(str).unique())
            medal_codes = set(am["athlete_code"].astype(str).unique()) if not am.empty else set()
            mig_medallists = len(mig_codes & medal_codes)
        else:
            mig_medallists = int(ath.loc[mig_mask, "is_medallist"].fillna(False).astype(bool).sum())
        mig_sub = f"{mig_pct:.1f}% foreign-born · {mig_medallists:,} medallists"
        mig_chip, mig_tone = f"{mig_pct:.1f}%", "neutral"
    else:
        mig_count = 0
        mig_sub = "No matching athletes"
        mig_chip, mig_tone = "—", "neutral"

    return [
        {"key": "countries", "title": "Medalling NOCs", "value": medalling_nocs, "value_fmt": f"{medalling_nocs:,} / {total_nocs:,}", "subtitle": noc_sub, "chip": noc_chip, "chip_tone": noc_tone},
        {"key": "athletes", "title": "Leading Continent", "value": lead_m, "value_fmt": lead_name, "subtitle": lead_sub, "chip": lead_chip, "chip_tone": lead_tone},
        {"key": "medals", "title": "Top Country Efficiency", "value": roi_num, "value_fmt": roi_val, "subtitle": roi_sub, "chip": roi_chip, "chip_tone": roi_tone},
        {"key": "sports", "title": "Most Efficient Region", "value": eff_rate, "value_fmt": eff_name, "subtitle": eff_sub, "chip": eff_chip, "chip_tone": eff_tone},
        {"key": "events", "title": "Talent Mobility", "value": mig_count, "value_fmt": f"{mig_count:,}", "subtitle": mig_sub, "chip": mig_chip, "chip_tone": mig_tone},
    ]


def plot_world_choropleth(
    filtered: dict[str, Any],
    metric: str = "medals",
    height: int | None = 370,
) -> go.Figure:
    """Interactive Natural Earth choropleth switched across Medals / ROI / Athletes."""
    cty = filtered["countries_summary"]
    if cty.empty:
        return _empty_figure("Global Medal Map", height=height)

    metric = metric if metric in ("medals", "roi", "athletes") else "medals"
    work = cty.copy()
    work["roi_100"] = (work["medals_per_athlete"].fillna(0.0) * 100.0).round(1)

    if metric == "roi":
        z_col = "roi_100"
        title = "Country Efficiency — Medals / 100 Ath"
        colorscale = [[0.0, "#F5F5F4"], [0.05, "#FEF3C7"], [0.5, "#D97706"], [1.0, "#92400E"]]
        cb_title = "Medals / 100"
    elif metric == "athletes":
        z_col = "total_athletes"
        title = "Global Participation — Athletes"
        colorscale = [[0.0, "#EEF2F6"], [0.05, "#CBD5E1"], [0.45, "#334155"], [1.0, "#0F172A"]]
        cb_title = "Athletes"
    else:
        z_col = "total_medals"
        title = "Global Medal Map — Medals by NOC"
        colorscale = [[0.0, "#EEF5F4"], [0.02, "#B8DDD9"], [0.35, "#0F766E"], [1.0, "#134E4A"]]
        cb_title = "Medals"

    mapped = work[work["iso3"].notna() & (work["iso3"].astype(str).str.len() == 3)].copy()
    excluded = work[work["iso3"].isna() | (work["iso3"].astype(str).str.len() != 3)].copy()
    if mapped.empty:
        return _empty_figure(title, height=height, message="No ISO-3 mapped NOCs in selection")

    z_vals = mapped[z_col].astype(float)
    max_z = float(z_vals.max()) if not z_vals.empty else 0.0
    zmax = min(max_z, 45.0) if (metric == "roi" and max_z > 0) else max(max_z, 1.0)

    rank_str = mapped["medal_rank"].apply(lambda r: f"#{int(r)}" if pd.notna(r) else "—")
    fem_str = mapped["female_pct"].apply(lambda v: f"{float(v):.1f}%" if pd.notna(v) else "—")
    mig_str = mapped["migrant_birth_pct"].apply(lambda v: f"{float(v):.1f}%" if pd.notna(v) else "—")
    customdata = list(
        zip(
            [_clean_country_name(c, cc) for c, cc in zip(mapped["country"], mapped["country_code"])],
            mapped["country_code"].astype(str),
            mapped["continent"].astype(str),
            rank_str,
            mapped["total_medals"].astype(int),
            mapped["gold"].astype(int),
            mapped["silver"].astype(int),
            mapped["bronze"].astype(int),
            mapped["total_athletes"].astype(int),
            mapped["roi_100"].astype(float),
            fem_str,
            mig_str,
        )
    )

    fig = go.Figure(
        data=[
            go.Choropleth(
                locations=mapped["iso3"].astype(str),
                z=z_vals,
                zmin=0.0,
                zmax=zmax,
                colorscale=colorscale,
                marker_line_color="#FFFFFF",
                marker_line_width=0.6,
                colorbar=dict(
                    title=dict(text=cb_title, font=dict(size=10.5, color="#334155"), side="top"),
                    thickness=12,
                    len=0.72,
                    y=0.46,
                    x=0.98,
                    tickfont=dict(size=10, color="#64748B"),
                    outlinewidth=0,
                ),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]} (%{customdata[1]})</b> · %{customdata[2]}<br>"
                    "Rank: %{customdata[3]} · Medals: <b>%{customdata[4]:,}</b> "
                    "(%{customdata[5]}G / %{customdata[6]}S / %{customdata[7]}B)<br>"
                    "Athletes: %{customdata[8]:,} · Efficiency: %{customdata[9]:.1f} / 100 ath<br>"
                    "Female: %{customdata[10]} · Foreign-born: %{customdata[11]}"
                    "<extra></extra>"
                ),
            )
        ]
    )

    geo_cfg: dict[str, Any] = dict(
        projection_type="natural earth",
        showframe=False,
        showcoastlines=False,
        showcountries=True,
        countrycolor="#CBD5E1",
        countrywidth=0.45,
        showland=True,
        landcolor="#EEF2F6",
        showocean=True,
        oceancolor="#F8FAFC",
        bgcolor="rgba(0,0,0,0)",
        lataxis_range=[-55, 80],
    )
    if filtered["active_filters"]["is_geo_filtered"] and 1 <= len(mapped) <= 30:
        geo_cfg["fitbounds"] = "locations"

    if not excluded.empty:
        excl_nz = excluded[excluded[z_col].fillna(0) > 0]
        if not excl_nz.empty:
            if metric == "medals":
                notes = [f"{r.country_code} ({int(r.total_medals)}M)" for r in excl_nz.itertuples(index=False)]
            elif metric == "athletes":
                notes = [f"{r.country_code} ({int(r.total_athletes)}A)" for r in excl_nz.itertuples(index=False)]
            else:
                notes = [f"{r.country_code} ({float(r.roi_100):.1f})" for r in excl_nz.itertuples(index=False)]
            fig.add_annotation(
                text=f"Non-ISO teams: {', '.join(notes)}",
                x=0.01,
                y=0.02,
                xref="paper",
                yref="paper",
                showarrow=False,
                xanchor="left",
                yanchor="bottom",
                font=dict(size=9.5, color="#64748B"),
            )

    apply_editorial_layout(fig, height=height, margin=dict(l=4, r=16, t=8, b=8), geo=geo_cfg)
    return fig


def plot_delegation_roi_scatter(
    filtered: dict[str, Any],
    scale: str = "log",
    height: int | None = 370,
) -> go.Figure:
    """Delegation ROI scatter with clean log ticks, quadrant benchmarks & haloed labels."""
    cty = filtered["countries_summary"]
    if cty.empty:
        return _empty_figure("Country Efficiency — Athletes vs. Medals", height=height)

    scale = "linear" if scale == "linear" else "log"
    base = cty[cty["total_athletes"] > 0].copy()
    if base.empty:
        return _empty_figure("Country Efficiency — Athletes vs. Medals", height=height)

    total_ath_all = float(base["total_athletes"].sum())
    total_med_all = float(base["total_medals"].sum())
    avg_rate = (total_med_all / total_ath_all) if total_ath_all > 0 else 0.0

    if scale == "log":
        plot_df = base[base["total_medals"] > 0].copy()
        if plot_df.empty:
            return _empty_figure(
                "Country Efficiency — Athletes vs. Medals",
                height=height,
                message="No medalling NOCs for log scale (try Linear)",
            )
    else:
        plot_df = base.copy()

    max_gold = float(plot_df["gold"].max()) if not plot_df.empty else 0.0
    max_sports = float(plot_df["num_sports"].max()) if not plot_df.empty else 1.0
    if max_gold > 0:
        sizes = 7.0 + np.sqrt(plot_df["gold"].astype(float) / max_gold) * 16.0
    else:
        sizes = 7.0 + np.sqrt(plot_df["num_sports"].astype(float) / max(max_sports, 1.0)) * 12.0
    plot_df["_size"] = sizes

    cont_order = (
        plot_df.groupby("continent")["total_medals"]
        .sum()
        .sort_values(ascending=False)
        .index.tolist()
    )

    fig = go.Figure()
    for cont in cont_order:
        sub = plot_df[plot_df["continent"] == cont]
        color = CONTINENT_COLORS.get(str(cont), "#64748B")
        short_cont = _SHORT_CONTINENT.get(str(cont), str(cont))
        customdata = list(
            zip(
                [_clean_country_name(c, cc) for c, cc in zip(sub["country"], sub["country_code"])],
                sub["country_code"].astype(str),
                sub["gold"].astype(int),
                sub["silver"].astype(int),
                sub["bronze"].astype(int),
                (sub["medals_per_athlete"].fillna(0.0) * 100.0).round(1),
            )
        )
        fig.add_trace(
            go.Scatter(
                name=short_cont,
                x=sub["total_athletes"].astype(int),
                y=sub["total_medals"].astype(int),
                mode="markers",
                marker=dict(
                    size=sub["_size"],
                    color=color,
                    opacity=0.86,
                    line=dict(color="#FFFFFF", width=1.0),
                ),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]} (%{customdata[1]})</b><br>"
                    "Athletes: %{x:,} · Medals: <b>%{y:,}</b> "
                    "(%{customdata[2]}G / %{customdata[3]}S / %{customdata[4]}B)<br>"
                    "Efficiency: %{customdata[5]:.1f} medals / 100 ath"
                    "<extra></extra>"
                ),
            )
        )

    x_min = max(float(plot_df["total_athletes"].min()), 1.0)
    x_max = max(float(plot_df["total_athletes"].max()), 2.0)
    y_max = max(float(plot_df["total_medals"].max()), 2.0)

    # Median squad size benchmark (use Scatter trace on log axis to avoid Plotly add_vline 10^x bug!)
    if len(plot_df) >= 4:
        med_ath = float(plot_df["total_athletes"].median())
        fig.add_trace(
            go.Scatter(
                x=[med_ath, med_ath],
                y=[1.0 if scale == "log" else 0.0, y_max * 1.22],
                mode="lines",
                line=dict(color="#CBD5E1", width=1.1, dash="dot"),
                hoverinfo="skip",
                showlegend=False,
            )
        )
        fig.add_annotation(
            x=float(np.log10(max(med_ath, 1.0))) if scale == "log" else med_ath,
            y=1.0,
            yref="paper",
            text=f"Med {med_ath:.0f} ath",
            showarrow=False,
            xanchor="left",
            yanchor="top",
            xshift=4,
            yshift=-4,
            font=dict(size=9.5, color="#64748B"),
        )

    # Average efficiency reference line
    if avg_rate > 0 and len(plot_df) >= 2:
        x_line = np.geomspace(x_min, x_max, 50) if scale == "log" else np.array([x_min, x_max])
        y_line = x_line * avg_rate
        if scale == "log":
            keep = y_line >= 1.0
            x_line, y_line = x_line[keep], y_line[keep]
        if len(x_line) >= 2:
            fig.add_trace(
                go.Scatter(
                    x=x_line,
                    y=y_line,
                    mode="lines",
                    line=dict(color="#64748B", width=1.2, dash="dash"),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
            fig.add_annotation(
                xref="paper",
                yref="paper",
                x=0.98,
                y=0.04,
                text=f"Avg {avg_rate * 100.0:.1f} / 100 ath",
                showarrow=False,
                xanchor="right",
                yanchor="bottom",
                bgcolor="rgba(255,255,255,0.85)",
                borderpad=2,
                font=dict(size=10, color="#475569"),
            )

    # Quiet quadrant callouts
    if len(plot_df) >= 8:
        fig.add_annotation(
            xref="paper", yref="paper", x=0.02, y=0.97,
            text="High Efficiency", showarrow=False, xanchor="left", yanchor="top",
            font=dict(size=9.5, color="#0F766E"),
            bgcolor="rgba(15,118,110,0.06)", borderpad=3,
        )
        fig.add_annotation(
            xref="paper", yref="paper", x=0.98, y=0.98,
            text="Scale Powerhouses", showarrow=False, xanchor="right", yanchor="top",
            font=dict(size=9.5, color="#334155"),
            bgcolor="rgba(51,65,85,0.06)", borderpad=3,
        )

    # Well-spaced callout annotations with white halo (zero overlap on PRK or USA!)
    top_med = plot_df.sort_values(["total_medals", "gold"], ascending=[False, False]).head(3)
    eff_pool = plot_df[(plot_df["total_medals"] > 0) & (plot_df["total_athletes"] >= 5)]
    top_eff = eff_pool.sort_values(["medals_per_athlete", "total_medals"], ascending=[False, False]).head(2)
    cand_codes = list(dict.fromkeys(list(top_med["country_code"]) + list(top_eff["country_code"])))
    cand_df = plot_df[plot_df["country_code"].isin(cand_codes)].copy()

    x_span = max(x_max - x_min, 1.0)
    y_span = max(y_max - float(plot_df["total_medals"].min()), 1.0)
    placed_pts: list[tuple[float, float]] = []
    offsets: list[tuple[int, int, str, str]] = [
        (-16, -6, "right", "middle"),
        (0, -14, "center", "top"),
        (-10, 12, "right", "bottom"),
        (10, 12, "left", "bottom"),
        (0, 14, "center", "bottom"),
    ]
    for code in cand_codes:
        match = cand_df[cand_df["country_code"] == code]
        if match.empty:
            continue
        r = match.iloc[0]
        xv, yv = float(r["total_athletes"]), float(r["total_medals"])
        if scale == "log":
            px, py = float(np.log10(max(xv, 1.0))), float(np.log10(max(yv, 1.0)))
            too_close = any(((px - ox) ** 2 + (py - oy) ** 2) ** 0.5 < 0.52 for ox, oy in placed_pts)
            ax_val, ay_val = px, py
        else:
            px, py = xv / x_span, yv / y_span
            too_close = any(((px - ox) ** 2 + (py - oy) ** 2) ** 0.5 < 0.12 for ox, oy in placed_pts)
            ax_val, ay_val = xv, yv
        if too_close:
            continue
        xsh, ysh, xanc, yanc = offsets[len(placed_pts) % len(offsets)]
        fig.add_annotation(
            x=ax_val,
            y=ay_val,
            text=f"<b>{code}</b>",
            showarrow=False,
            xshift=xsh,
            yshift=ysh,
            xanchor=xanc,
            yanchor=yanc,
            bgcolor="rgba(255,255,255,0.88)",
            bordercolor="rgba(203,213,225,0.6)",
            borderwidth=0.6,
            borderpad=2,
            font=dict(size=9.5, color="#0F172A", family=_FONT_FAMILY),
        )
        placed_pts.append((px, py))
        if len(placed_pts) >= 5:
            break

    if scale == "log":
        xaxis_cfg = clean_log_axis(x_max, x_min, title="Athletes Sent (log scale)")
        yaxis_cfg = clean_log_axis(y_max, 1.0, title="Total Medals Won (log scale)")
        yaxis_cfg["range"] = [float(np.log10(0.75)), float(np.log10(max(y_max * 2.5, 290.0)))]
    else:
        xaxis_cfg = dict(
            title=dict(text="Athletes Sent", font=dict(size=11, color="#475569"), standoff=8),
            gridcolor="#EDF2F7", zeroline=False, tickfont=dict(size=10.5, color="#64748B"),
        )
        yaxis_cfg = dict(
            title=dict(text="Total Medals Won", font=dict(size=11, color="#475569"), standoff=8),
            gridcolor="#EDF2F7", zeroline=False, tickfont=dict(size=10.5, color="#64748B"),
        )

    apply_editorial_layout(
        fig,
        height=height,
        show_top_legend=True,
        margin=dict(l=54, r=18, t=38, b=46),
        xaxis=xaxis_cfg,
        yaxis=yaxis_cfg,
    )
    return fig


def plot_roi_ranking(
    filtered: dict[str, Any],
    top_n: int = 12,
    height: int | None = 340,
) -> go.Figure:
    """Ranked efficiency horizontal bar chart: Medals per 100 Athletes (min 5 athletes)."""
    cty = filtered["countries_summary"]
    if cty.empty:
        return _empty_figure("Medals per 100 Athletes", height=height)

    base = cty[cty["total_athletes"] > 0].copy()
    avg_roi = (float(base["total_medals"].sum()) / max(float(base["total_athletes"].sum()), 1.0)) * 100.0

    pool = base[(base["total_medals"] > 0) & (base["total_athletes"] >= 5)].copy()
    if len(pool) < 5:
        pool = base[(base["total_medals"] > 0) & (base["total_athletes"] >= 1)].copy()
    if pool.empty:
        return _empty_figure("Medals per 100 Athletes", height=height, message="No medalling NOCs in selection")

    pool["roi_100"] = (pool["total_medals"] / pool["total_athletes"] * 100.0).round(1)
    top = pool.sort_values(["roi_100", "total_medals", "country_code"], ascending=[False, False, True]).head(top_n).iloc[::-1]

    y_labels = [
        f"{_clean_country_name(r.country, r.country_code)[:18]} ({r.country_code})"
        for r in top.itertuples(index=False)
    ]
    vals = top["roi_100"].tolist()
    colors = [PARIS_PALETTE["gold"] if v >= 20.0 else PARIS_PALETTE["teal"] for v in vals]
    texts = [f"{r.roi_100:.1f}  ({int(r.total_medals)}M/{int(r.total_athletes)}A)" for r in top.itertuples(index=False)]

    fig = go.Figure(
        go.Bar(
            y=y_labels,
            x=vals,
            orientation="h",
            marker=dict(color=colors, line=dict(color="#FFFFFF", width=0.5)),
            text=texts,
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=10, color="#0F172A", family=_FONT_FAMILY),
            hovertemplate="<b>%{y}</b><br>Efficiency: %{x:.1f} medals / 100 ath<extra></extra>",
        )
    )
    fig.add_vline(
        x=avg_roi,
        line_dash="dash",
        line_color="#64748B",
        line_width=1.2,
        annotation_text=f"Avg {avg_roi:.1f}",
        annotation_position="top",
        annotation_font=dict(size=9.5, color="#475569"),
    )
    max_v = max(vals)
    apply_editorial_layout(
        fig,
        height=height,
        bargap=0.28,
        margin=dict(l=8, r=76, t=26, b=34),
        xaxis=dict(
            title=dict(text="Medals per 100 Athletes (min 5-athlete squad)", font=dict(size=10.5, color="#64748B")),
            range=[0, max_v * 1.38 + 2],
            gridcolor="#EDF2F7",
            zeroline=False,
            tickfont=dict(size=10, color="#64748B"),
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


def plot_medal_hierarchy(
    filtered: dict[str, Any],
    mode: str = "roi_rank",
    height: int | None = 340,
) -> go.Figure:
    """Efficiency Ranking, Treemap, or Sunburst switchable visual."""
    if mode == "roi_rank":
        return plot_roi_ranking(filtered, top_n=12, height=height)

    med = filtered["medals"]
    if med.empty:
        return _empty_figure("Medal Hierarchy", height=height, message="No medals match selection")

    mode = "sunburst" if mode == "sunburst" else "treemap"
    grouped = (
        med.groupby(["continent", "country", "discipline"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    total_medals = int(grouped["count"].sum())

    ids: list[str] = ["root"]
    labels: list[str] = ["Paris 2024"]
    parents: list[str] = [""]
    values: list[int] = [total_medals]
    colors: list[str] = ["#F8FAFC"]
    customdata: list[str] = ["All Selection"]

    cont_totals = grouped.groupby("continent")["count"].sum().sort_values(ascending=False)
    for cont, cont_sum in cont_totals.items():
        cont_str = str(cont)
        short_c = _SHORT_CONTINENT.get(cont_str, cont_str)
        c_id = f"cont::{cont_str}"
        base_color = CONTINENT_COLORS.get(cont_str, "#64748B")
        ids.append(c_id)
        labels.append(short_c)
        parents.append("root")
        values.append(int(cont_sum))
        colors.append(base_color)
        customdata.append(f"{cont_sum / total_medals * 100.0:.1f}% of selection")

        sub_cont = grouped[grouped["continent"] == cont]
        ctry_totals = sub_cont.groupby("country")["count"].sum().sort_values(ascending=False)
        for ctry, ctry_sum in ctry_totals.items():
            ctry_str = str(ctry)
            n_id = f"noc::{cont_str}::{ctry_str}"
            ids.append(n_id)
            labels.append(ctry_str)
            parents.append(c_id)
            values.append(int(ctry_sum))
            colors.append(_hex_to_rgba(base_color, 0.80))
            customdata.append(f"{ctry_sum / max(cont_sum, 1) * 100.0:.1f}% of {short_c}")

            sub_ctry = sub_cont[sub_cont["country"] == ctry].sort_values("count", ascending=False)
            for row in sub_ctry.itertuples(index=False):
                disc_str = str(row.discipline)
                disc_cnt = int(row.count)
                ids.append(f"sp::{cont_str}::{ctry_str}::{disc_str}")
                labels.append(disc_str)
                parents.append(n_id)
                values.append(disc_cnt)
                colors.append(_hex_to_rgba(base_color, 0.44))
                customdata.append(f"{disc_cnt / max(ctry_sum, 1) * 100.0:.1f}% of {ctry_str}")

    if mode == "sunburst":
        trace = go.Sunburst(
            ids=ids,
            labels=labels,
            parents=parents,
            values=values,
            branchvalues="total",
            maxdepth=2,
            marker=dict(colors=colors, line=dict(color="#FFFFFF", width=1.0)),
            insidetextorientation="horizontal",
            customdata=customdata,
            hovertemplate="<b>%{label}</b><br>%{value:,} medals · %{customdata}<extra></extra>",
        )
    else:
        trace = go.Treemap(
            ids=ids,
            labels=labels,
            parents=parents,
            values=values,
            branchvalues="total",
            maxdepth=2,
            root_color="#F8FAFC",
            pathbar=dict(visible=True, thickness=22, textfont=dict(size=11, color="#334155")),
            tiling=dict(packing="squarify", pad=3),
            textinfo="label+value",
            textfont=dict(size=11, family=_FONT_FAMILY),
            marker=dict(colors=colors, line=dict(color="#FFFFFF", width=1.2)),
            customdata=customdata,
            hovertemplate="<b>%{label}</b><br>%{value:,} medals · %{customdata}<extra></extra>",
        )

    fig = go.Figure(data=[trace])
    apply_editorial_layout(
        fig,
        height=height,
        margin=dict(l=6, r=6, t=10, b=6),
        uniformtext=dict(minsize=9, mode="hide"),
    )
    return fig


def plot_continental_or_compare_or_migration(
    filtered: dict[str, Any],
    mode: str = "continents",
    height: int | None = 340,
) -> go.Figure:
    """Switchable visual: Continental G/S/B, NOC Profile (unit-safe), or Talent Flow."""
    mode = mode if mode in ("continents", "noc_compare", "migration") else "continents"

    if mode == "migration":
        ath = filtered["athletes"]
        if ath.empty:
            return _empty_figure("Athlete Talent Migration", height=height, message="No cross-border birth flows in selection")
        mask = (
            ath["is_migrant_birth"].fillna(False).astype(bool)
            & ath["birth_country"].notna()
            & ath["country"].notna()
        )
        mig = ath[mask].copy()
        if mig.empty:
            return _empty_figure("Athlete Talent Migration", height=height, message="No cross-border birth flows in selection")

        flows = (
            mig.assign(_is_med=mig["is_medallist"].fillna(False).astype(bool))
            .groupby(["birth_country", "country", "continent"], as_index=False)
            .agg(count=("code", "size"), medallists=("_is_med", "sum"))
            .sort_values(["count", "medallists"], ascending=[False, False])
            .head(12)
        )
        origins = sorted(flows["birth_country"].astype(str).unique().tolist())
        dests = sorted(flows["country"].astype(str).unique().tolist())
        n_orig = len(origins)
        orig_idx = {name: i for i, name in enumerate(origins)}
        dest_idx = {name: n_orig + i for i, name in enumerate(dests)}
        dest_cont = flows.drop_duplicates("country").set_index("country")["continent"].to_dict()

        fig = go.Figure(
            data=[
                go.Sankey(
                    arrangement="snap",
                    node=dict(
                        pad=14,
                        thickness=14,
                        line=dict(color="#FFFFFF", width=0.8),
                        label=origins + dests,
                        color=["#475569"] * n_orig + [CONTINENT_COLORS.get(str(dest_cont.get(d, "")), "#0F766E") for d in dests],
                    ),
                    link=dict(
                        source=[orig_idx[str(r.birth_country)] for r in flows.itertuples(index=False)],
                        target=[dest_idx[str(r.country)] for r in flows.itertuples(index=False)],
                        value=[int(r.count) for r in flows.itertuples(index=False)],
                        color="rgba(15, 118, 110, 0.22)",
                        customdata=[int(r.medallists) for r in flows.itertuples(index=False)],
                        hovertemplate="%{source.label} → %{target.label}<br>%{value:,} athletes (%{customdata:,} medallists)<extra></extra>",
                    ),
                )
            ]
        )
        apply_editorial_layout(fig, height=height, margin=dict(l=10, r=10, t=10, b=10), font=dict(family=_FONT_FAMILY, size=10.5, color="#0F172A"))
        return fig

    cty = filtered["countries_summary"]
    if cty.empty:
        return _empty_figure("Continental Standings (G / S / B)", height=height)

    if mode == "noc_compare":
        sel_countries = filtered["active_filters"].get("countries", [])
        if 2 <= len(sel_countries) <= 6:
            comp = cty[cty["country_code"].isin(sel_countries)].sort_values(
                ["total_medals", "gold", "total_athletes"], ascending=[False, False, False]
            )
        else:
            comp = cty.sort_values(
                ["total_medals", "gold", "total_athletes"], ascending=[False, False, False]
            ).head(5)

        if comp.empty:
            return _empty_figure("NOC Head-to-Head Profile", height=height)

        total_sports = max(len(filtered["active_disciplines"]), int(comp["num_sports"].max()), 1)
        categories = ["Gold Share (%)", "Medals / 100 Ath", "Female Share (%)", "Sport Breadth (%)"]
        palette = PARIS_PALETTE["line_cycle"]

        fig = go.Figure()
        for idx, row in enumerate(comp.itertuples(index=False)):
            t_med = int(row.total_medals)
            t_ath = int(row.total_athletes)
            gold_pct = (int(row.gold) / t_med * 100.0) if t_med > 0 else 0.0
            roi_raw = float(row.medals_per_athlete) * 100.0 if pd.notna(row.medals_per_athlete) else 0.0
            roi_plot = min(roi_raw, 100.0)
            fem_pct = float(row.female_pct) if pd.notna(row.female_pct) else 0.0
            breadth_pct = min(int(row.num_sports) / total_sports * 100.0, 100.0)

            y_vals = [round(gold_pct, 1), round(roi_plot, 1), round(fem_pct, 1), round(breadth_pct, 1)]
            details = [
                f"{gold_pct:.1f}% ({int(row.gold)}/{t_med} gold)",
                f"{roi_raw:.1f} medals / 100 ath ({t_med}M / {t_ath}A)",
                f"{fem_pct:.1f}% ({int(row.female_athletes)}/{t_ath} female)",
                f"{breadth_pct:.1f}% ({int(row.num_sports)}/{total_sports} sports)",
            ]
            fig.add_trace(
                go.Bar(
                    name=str(row.country_code),
                    x=categories,
                    y=y_vals,
                    marker=dict(color=palette[idx % len(palette)], line=dict(color="#FFFFFF", width=0.5)),
                    customdata=details,
                    hovertemplate=f"<b>{_clean_country_name(row.country, row.country_code)} ({row.country_code})</b><br>%{{x}}: %{{customdata}}<extra></extra>",
                )
            )

        apply_editorial_layout(
            fig,
            height=height,
            show_top_legend=True,
            barmode="group",
            bargap=0.22,
            bargroupgap=0.06,
            margin=dict(l=46, r=14, t=36, b=34),
            xaxis=dict(showgrid=False, tickfont=dict(size=10.5, color="#0F172A")),
            yaxis=dict(
                title=dict(text="Score (0–100 scale)", font=dict(size=10.5, color="#64748B")),
                range=[0, 108],
                gridcolor="#EDF2F7",
                zeroline=False,
                tickfont=dict(size=10.5, color="#64748B"),
            ),
        )
        return fig

    # Default: Continental Standings (grouped Gold / Silver / Bronze)
    cont = (
        cty.groupby("continent", as_index=False)
        .agg(
            gold=("gold", "sum"),
            silver=("silver", "sum"),
            bronze=("bronze", "sum"),
            total_medals=("total_medals", "sum"),
            total_athletes=("total_athletes", "sum"),
        )
    )
    cont = cont[cont["total_athletes"] > 0].sort_values(
        ["total_medals", "gold", "total_athletes"], ascending=[False, False, False]
    )
    if cont.empty:
        return _empty_figure("Continental Standings (G / S / B)", height=height)

    cont["rate_100"] = (cont["total_medals"] / cont["total_athletes"] * 100.0).round(1)
    x_labels = [_SHORT_CONTINENT.get(str(c), str(c)) for c in cont["continent"]]
    customdata = list(
        zip(
            cont["continent"].astype(str),
            cont["total_medals"].astype(int),
            cont["total_athletes"].astype(int),
            cont["rate_100"].astype(float),
        )
    )

    fig = go.Figure()
    for medal_label, col in (("Gold Medal", "gold"), ("Silver Medal", "silver"), ("Bronze Medal", "bronze")):
        short = medal_label.replace(" Medal", "")
        fig.add_trace(
            go.Bar(
                name=short,
                x=x_labels,
                y=cont[col].astype(int),
                marker=dict(color=MEDAL_COLORS[medal_label], line=dict(color="#FFFFFF", width=0.5)),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    f"{short}: " + "%{y:,} · Total: %{customdata[1]:,}<br>"
                    "Athletes: %{customdata[2]:,} · Efficiency: %{customdata[3]:.1f} / 100 ath"
                    "<extra></extra>"
                ),
            )
        )

    apply_editorial_layout(
        fig,
        height=height,
        show_top_legend=True,
        barmode="group",
        bargap=0.24,
        bargroupgap=0.06,
        margin=dict(l=44, r=14, t=36, b=34),
        xaxis=dict(showgrid=False, tickfont=dict(size=10.5, color="#0F172A")),
        yaxis=dict(
            title=dict(text="Medals", font=dict(size=10.5, color="#64748B")),
            gridcolor="#EDF2F7",
            zeroline=False,
            tickfont=dict(size=10.5, color="#64748B"),
        ),
    )
    return fig


def _short_sport_geo(name: str, max_len: int = 18) -> str:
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
        .replace("Cycling Track", "Track Cycling")
        .replace("Cycling Road", "Road Cycling")
        .replace("Modern Pentathlon", "Mod. Pent.")
        .replace("Beach Volleyball", "Beach Volley.")
        .replace("Table Tennis", "Table Tennis")
    )
    return s if len(s) <= max_len else s[: max_len - 1].rstrip() + "…"


def _build_noc_sport_df(filtered: dict[str, Any]) -> pd.DataFrame:
    """Build (country_code, discipline) table of unique athletes sent & official medals won."""
    ath = filtered["athletes"]
    med = filtered["medals"]
    cols = ["country_code", "discipline", "athletes", "medals"]
    if ath.empty and med.empty:
        return pd.DataFrame(columns=cols)

    ath_counts = pd.DataFrame(columns=["country_code", "discipline", "athletes"])
    if not ath.empty:
        work = ath[["code", "country_code", "disciplines", "primary_discipline"]].copy()
        work["country_code"] = work["country_code"].astype(str)
        work["code"] = work["code"].astype(str)
        raw_disc = work["disciplines"].where(
            work["disciplines"].notna() & (work["disciplines"].astype(str).str.strip() != ""),
            work["primary_discipline"],
        )
        work = work.assign(_d=raw_disc.fillna("").astype(str).str.split("|")).explode("_d")
        work["_d"] = work["_d"].str.strip()
        work = work[work["_d"] != ""].drop_duplicates(subset=["country_code", "_d", "code"])
        if not work.empty:
            ath_counts = (
                work.groupby(["country_code", "_d"], as_index=False)
                .size()
                .rename(columns={"_d": "discipline", "size": "athletes"})
            )

    med_counts = pd.DataFrame(columns=["country_code", "discipline", "medals"])
    if not med.empty:
        mw = med[["country_code", "discipline"]].dropna().copy()
        mw["country_code"] = mw["country_code"].astype(str)
        mw["discipline"] = mw["discipline"].astype(str).str.strip()
        mw = mw[mw["discipline"] != ""]
        if not mw.empty:
            med_counts = (
                mw.groupby(["country_code", "discipline"], as_index=False)
                .size()
                .rename(columns={"size": "medals"})
            )

    if ath_counts.empty and med_counts.empty:
        return pd.DataFrame(columns=cols)

    merged = ath_counts.merge(med_counts, on=["country_code", "discipline"], how="outer")
    merged["athletes"] = merged["athletes"].fillna(0).astype(int)
    merged["medals"] = merged["medals"].fillna(0).astype(int)
    return merged


def plot_sport_investment_roi(
    filtered: dict[str, Any],
    mode: str = "win_rate",
    height: int | None = 350,
) -> go.Figure:
    """Sport-level delegation medal conversion rate & open gems (setup for Best Sport to Fund)."""
    mode = "open_gems" if mode == "open_gems" else "win_rate"
    ns = _build_noc_sport_df(filtered)
    if ns.empty:
        return _empty_figure("Sport Medal Win Rate", height=height)

    n_active_nocs = int(ns["country_code"].nunique())
    # Single / small delegation guard: show actual footprint & yield instead of binary 0%/100%
    if n_active_nocs <= 3:
        agg = (
            ns.groupby("discipline", as_index=False)
            .agg(athletes=("athletes", "sum"), medals=("medals", "sum"))
            .sort_values(["medals", "athletes", "discipline"], ascending=[False, False, True])
            .head(12)
            .iloc[::-1]
        )
        if agg.empty:
            return _empty_figure("Sport Medal Win Rate", height=height)
        y_labels = [_short_sport_geo(s, 18) for s in agg["discipline"]]
        colors = [PARIS_PALETTE["teal"] if int(m) > 0 else PARIS_PALETTE["silver"] for m in agg["medals"]]
        text_labels = [f"{int(r.medals)}M · {int(r.athletes)} ath" for r in agg.itertuples(index=False)]
        max_x = max(int(agg["athletes"].max()), 1)
        customdata = list(
            zip(
                agg["discipline"].astype(str),
                agg["medals"].astype(int),
                agg["athletes"].astype(int),
                (agg["medals"] / np.maximum(agg["athletes"], 1) * 100.0).round(1),
            )
        )
        fig = go.Figure(
            go.Bar(
                y=y_labels,
                x=agg["athletes"].astype(int),
                orientation="h",
                marker=dict(color=colors, line=dict(color="#FFFFFF", width=0.5)),
                text=text_labels,
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=9.5, color="#0F172A"),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Athletes sent: %{customdata[2]:,}<br>"
                    "Official medals: %{customdata[1]:,}<br>"
                    "Yield: %{customdata[3]:.1f} medals / 100 ath<extra></extra>"
                ),
            )
        )
        apply_editorial_layout(
            fig,
            height=height,
            bargap=0.28,
            margin=dict(l=8, r=86, t=18, b=32),
            xaxis=dict(
                title=dict(text="Athletes Sent (selected NOCs · teal = medalled)", font=dict(size=10.5, color="#64748B")),
                range=[0, max_x * 1.38 + 1],
                gridcolor="#EDF2F7",
                zeroline=False,
                tickfont=dict(size=10, color="#64748B"),
            ),
            yaxis=dict(showgrid=False, categoryorder="array", categoryarray=y_labels, tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
        )
        return fig

    agg = ns.groupby("discipline", as_index=False).agg(
        n_nocs=("country_code", "nunique"),
        medalling_nocs=("medals", lambda s: int((s > 0).sum())),
        total_medals=("medals", "sum"),
        total_athletes=("athletes", "sum"),
    )
    agg = agg[agg["total_athletes"] > 0].copy()
    if agg.empty:
        return _empty_figure("Sport Medal Win Rate", height=height)

    agg["win_rate_pct"] = agg["medalling_nocs"] / np.maximum(agg["n_nocs"], 1) * 100.0
    agg["avg_squad"] = agg["total_athletes"] / np.maximum(agg["n_nocs"], 1)
    agg["medals_per_100"] = agg["total_medals"] / np.maximum(agg["total_athletes"], 1) * 100.0

    pool = agg[agg["n_nocs"] >= 8]
    if len(pool) < 6:
        pool = agg[agg["n_nocs"] >= 3]
    if pool.empty:
        pool = agg

    if mode == "open_gems":
        gems = pool[pool["avg_squad"] <= 6.0]
        if len(gems) < 6:
            gems = pool
        top = (
            gems.sort_values(["medals_per_100", "total_medals", "discipline"], ascending=[False, False, True])
            .head(12)
            .iloc[::-1]
        )
        y_labels = [_short_sport_geo(s, 18) for s in top["discipline"]]
        text_labels = [f"{r.medals_per_100:.1f}/100 · {r.avg_squad:.1f} ath" for r in top.itertuples(index=False)]
        max_x = max(float(top["medals_per_100"].max()), 1.0)
        customdata = list(
            zip(
                top["discipline"].astype(str),
                top["medalling_nocs"].astype(int),
                top["n_nocs"].astype(int),
                top["total_medals"].astype(int),
                top["avg_squad"].round(1),
                top["win_rate_pct"].round(1),
            )
        )
        fig = go.Figure(
            go.Bar(
                y=y_labels,
                x=top["medals_per_100"].round(2),
                orientation="h",
                marker=dict(color=PARIS_PALETTE["teal"], line=dict(color="#FFFFFF", width=0.5)),
                text=text_labels,
                textposition="outside",
                cliponaxis=False,
                textfont=dict(size=9.5, color="#0F172A"),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]}</b><br>"
                    "Medals / 100 athletes: %{x:.1f}<br>"
                    "Avg squad / NOC: %{customdata[4]:.1f} athletes<br>"
                    "Country win rate: %{customdata[5]:.1f}% (%{customdata[1]}/%{customdata[2]} NOCs)<br>"
                    "Total medals: %{customdata[3]:,}<extra></extra>"
                ),
            )
        )
        apply_editorial_layout(
            fig,
            height=height,
            bargap=0.28,
            margin=dict(l=8, r=104, t=18, b=32),
            xaxis=dict(
                title=dict(text="Official Medals per 100 Athletes (small-squad accessible sports)", font=dict(size=10.5, color="#64748B")),
                range=[0, max_x * 1.38 + 0.5],
                gridcolor="#EDF2F7",
                zeroline=False,
                tickfont=dict(size=10, color="#64748B"),
            ),
            yaxis=dict(showgrid=False, categoryorder="array", categoryarray=y_labels, tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
        )
        return fig

    # Default: win_rate
    top = (
        pool.sort_values(["win_rate_pct", "total_medals", "discipline"], ascending=[False, False, True])
        .head(12)
        .iloc[::-1]
    )
    y_labels = [_short_sport_geo(s, 18) for s in top["discipline"]]
    colors = [
        PARIS_PALETTE["gold"] if w >= 35.0 else (PARIS_PALETTE["teal"] if w >= 20.0 else "#334155")
        for w in top["win_rate_pct"]
    ]
    text_labels = [f"{r.win_rate_pct:.0f}% ({int(r.medalling_nocs)}/{int(r.n_nocs)})" for r in top.itertuples(index=False)]
    max_x = max(float(top["win_rate_pct"].max()), 20.0)
    customdata = list(
        zip(
            top["discipline"].astype(str),
            top["medalling_nocs"].astype(int),
            top["n_nocs"].astype(int),
            top["total_medals"].astype(int),
            top["avg_squad"].round(1),
            top["medals_per_100"].round(1),
        )
    )
    fig = go.Figure(
        go.Bar(
            y=y_labels,
            x=top["win_rate_pct"].round(1),
            orientation="h",
            marker=dict(color=colors, line=dict(color="#FFFFFF", width=0.5)),
            text=text_labels,
            textposition="outside",
            cliponaxis=False,
            textfont=dict(size=9.5, color="#0F172A"),
            customdata=customdata,
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>"
                "Entering NOCs winning ≥1 medal: %{x:.1f}% (%{customdata[1]}/%{customdata[2]})<br>"
                "Total medals: %{customdata[3]:,} · Avg squad/NOC: %{customdata[4]:.1f}<br>"
                "Yield: %{customdata[5]:.1f} medals / 100 ath<extra></extra>"
            ),
        )
    )
    apply_editorial_layout(
        fig,
        height=height,
        bargap=0.28,
        margin=dict(l=8, r=92, t=18, b=32),
        xaxis=dict(
            title=dict(text="Entering Countries Winning ≥1 Medal (%)", font=dict(size=10.5, color="#64748B")),
            range=[0, min(115.0, max_x * 1.28 + 4.0)],
            ticksuffix="%",
            gridcolor="#EDF2F7",
            zeroline=False,
            tickfont=dict(size=10, color="#64748B"),
        ),
        yaxis=dict(showgrid=False, categoryorder="array", categoryarray=y_labels, tickfont=dict(size=10.5, color="#0F172A"), automargin=True),
    )
    return fig


def plot_noc_sport_matrix(
    filtered: dict[str, Any],
    mode: str = "medals",
    height: int | None = 350,
) -> go.Figure:
    """Country × Sport medal yield heatmap (setup for Best Sport to Fund)."""
    mode = "efficiency" if mode == "efficiency" else "medals"
    ns = _build_noc_sport_df(filtered)
    if ns.empty:
        return _empty_figure("Country × Sport Medal Matrix", height=height)

    noc_rank = (
        ns.groupby("country_code", as_index=False)
        .agg(total_medals=("medals", "sum"), total_athletes=("athletes", "sum"))
        .sort_values(["total_medals", "total_athletes", "country_code"], ascending=[False, False, True])
    )
    top_nocs = noc_rank["country_code"].head(10).tolist()
    sub = ns[ns["country_code"].isin(top_nocs)]
    sp_rank = (
        sub.groupby("discipline", as_index=False)
        .agg(total_medals=("medals", "sum"), total_athletes=("athletes", "sum"))
        .sort_values(["total_medals", "total_athletes", "discipline"], ascending=[False, False, True])
    )
    top_sports = sp_rank["discipline"].head(10).tolist()
    if not top_nocs or not top_sports:
        return _empty_figure("Country × Sport Medal Matrix", height=height)

    med_piv = (
        sub.pivot_table(index="country_code", columns="discipline", values="medals", aggfunc="sum", fill_value=0)
        .reindex(index=top_nocs, columns=top_sports, fill_value=0)
        .iloc[::-1]
    )
    ath_piv = (
        sub.pivot_table(index="country_code", columns="discipline", values="athletes", aggfunc="sum", fill_value=0)
        .reindex(index=top_nocs, columns=top_sports, fill_value=0)
        .iloc[::-1]
    )

    med_arr = med_piv.to_numpy(dtype=float)
    ath_arr = ath_piv.to_numpy(dtype=float)
    eff_arr = np.where(ath_arr > 0, med_arr / np.maximum(ath_arr, 1.0) * 100.0, 0.0)

    x_labels = [_short_sport_geo(s, 14) for s in top_sports]
    y_labels = med_piv.index.astype(str).tolist()
    customdata = np.stack(
        [
            np.broadcast_to(np.array(top_sports, dtype=object), med_arr.shape),
            med_arr.astype(int),
            ath_arr.astype(int),
            np.round(eff_arr, 1),
        ],
        axis=-1,
    )

    if mode == "efficiency":
        z_vals = np.clip(eff_arr, 0.0, 100.0)
        text_mat = [[f"{eff_arr[i, j]:.0f}" if med_arr[i, j] > 0 else "" for j in range(len(top_sports))] for i in range(len(y_labels))]
        cb_title = "Med/100"
        hover_tpl = (
            "<b>%{y} · %{customdata[0]}</b><br>"
            "Medals / 100 ath: %{customdata[3]:.1f}<br>"
            "Official medals: %{customdata[1]:,} · Athletes: %{customdata[2]:,}<extra></extra>"
        )
    else:
        z_vals = med_arr
        text_mat = [[f"{int(med_arr[i, j])}" if med_arr[i, j] > 0 else "" for j in range(len(top_sports))] for i in range(len(y_labels))]
        cb_title = "Medals"
        hover_tpl = (
            "<b>%{y} · %{customdata[0]}</b><br>"
            "Official medals: %{customdata[1]:,}<br>"
            "Athletes sent: %{customdata[2]:,} · Yield: %{customdata[3]:.1f} / 100 ath<extra></extra>"
        )

    fig = go.Figure(
        go.Heatmap(
            z=z_vals,
            x=x_labels,
            y=y_labels,
            text=text_mat,
            texttemplate="%{text}",
            textfont=dict(size=10, color="#0F172A"),
            customdata=customdata,
            hovertemplate=hover_tpl,
            colorscale=[[0.0, "#F8FAFC"], [0.02, "#CCFBF1"], [0.45, "#2DD4BF"], [0.78, "#0F766E"], [1.0, "#D97706"]],
            xgap=2,
            ygap=2,
            colorbar=dict(
                title=dict(text=cb_title, font=dict(size=10, color="#64748B")),
                thickness=10,
                len=0.86,
                tickfont=dict(size=9.5, color="#64748B"),
            ),
        )
    )
    apply_editorial_layout(
        fig,
        height=height,
        margin=dict(l=48, r=24, t=14, b=66),
        xaxis=dict(showgrid=False, tickangle=-30, tickfont=dict(size=9.5, color="#0F172A"), side="bottom"),
        yaxis=dict(showgrid=False, tickfont=dict(size=10.5, color="#0F172A")),
    )
    return fig


def render_geography_matrix_html(filtered: dict[str, Any], top_n: int = 25) -> str:
    """Row 3/4 Power BI drill-through table: Delegation Medal & Efficiency Matrix."""
    cty = filtered["countries_summary"]
    if cty.empty:
        return render_exec_table_html([], [], empty_msg="No delegations match current filters.")

    work = cty.sort_values(
        ["total_medals", "gold", "silver", "bronze", "total_athletes"],
        ascending=[False, False, False, False, False],
    ).head(top_n)

    headers = [
        {"label": "Rank", "align": "right", "min_w": "54px"},
        {"label": "Country (NOC)", "pin": True, "min_w": "185px"},
        {"label": "Continent", "min_w": "110px"},
        {"label": "Athletes", "align": "right", "min_w": "78px"},
        {"label": "Gold", "align": "right", "min_w": "56px"},
        {"label": "Silver", "align": "right", "min_w": "58px"},
        {"label": "Bronze", "align": "right", "min_w": "62px"},
        {"label": "Total", "align": "right", "min_w": "60px"},
        {"label": "Medals / 100 Ath", "align": "right", "min_w": "118px"},
        {"label": "Female %", "align": "right", "min_w": "78px"},
        {"label": "Foreign-Born %", "align": "right", "min_w": "104px"},
    ]
    rows = []
    for r in work.itertuples(index=False):
        rk = f"#{int(r.medal_rank)}" if pd.notna(r.medal_rank) else "—"
        cname = _clean_country_name(r.country, r.country_code)
        roi = float(r.medals_per_athlete) * 100.0 if pd.notna(r.medals_per_athlete) else 0.0
        fem = f"{float(r.female_pct):.1f}%" if pd.notna(r.female_pct) else "—"
        mig = f"{float(r.migrant_birth_pct):.1f}%" if pd.notna(r.migrant_birth_pct) else "—"
        rows.append(
            [
                {"text": rk, "class": "cell-muted"},
                {"html": f"<strong>{cname}</strong> <span class='cell-noc'>{r.country_code}</span>"},
                {"text": _SHORT_CONTINENT.get(str(r.continent), str(r.continent))},
                {"text": f"{int(r.total_athletes):,}"},
                {"html": f'<span class="m-pill m-g">{int(r.gold)}</span>' if int(r.gold) > 0 else '<span class="cell-muted">—</span>'},
                {"html": f'<span class="m-pill m-s">{int(r.silver)}</span>' if int(r.silver) > 0 else '<span class="cell-muted">—</span>'},
                {"html": f'<span class="m-pill m-b">{int(r.bronze)}</span>' if int(r.bronze) > 0 else '<span class="cell-muted">—</span>'},
                {"html": f"<strong>{int(r.total_medals)}</strong>"},
                {"text": f"{roi:.1f}"},
                {"text": fem},
                {"text": mig},
            ]
        )

    return render_exec_table_html(
        headers,
        rows,
        meta_text=f"Showing top {len(rows)} of {len(cty):,} delegations · sorted by total medals",
        max_height_px=340,
    )
