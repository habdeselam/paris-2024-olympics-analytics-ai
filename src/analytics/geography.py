"""Tab 2 Global & Delegation ROI — Choropleth, ROI Scatter, Hierarchy & Comparison/Migration."""

from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from src.analytics.filters import CONTINENT_COLORS, MEDAL_COLORS, PARIS_PALETTE

_FONT_FAMILY = "Segoe UI, Inter, sans-serif"

_SHORT_CONTINENT: dict[str, str] = {
    "North America": "N. America",
    "South America": "S. America",
    "Neutral / Special": "Neutral",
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
    height: int = 180,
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
        font=dict(size=10.5, color=PARIS_PALETTE["muted"]),
    )
    fig.update_layout(
        template="plotly_white",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        height=height,
        margin=dict(l=10, r=10, t=8, b=10),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family=_FONT_FAMILY),
    )
    return fig


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    if len(h) != 6:
        return f"rgba(100,116,139,{alpha})"
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def compute_geography_kpis(filtered: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute 5 delegation efficiency, geographic, and talent mobility KPI cards."""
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
        noc_sub = f"{med_pct:.1f}% won · {n_continents} regions"
    else:
        noc_sub = "No matching NOCs"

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
        lead_sub = f"{lead_m:,}M ({lead_share:.1f}%) · {lead_a:,} ath"
    else:
        lead_name = "—"
        lead_m = 0
        lead_sub = "No medals in selection"

    # 3. Top Delegation ROI (prefer delegations with >=5 athletes)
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
        roi_sub = (
            f"{rate_100:.1f}/100 · {int(best['total_medals'])}M / {int(best['total_athletes'])}A"
        )
    else:
        roi_val = "—"
        roi_num = 0.0
        roi_sub = "No medals in selection"

    # 4. Most Efficient Continent (exclude Neutral / Special when others exist)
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
        eff_sub = f"{eff_rate:.1f} medals / 100 ath"
    else:
        eff_name = "—"
        eff_rate = 0.0
        eff_sub = "No medals in selection"

    # 5. Talent Mobility (foreign-born athletes)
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
            medal_codes = (
                set(am["athlete_code"].astype(str).unique()) if not am.empty else set()
            )
            mig_medallists = len(mig_codes & medal_codes)
        else:
            mig_medallists = int(
                ath.loc[mig_mask, "is_medallist"].fillna(False).astype(bool).sum()
            )
        mig_sub = f"{mig_pct:.1f}% foreign · {mig_medallists:,} med"
    else:
        mig_count = 0
        mig_sub = "No matching athletes"

    return [
        {
            "key": "countries",
            "title": "Medalling NOCs",
            "value": medalling_nocs,
            "value_fmt": f"{medalling_nocs:,} / {total_nocs:,}",
            "subtitle": noc_sub,
        },
        {
            "key": "athletes",
            "title": "Leading Continent",
            "value": lead_m,
            "value_fmt": lead_name,
            "subtitle": lead_sub,
        },
        {
            "key": "medals",
            "title": "Top Delegation ROI",
            "value": roi_num,
            "value_fmt": roi_val,
            "subtitle": roi_sub,
        },
        {
            "key": "sports",
            "title": "Most Efficient Cont.",
            "value": eff_rate,
            "value_fmt": eff_name,
            "subtitle": eff_sub,
        },
        {
            "key": "events",
            "title": "Talent Mobility",
            "value": mig_count,
            "value_fmt": f"{mig_count:,}",
            "subtitle": mig_sub,
        },
    ]


def plot_world_choropleth(
    filtered: dict[str, Any],
    metric: str = "medals",
    height: int = 275,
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
        title = "Delegation ROI — Medals / 100 Ath"
        colorscale = [
            [0.0, "#F5F5F4"],
            [0.05, "#F3E8C6"],
            [0.5, "#C59B27"],
            [1.0, "#7C5B0B"],
        ]
        cb_title = "M/100A"
    elif metric == "athletes":
        z_col = "total_athletes"
        title = "Global Participation — Athletes"
        colorscale = [
            [0.0, "#EEF2F6"],
            [0.05, "#CBD5E1"],
            [0.45, "#334155"],
            [1.0, "#0F172A"],
        ]
        cb_title = "Athletes"
    else:
        z_col = "total_medals"
        title = "Global Medal Map — Medals by NOC"
        colorscale = [
            [0.0, "#EEF3F6"],
            [0.02, "#CBE0E6"],
            [0.35, "#2E8496"],
            [1.0, "#0B3B47"],
        ]
        cb_title = "Medals"

    mapped = work[work["iso3"].notna() & (work["iso3"].astype(str).str.len() == 3)].copy()
    excluded = work[work["iso3"].isna() | (work["iso3"].astype(str).str.len() != 3)].copy()

    if mapped.empty:
        return _empty_figure(title, height=height, message="No ISO-3 mapped NOCs in selection")

    z_vals = mapped[z_col].astype(float)
    max_z = float(z_vals.max()) if not z_vals.empty else 0.0
    zmin = 0.0
    if metric == "roi" and max_z > 0:
        zmax = min(max_z, 45.0)
    else:
        zmax = max(max_z, 1.0)

    rank_str = mapped["medal_rank"].apply(lambda r: f"#{int(r)}" if pd.notna(r) else "—")
    fem_str = mapped["female_pct"].apply(lambda v: f"{float(v):.1f}%" if pd.notna(v) else "—")
    mig_str = mapped["migrant_birth_pct"].apply(lambda v: f"{float(v):.1f}%" if pd.notna(v) else "—")
    customdata = list(
        zip(
            mapped["country"].astype(str),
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
                zmin=zmin,
                zmax=zmax,
                colorscale=colorscale,
                marker_line_color="#FFFFFF",
                marker_line_width=0.5,
                colorbar=dict(
                    title=dict(text=cb_title, font=dict(size=8.2, color="#475569")),
                    thickness=8,
                    len=0.78,
                    y=0.48,
                    x=0.99,
                    tickfont=dict(size=8.2, color="#64748B"),
                    outlinewidth=0,
                ),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]} (%{customdata[1]})</b> · %{customdata[2]}<br>"
                    "Rank: %{customdata[3]} · Medals: <b>%{customdata[4]:,}</b> "
                    "(%{customdata[5]}G / %{customdata[6]}S / %{customdata[7]}B)<br>"
                    "Athletes: %{customdata[8]:,} · ROI: %{customdata[9]:.1f} / 100 ath<br>"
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
        countrywidth=0.4,
        showland=True,
        landcolor="#F1F5F9",
        showocean=True,
        oceancolor="#FFFFFF",
        bgcolor="#FFFFFF",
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
                text=f"Excl. non-ISO: {', '.join(notes)}",
                x=0.01,
                y=0.01,
                xref="paper",
                yref="paper",
                showarrow=False,
                xanchor="left",
                yanchor="bottom",
                font=dict(size=8.5, color="#64748B"),
            )

    fig.update_layout(
        autosize=True,
        geo=geo_cfg,
        template="plotly_white",
        height=height,
        margin=dict(l=4, r=4, t=4, b=4),
        paper_bgcolor="#FFFFFF",
        font=dict(family=_FONT_FAMILY),
    )
    return fig


def plot_delegation_roi_scatter(
    filtered: dict[str, Any],
    scale: str = "log",
    height: int = 275,
) -> go.Figure:
    """Delegation ROI scatter: Athletes vs. Medals with selection-average reference line."""
    cty = filtered["countries_summary"]
    if cty.empty:
        return _empty_figure("Delegation ROI — Athletes vs. Medals", height=height)

    scale = "linear" if scale == "linear" else "log"
    base = cty[cty["total_athletes"] > 0].copy()
    if base.empty:
        return _empty_figure("Delegation ROI — Athletes vs. Medals", height=height)

    total_ath_all = float(base["total_athletes"].sum())
    total_med_all = float(base["total_medals"].sum())
    avg_rate = (total_med_all / total_ath_all) if total_ath_all > 0 else 0.0

    if scale == "log":
        plot_df = base[base["total_medals"] > 0].copy()
        if plot_df.empty:
            return _empty_figure(
                "Delegation ROI — Athletes vs. Medals",
                height=height,
                message="No medalling NOCs for log scale (try Linear)",
            )
        title = f"Delegation ROI — {len(plot_df)} Medalling NOCs"
    else:
        plot_df = base.copy()
        title = f"Delegation ROI — All {len(plot_df)} NOCs"

    max_gold = float(plot_df["gold"].max()) if not plot_df.empty else 0.0
    max_sports = float(plot_df["num_sports"].max()) if not plot_df.empty else 1.0
    if max_gold > 0:
        sizes = 6.0 + np.sqrt(plot_df["gold"].astype(float) / max_gold) * 12.0
    else:
        sizes = 6.0 + np.sqrt(plot_df["num_sports"].astype(float) / max(max_sports, 1.0)) * 10.0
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
                sub["country"].astype(str),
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
                    opacity=0.84,
                    line=dict(color="#FFFFFF", width=0.8),
                ),
                customdata=customdata,
                hovertemplate=(
                    "<b>%{customdata[0]} (%{customdata[1]})</b><br>"
                    "Athletes: %{x:,} · Medals: <b>%{y:,}</b> "
                    "(%{customdata[2]}G / %{customdata[3]}S / %{customdata[4]}B)<br>"
                    "ROI: %{customdata[5]:.1f} medals / 100 ath"
                    "<extra></extra>"
                ),
            )
        )

    # Selection average conversion rate reference line
    if avg_rate > 0 and len(plot_df) >= 2:
        x_min = float(plot_df["total_athletes"].min())
        x_max = float(plot_df["total_athletes"].max())
        x_line = np.geomspace(max(x_min, 1.0), max(x_max, 2.0), 40) if scale == "log" else np.array([x_min, x_max])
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
                    line=dict(color="#94A3B8", width=1.1, dash="dot"),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )
            fig.add_annotation(
                xref="paper",
                yref="paper",
                x=0.02,
                y=0.97,
                text=f"Avg {avg_rate * 100.0:.1f}/100 ath",
                showarrow=False,
                xanchor="left",
                yanchor="top",
                font=dict(size=8.0, color="#64748B"),
            )

    # Up to 5 well-spaced callout labels (top 3 total + top 2 eff >=5 ath), avoiding collisions
    top_med = plot_df.sort_values(["total_medals", "gold"], ascending=[False, False]).head(3)
    eff_pool = plot_df[(plot_df["total_medals"] > 0) & (plot_df["total_athletes"] >= 5)]
    top_eff = eff_pool.sort_values(["medals_per_athlete", "total_medals"], ascending=[False, False]).head(2)
    cand_codes = list(dict.fromkeys(list(top_med["country_code"]) + list(top_eff["country_code"])))
    cand_df = plot_df[plot_df["country_code"].isin(cand_codes)].copy()

    x_span = max(float(plot_df["total_athletes"].max() - plot_df["total_athletes"].min()), 1.0)
    y_span = max(float(plot_df["total_medals"].max() - plot_df["total_medals"].min()), 1.0)
    placed_pts: list[tuple[float, float]] = []
    positions = ["top center", "bottom center", "middle left", "middle right"]
    lbl_x: list[int] = []
    lbl_y: list[int] = []
    lbl_txt: list[str] = []
    lbl_pos: list[str] = []

    for code in cand_codes:
        match = cand_df[cand_df["country_code"] == code]
        if match.empty:
            continue
        r = match.iloc[0]
        xv = float(r["total_athletes"])
        yv = float(r["total_medals"])
        if scale == "log":
            px, py = float(np.log10(max(xv, 1.0))), float(np.log10(max(yv, 1.0)))
            too_close = any(((px - ox) ** 2 + (py - oy) ** 2) ** 0.5 < 0.45 for ox, oy in placed_pts)
        else:
            px, py = xv / x_span, yv / y_span
            too_close = any(((px - ox) ** 2 + (py - oy) ** 2) ** 0.5 < 0.08 for ox, oy in placed_pts)
        if too_close:
            continue
        lbl_x.append(int(xv))
        lbl_y.append(int(yv))
        lbl_txt.append(str(code))
        lbl_pos.append(positions[len(placed_pts) % len(positions)])
        placed_pts.append((px, py))
        if len(placed_pts) >= 4:
            break

    if lbl_x:
        fig.add_trace(
            go.Scatter(
                x=lbl_x,
                y=lbl_y,
                mode="text",
                text=lbl_txt,
                textposition=lbl_pos,
                textfont=dict(size=8.2, color="#1E293B"),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig.update_layout(
        autosize=True,
        template="plotly_white",
        xaxis=dict(
            title=dict(text="Athletes", font=dict(size=8.6, color="#64748B"), standoff=4),
            type="log" if scale == "log" else "linear",
            gridcolor="#EEF2F6",
            zeroline=False,
            tickfont=dict(size=8.2, color="#64748B"),
        ),
        yaxis=dict(
            title=dict(text="Medals", font=dict(size=8.6, color="#64748B"), standoff=4),
            type="log" if scale == "log" else "linear",
            gridcolor="#EEF2F6",
            zeroline=False,
            tickfont=dict(size=8.2, color="#64748B"),
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.24,
            xanchor="center",
            x=0.5,
            font=dict(size=8.0, color="#475569"),
        ),
        height=height,
        margin=dict(l=38, r=14, t=8, b=52),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family=_FONT_FAMILY),
    )
    return fig


def plot_medal_hierarchy(
    filtered: dict[str, Any],
    mode: str = "treemap",
    height: int = 265,
) -> go.Figure:
    """Continent -> Country -> Sport medal hierarchy (Treemap or Sunburst)."""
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
    colors: list[str] = ["#F4F6F9"]
    customdata: list[str] = ["All Selection"]

    cont_totals = grouped.groupby("continent")["count"].sum().sort_values(ascending=False)
    for cont, cont_sum in cont_totals.items():
        cont_str = str(cont)
        c_id = f"cont::{cont_str}"
        base_color = CONTINENT_COLORS.get(cont_str, "#64748B")
        ids.append(c_id)
        labels.append(cont_str)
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
            colors.append(_hex_to_rgba(base_color, 0.78))
            customdata.append(f"{ctry_sum / max(cont_sum, 1) * 100.0:.1f}% of {cont_str}")

            sub_ctry = sub_cont[sub_cont["country"] == ctry].sort_values("count", ascending=False)
            for row in sub_ctry.itertuples(index=False):
                disc_str = str(row.discipline)
                disc_cnt = int(row.count)
                ids.append(f"sp::{cont_str}::{ctry_str}::{disc_str}")
                labels.append(disc_str)
                parents.append(n_id)
                values.append(disc_cnt)
                colors.append(_hex_to_rgba(base_color, 0.42))
                customdata.append(f"{disc_cnt / max(ctry_sum, 1) * 100.0:.1f}% of {ctry_str}")

    if mode == "sunburst":
        trace = go.Sunburst(
            ids=ids,
            labels=labels,
            parents=parents,
            values=values,
            branchvalues="total",
            maxdepth=3,
            marker=dict(colors=colors, line=dict(color="#FFFFFF", width=0.9)),
            insidetextorientation="radial",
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
            maxdepth=3,
            tiling=dict(packing="squarify"),
            textinfo="label+value",
            textfont=dict(size=9.5),
            marker=dict(colors=colors, line=dict(color="#FFFFFF", width=1.0)),
            customdata=customdata,
            hovertemplate="<b>%{label}</b><br>%{value:,} medals · %{customdata}<extra></extra>",
        )

    fig = go.Figure(data=[trace])
    fig.update_layout(
        autosize=True,
        template="plotly_white",
        height=height,
        margin=dict(l=4, r=4, t=4, b=4),
        paper_bgcolor="#FFFFFF",
        font=dict(family=_FONT_FAMILY),
    )
    return fig


def plot_continental_or_compare_or_migration(
    filtered: dict[str, Any],
    mode: str = "continents",
    height: int = 265,
) -> go.Figure:
    """Switchable bottom-right visual: Continental G/S/B, NOC Compare, or Talent Flow."""
    mode = mode if mode in ("continents", "noc_compare", "migration") else "continents"

    if mode == "migration":
        ath = filtered["athletes"]
        if ath.empty:
            return _empty_figure(
                "Athlete Talent Migration",
                height=height,
                message="No cross-border birth flows in selection",
            )
        mask = (
            ath["is_migrant_birth"].fillna(False).astype(bool)
            & ath["birth_country"].notna()
            & ath["country"].notna()
        )
        mig = ath[mask].copy()
        if mig.empty:
            return _empty_figure(
                "Athlete Talent Migration",
                height=height,
                message="No cross-border birth flows in selection",
            )

        flows = (
            mig.assign(_is_med=mig["is_medallist"].fillna(False).astype(bool))
            .groupby(["birth_country", "country", "continent"], as_index=False)
            .agg(count=("code", "size"), medallists=("_is_med", "sum"))
            .sort_values(["count", "medallists"], ascending=[False, False])
            .head(12)
        )

        # Strictly disjoint source & target node namespaces prevent Sankey cycles
        origins = sorted(flows["birth_country"].astype(str).unique().tolist())
        dests = sorted(flows["country"].astype(str).unique().tolist())
        n_orig = len(origins)
        orig_idx = {name: i for i, name in enumerate(origins)}
        dest_idx = {name: n_orig + i for i, name in enumerate(dests)}

        dest_cont = (
            flows.drop_duplicates("country")
            .set_index("country")["continent"]
            .to_dict()
        )
        node_labels = origins + dests
        node_colors = ["#475569"] * n_orig + [
            CONTINENT_COLORS.get(str(dest_cont.get(d, "")), "#0F5C6E") for d in dests
        ]
        sources = [orig_idx[str(r.birth_country)] for r in flows.itertuples(index=False)]
        targets = [dest_idx[str(r.country)] for r in flows.itertuples(index=False)]
        vals = [int(r.count) for r in flows.itertuples(index=False)]
        med_counts = [int(r.medallists) for r in flows.itertuples(index=False)]

        fig = go.Figure(
            data=[
                go.Sankey(
                    arrangement="snap",
                    node=dict(
                        pad=10,
                        thickness=12,
                        line=dict(color="#FFFFFF", width=0.6),
                        label=node_labels,
                        color=node_colors,
                    ),
                    link=dict(
                        source=sources,
                        target=targets,
                        value=vals,
                        color="rgba(15, 92, 110, 0.25)",
                        customdata=med_counts,
                        hovertemplate=(
                            "%{source.label} → %{target.label}<br>"
                            "%{value:,} athletes (%{customdata:,} medallists)"
                            "<extra></extra>"
                        ),
                    ),
                )
            ]
        )
        fig.update_layout(
            autosize=True,
            template="plotly_white",
            height=height,
            margin=dict(l=8, r=8, t=6, b=8),
            paper_bgcolor="#FFFFFF",
            font=dict(family=_FONT_FAMILY, size=8.8),
        )
        return fig

    cty = filtered["countries_summary"]
    if cty.empty:
        title = "Continental Standings (G / S / B)" if mode == "continents" else "NOC Head-to-Head Profile"
        return _empty_figure(title, height=height)

    if mode == "noc_compare":
        sel_countries = filtered["active_filters"].get("countries", [])
        if 2 <= len(sel_countries) <= 6:
            comp = cty[cty["country_code"].isin(sel_countries)].sort_values(
                ["total_medals", "gold", "total_athletes"], ascending=[False, False, False]
            )
            title = f"NOC Head-to-Head — Selected ({len(comp)})"
        else:
            comp = cty.sort_values(
                ["total_medals", "gold", "total_athletes"], ascending=[False, False, False]
            ).head(5)
            title = f"NOC Head-to-Head — Top {len(comp)} Profile (%)"

        if comp.empty:
            return _empty_figure("NOC Head-to-Head Profile", height=height)

        total_sports = max(len(filtered["active_disciplines"]), int(comp["num_sports"].max()), 1)
        categories = ["Gold Share %", "ROI (M/100A)", "Female %", "Sport Breadth %"]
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
                f"{int(row.gold)}/{t_med} gold",
                f"{roi_raw:.1f} M/100A ({t_med}M / {t_ath}A)",
                f"{int(row.female_athletes)}/{t_ath} female",
                f"{int(row.num_sports)}/{total_sports} sports",
            ]
            fig.add_trace(
                go.Bar(
                    name=str(row.country_code),
                    x=categories,
                    y=y_vals,
                    marker=dict(
                        color=palette[idx % len(palette)],
                        line=dict(color="#FFFFFF", width=0.5),
                    ),
                    customdata=details,
                    hovertemplate=(
                        f"<b>{row.country} ({row.country_code})</b><br>"
                        "%{x}: %{y:.1f}%<br>%{customdata}<extra></extra>"
                    ),
                )
            )

        fig.update_layout(
            autosize=True,
            barmode="group",
            bargap=0.2,
            bargroupgap=0.06,
            template="plotly_white",
            xaxis=dict(showgrid=False, tickfont=dict(size=8.6, color="#1E293B")),
            yaxis=dict(
                range=[0, 108],
                ticksuffix="%",
                gridcolor="#EEF2F6",
                zeroline=False,
                tickfont=dict(size=8.3, color="#64748B"),
            ),
            legend=dict(
                orientation="h",
                yanchor="top",
                y=-0.20,
                xanchor="center",
                x=0.5,
                font=dict(size=8.0, color="#475569"),
            ),
            height=height,
            margin=dict(l=34, r=10, t=8, b=34),
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            font=dict(family=_FONT_FAMILY),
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
    for medal_label, col in (
        ("Gold Medal", "gold"),
        ("Silver Medal", "silver"),
        ("Bronze Medal", "bronze"),
    ):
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
                    "Athletes: %{customdata[2]:,} · ROI: %{customdata[3]:.1f}/100 ath"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        autosize=True,
        barmode="group",
        bargap=0.22,
        bargroupgap=0.06,
        template="plotly_white",
        xaxis=dict(showgrid=False, tickfont=dict(size=8.5, color="#1E293B")),
        yaxis=dict(
            gridcolor="#EEF2F6",
            zeroline=False,
            tickfont=dict(size=8.3, color="#64748B"),
        ),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="center",
            x=0.5,
            font=dict(size=8.2, color="#475569"),
        ),
        height=height,
        margin=dict(l=30, r=10, t=8, b=34),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family=_FONT_FAMILY),
    )
    return fig
