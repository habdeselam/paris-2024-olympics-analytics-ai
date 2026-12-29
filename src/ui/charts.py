"""Shared chart helpers and consumer-friendly visualization builders."""

from typing import Any

import plotly.graph_objects as go

from src.ui.chart_theme import (
    EDITORIAL_HOVERLABEL,
    EDITORIAL_LEGEND_TOP,
    EDITORIAL_TEMPLATE_NAME,
    PLOTLY_FONT_FAMILY,
    apply_editorial_layout,
    clean_log_axis,
    configure_matplotlib_theme,
    make_empty_figure,
)

HUMAN_LEVER_LABELS: dict[str, str] = {
    "+15 Athletes": "Sending 15 more athletes",
    "+3 Teams": "Adding 3 more team entries",
    "+5 Coaches": "Adding 5 more coaches",
    "+4 Sports": "Competing in 4 more sports",
    "+5 Officials": "Adding 5 technical officials",
    "+10% Multi-Ev": "More multi-event athletes (+10%)",
    "Host Boost": "Competing as host nation",
}


def humanize_lever_label(raw_label: str) -> str:
    """Convert internal delegation sensitivity lever names to clear English."""
    return HUMAN_LEVER_LABELS.get(str(raw_label), str(raw_label))


def format_human_sensitivity_chart(
    sim_result: dict[str, Any],
    *,
    top_positive: int = 3,
    top_negative: int = 2,
    height: int = 250,
) -> go.Figure:
    """Build plain-English 'What Helps / What Hurts' bar chart for Simple Predict."""
    sens = sim_result.get("sensitivities", [])
    if not sens:
        return make_empty_figure("What Helps & What Hurts", height=height)

    positives = sorted(
        [s for s in sens if float(s["delta_medals"]) >= 0],
        key=lambda d: float(d["delta_medals"]),
        reverse=True,
    )[:top_positive]
    negatives = sorted(
        [s for s in sens if float(s["delta_medals"]) < 0],
        key=lambda d: float(d["delta_medals"]),
    )[:top_negative]

    chosen = sorted(positives + negatives, key=lambda d: float(d["delta_medals"]))
    if not chosen:
        chosen = sorted(sens, key=lambda d: float(d["delta_medals"]))[-3:]

    labels = [humanize_lever_label(s["lever"]) for s in chosen]
    vals = [round(float(s["delta_medals"]), 2) for s in chosen]
    colors = ["#0F766E" if v >= 0 else "#B91C1C" for v in vals]
    texts = [
        f"+{v:.2f} medals" if v > 0 else (f"−{abs(v):.2f} medals" if v < 0 else "0.00 medals")
        for v in vals
    ]

    span = max(max(abs(v) for v in vals), 0.25)
    min_v = min(min(vals), 0.0)
    max_v = max(max(vals), 0.0)
    pad_l = span * 0.42 if min_v < 0 else span * 0.08
    pad_r = span * 0.48 if max_v > 0 else span * 0.12

    fig = go.Figure(
        go.Bar(
            y=labels,
            x=vals,
            orientation="h",
            marker=dict(color=colors, line=dict(color="#FFFFFF", width=0.6)),
            text=texts,
            textposition="outside",
            cliponaxis=False,
            textfont=dict(family=PLOTLY_FONT_FAMILY, size=11.5, color="#0F172A"),
            hovertemplate="<b>%{y}</b><br>Estimated impact: %{text}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1.2, line_color="#94A3B8")
    apply_editorial_layout(
        fig,
        height=height,
        margin=dict(l=10, r=28, t=12, b=34),
        xaxis=dict(
            title=dict(
                text="Change in expected medals (negative = slight drag · positive = gain)",
                font=dict(size=10.5, color="#64748B"),
                standoff=8,
            ),
            range=[min_v - pad_l, max_v + pad_r],
            gridcolor="#EDF2F7",
            zeroline=False,
            tickfont=dict(size=10.5, color="#64748B"),
        ),
        yaxis=dict(
            showgrid=False,
            categoryorder="array",
            categoryarray=labels,
            tickfont=dict(size=11.5, color="#0F172A"),
            automargin=True,
        ),
    )
    return fig


__all__ = [
    "EDITORIAL_HOVERLABEL",
    "EDITORIAL_LEGEND_TOP",
    "EDITORIAL_TEMPLATE_NAME",
    "HUMAN_LEVER_LABELS",
    "PLOTLY_FONT_FAMILY",
    "apply_editorial_layout",
    "clean_log_axis",
    "configure_matplotlib_theme",
    "format_human_sensitivity_chart",
    "humanize_lever_label",
    "make_empty_figure",
]
