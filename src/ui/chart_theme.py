"""Unified editorial Plotly & Matplotlib chart theme for Olympic Monitor."""

from typing import Any

import plotly.graph_objects as go
import plotly.io as pio

PLOTLY_FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
EDITORIAL_TEMPLATE_NAME = "olympic_editorial"

EDITORIAL_HOVERLABEL: dict[str, Any] = dict(
    bgcolor="#0F172A",
    bordercolor="#1E293B",
    font=dict(family=PLOTLY_FONT_FAMILY, size=12, color="#F8FAFC"),
    align="left",
)

EDITORIAL_LEGEND_TOP: dict[str, Any] = dict(
    orientation="h",
    yanchor="bottom",
    y=1.03,
    xanchor="right",
    x=1.0,
    bgcolor="rgba(0,0,0,0)",
    font=dict(family=PLOTLY_FONT_FAMILY, size=11, color="#475569"),
    traceorder="normal",
)

_LOG_CANDIDATE_TICKS: list[tuple[int, str]] = [
    (1, "1"),
    (2, "2"),
    (5, "5"),
    (10, "10"),
    (20, "20"),
    (50, "50"),
    (100, "100"),
    (200, "200"),
    (500, "500"),
    (1000, "1,000"),
    (2000, "2,000"),
]


def clean_log_axis(
    max_val: float,
    min_val: float = 1.0,
    title: str = "",
) -> dict[str, Any]:
    """Build clean log-scale axis config with human ticks (never repeated '2, 5')."""
    lo = max(float(min_val), 1.0)
    hi = max(float(max_val), lo * 2.0)
    tickvals: list[int] = []
    ticktext: list[str] = []
    for tv, lbl in _LOG_CANDIDATE_TICKS:
        if lo * 0.6 <= tv <= hi * 1.45:
            tickvals.append(tv)
            ticktext.append(lbl)
    if len(tickvals) < 2:
        tickvals = [1, 10, 100]
        ticktext = ["1", "10", "100"]

    axis_cfg: dict[str, Any] = dict(
        type="log",
        tickmode="array",
        tickvals=tickvals,
        ticktext=ticktext,
        gridcolor="#EDF2F7",
        linecolor="#E2E8F0",
        zeroline=False,
        tickfont=dict(family=PLOTLY_FONT_FAMILY, size=10.5, color="#64748B"),
        automargin=True,
    )
    if title:
        axis_cfg["title"] = dict(
            text=title,
            font=dict(family=PLOTLY_FONT_FAMILY, size=11, color="#475569"),
            standoff=8,
        )
    return axis_cfg


def register_editorial_plotly_template() -> str:
    """Build and register the transparent editorial Plotly template."""
    template = go.layout.Template(
        layout=go.Layout(
            font=dict(family=PLOTLY_FONT_FAMILY, size=11.5, color="#0F172A"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            hovermode="closest",
            colorway=[
                "#0F766E",
                "#334155",
                "#D97706",
                "#0284C7",
                "#B91C1C",
                "#64748B",
                "#9A3412",
                "#94A3B8",
            ],
            barcornerradius=3,
            hoverlabel=EDITORIAL_HOVERLABEL,
            xaxis=dict(
                gridcolor="#EDF2F7",
                linecolor="#E2E8F0",
                zeroline=False,
                tickfont=dict(size=10.5, color="#64748B"),
                title_font=dict(size=11, color="#475569"),
            ),
            yaxis=dict(
                gridcolor="#EDF2F7",
                linecolor="#E2E8F0",
                zeroline=False,
                tickfont=dict(size=10.5, color="#0F172A"),
                title_font=dict(size=11, color="#475569"),
            ),
            legend=dict(
                bgcolor="rgba(0,0,0,0)",
                borderwidth=0,
                font=dict(size=10.5, color="#475569"),
            ),
        )
    )
    pio.templates[EDITORIAL_TEMPLATE_NAME] = template
    return EDITORIAL_TEMPLATE_NAME


def apply_editorial_layout(
    fig: go.Figure,
    *,
    height: int | None = None,
    margin: dict[str, int] | None = None,
    show_top_legend: bool = False,
    **extra: Any,
) -> go.Figure:
    """Apply consistent transparent editorial layout tokens to any Plotly figure."""
    default_margin = dict(l=14, r=18, t=36 if show_top_legend else 14, b=30)
    font_cfg = dict(family=PLOTLY_FONT_FAMILY, color="#0F172A")
    if "font" in extra and isinstance(extra["font"], dict):
        font_cfg.update(extra.pop("font"))

    layout_kwargs: dict[str, Any] = dict(
        template=EDITORIAL_TEMPLATE_NAME,
        autosize=True,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="closest",
        hoverlabel=EDITORIAL_HOVERLABEL,
        font=font_cfg,
        height=height,
        margin=margin if margin is not None else default_margin,
    )

    if show_top_legend and "legend" not in extra:
        layout_kwargs["legend"] = dict(EDITORIAL_LEGEND_TOP)
    elif "legend" in extra and isinstance(extra["legend"], dict) and show_top_legend:
        merged_legend = dict(EDITORIAL_LEGEND_TOP)
        merged_legend.update(extra.pop("legend"))
        layout_kwargs["legend"] = merged_legend

    layout_kwargs.update(extra)
    fig.update_layout(**layout_kwargs)
    return fig


def make_empty_figure(
    headline: str,
    height: int | None = 280,
    message: str = "No data matches current filters",
) -> go.Figure:
    """Create a transparent editorial empty-state figure with centered copy."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font=dict(family=PLOTLY_FONT_FAMILY, size=12, color="#64748B"),
    )
    apply_editorial_layout(
        fig,
        height=height,
        margin=dict(l=12, r=12, t=12, b=12),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
    )
    fig.layout.meta = {"headline": headline}
    return fig


def configure_matplotlib_theme() -> None:
    """Configure Matplotlib rcParams to match the light editorial palette."""
    try:
        import matplotlib as mpl
    except ImportError:
        return

    mpl.rcParams.update(
        {
            "figure.facecolor": "none",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#E2E8F0",
            "axes.grid": True,
            "grid.color": "#EDF2F7",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.family": "sans-serif",
            "font.sans-serif": ["Inter", "Segoe UI", "DejaVu Sans"],
            "text.color": "#0F172A",
            "axes.labelcolor": "#475569",
            "xtick.color": "#64748B",
            "ytick.color": "#64748B",
        }
    )


register_editorial_plotly_template()
