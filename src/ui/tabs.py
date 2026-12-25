"""Modular Power BI–style left rail, full-width slicers, and Bento Overview page."""

from typing import Any, Callable

import gradio as gr
import plotly.graph_objects as go

from src.analytics.filters import (
    apply_global_filters,
    format_filter_badge,
    load_datasets,
)
from src.analytics.overview import (
    compute_overview_kpis,
    plot_delegation_efficiency,
    plot_medal_distribution_donut,
    plot_top_countries_medals,
    plot_top_sports_medals,
    render_kpi_cards_html,
)
from src.ui.theme import (
    build_page_header_html,
    build_sidebar_brand_html,
    build_sidebar_footer_html,
)

# Single source of truth for the left vertical navbar (2 sections, 6 pages)
NAV_PAGES: list[dict[str, Any]] = [
    {
        "id": "analytics_overview",
        "section": "Analytics",
        "label": "Executive Overview",
        "title": "Executive Overview",
        "show_filters": True,
        "status_note": "Live",
        "bullets": [],
    },
    {
        "id": "analytics_geography",
        "section": "Analytics",
        "label": "Global & Continental",
        "title": "Global & Continental",
        "show_filters": True,
        "status_note": "Step 2 — src/analytics/geography.py",
        "bullets": [
            "Interactive World Choropleth (204 ISO-3 countries mapped)",
            "Continent → Country → Sport medal hierarchy sunburst / treemap",
            "Side-by-side comparison &amp; Athlete Talent Migration flow",
        ],
    },
    {
        "id": "analytics_athletes",
        "section": "Analytics",
        "label": "Athletes & Profiles",
        "title": "Athletes & Profiles",
        "show_filters": True,
        "status_note": "Step 2 — src/analytics/athletes.py",
        "bullets": [
            "Searchable Athlete Profile Card (NOC, age, height, coach, disciplines, medals)",
            "Age &amp; height distributions by sport (violin / box plots)",
            "Gender parity &amp; sport-relative extreme flags",
        ],
    },
    {
        "id": "analytics_schedule",
        "section": "Analytics",
        "label": "Arena & Schedule",
        "title": "Arena & Schedule",
        "show_filters": True,
        "status_note": "Step 2 — src/analytics/schedule.py",
        "bullets": [
            "Interactive schedule timeline / Gantt charts",
            "All 35 geocoded Paris, France &amp; Tahiti venues map",
            "73-stage Olympic Torch Relay route replay",
        ],
    },
    {
        "id": "ml_predictor",
        "section": "Machine Learning",
        "label": "AI Predictor & SHAP",
        "title": "AI Predictor & SHAP",
        "show_filters": False,
        "status_note": "Steps 3 & 4 — src/ml/*",
        "bullets": [
            "Calibrated prediction model loaded from W&amp;B Model Registry",
            "Per-prediction SHAP breakdown &amp; What-If simulator",
            "User feedback buttons logged directly to W&amp;B",
        ],
    },
    {
        "id": "ml_monitoring",
        "section": "Machine Learning",
        "label": "W&B MLOps & Monitor",
        "title": "W&B MLOps & Monitor",
        "show_filters": False,
        "status_note": "Steps 3 & 4 — src/mlops/monitoring.py",
        "bullets": [
            "Dataset → Run → Model Registry lineage links",
            "Live Gradio inference logs, latency &amp; error monitoring",
            "Input distribution drift checks vs. training data",
        ],
    },
]

NAV_PAGES_BY_ID: dict[str, dict[str, Any]] = {p["id"]: p for p in NAV_PAGES}
DEFAULT_PAGE_ID = "analytics_overview"


def build_vertical_navbar() -> dict[str, gr.Button]:
    """Always-visible flat left rail with Analytics & Machine Learning sections."""
    gr.HTML(value=build_sidebar_brand_html())
    buttons: dict[str, gr.Button] = {}

    gr.HTML(value='<div class="nav-section-label">Analytics</div>')
    for page in NAV_PAGES:
        if page["section"] != "Analytics":
            continue
        buttons[page["id"]] = gr.Button(
            page["label"],
            variant="primary" if page["id"] == DEFAULT_PAGE_ID else "secondary",
            size="sm",
        )

    gr.HTML(
        value='<div class="nav-section-label nav-section-divider">Machine Learning</div>'
    )
    for page in NAV_PAGES:
        if page["section"] != "Machine Learning":
            continue
        buttons[page["id"]] = gr.Button(
            page["label"],
            variant="secondary",
            size="sm",
        )

    with gr.Column(elem_classes=["nav-guide-wrap"]):
        gr.HTML(value=build_sidebar_footer_html())
    return buttons


def make_page_switch_fn(target_page_id: str) -> Callable[[], tuple[Any, ...]]:
    """Create callback switching flush-top title, slicer row visibility, page, and nav state."""
    if target_page_id not in NAV_PAGES_BY_ID:
        raise KeyError(f"Unknown navigation page id: {target_page_id}")
    target = NAV_PAGES_BY_ID[target_page_id]

    def _switch() -> tuple[Any, ...]:
        scope = "All Paris 2024" if target["show_filters"] else ""
        header_html = build_page_header_html(target["title"], scope)
        filter_vis = gr.update(visible=bool(target["show_filters"]))
        reset_vis = gr.update(visible=bool(target["show_filters"]))
        page_updates = [
            gr.update(visible=(p["id"] == target_page_id)) for p in NAV_PAGES
        ]
        btn_updates = [
            gr.update(variant=("primary" if p["id"] == target_page_id else "secondary"))
            for p in NAV_PAGES
        ]
        return (header_html, filter_vis, reset_vis, *page_updates, *btn_updates)

    return _switch


def build_overview_update(
    countries: list[str] | None,
    sports: list[str] | None,
    event_formats: list[str] | None,
    age_groups: list[str] | None,
    genders: list[str] | None,
    medal_types: list[str] | None,
    sort_by: str,
    donut_mode: str,
) -> tuple[str, str, go.Figure, go.Figure, go.Figure, go.Figure]:
    """Recompute scope pill, 5 KPI cards, and 4 high-value Overview Bento charts."""
    datasets = load_datasets()
    filtered = apply_global_filters(
        datasets,
        countries=countries or [],
        sports=sports or [],
        event_formats=event_formats or [],
        age_groups=age_groups or [],
        genders=genders or [],
        medal_types=[] if medal_types is None else medal_types,
    )
    scope_label = format_filter_badge(filtered["active_filters"])
    header_html = build_page_header_html("Executive Overview", scope_label)
    kpi_html = render_kpi_cards_html(compute_overview_kpis(filtered))
    top_bar_fig = plot_top_countries_medals(
        filtered, top_n=10, sort_by=sort_by or "olympic"
    )
    efficiency_fig = plot_delegation_efficiency(filtered)
    donut_fig = plot_medal_distribution_donut(filtered, mode=donut_mode or "tier")
    top_sports_fig = plot_top_sports_medals(filtered, top_n=12)
    return header_html, kpi_html, top_bar_fig, efficiency_fig, donut_fig, top_sports_fig


def build_slicers_bar(filter_options: dict[str, Any]) -> dict[str, Any]:
    """Compact full-width 6-slicer row sitting directly below the flush-top title."""
    medal_choices = [
        ("G", "Gold Medal"),
        ("S", "Silver Medal"),
        ("B", "Bronze Medal"),
    ]
    with gr.Row(elem_classes=["slicers-row"]):
        countries = gr.Dropdown(
            choices=filter_options["countries"],
            value=[],
            multiselect=True,
            label="Country (NOC)",
            container=True,
            elem_classes=["slicer-dd"],
            scale=2,
            min_width=130,
        )
        sports = gr.Dropdown(
            choices=filter_options["sports"],
            value=[],
            multiselect=True,
            label="Sport",
            container=True,
            elem_classes=["slicer-dd"],
            scale=2,
            min_width=120,
        )
        event_formats = gr.Dropdown(
            choices=filter_options["event_formats"],
            value=[],
            multiselect=True,
            label="Event Format",
            container=True,
            elem_classes=["slicer-dd"],
            scale=2,
            min_width=120,
        )
        age_groups = gr.Dropdown(
            choices=filter_options["age_groups"],
            value=[],
            multiselect=True,
            label="Age Group",
            container=True,
            elem_classes=["slicer-dd"],
            scale=1,
            min_width=105,
        )
        genders = gr.Dropdown(
            choices=filter_options["genders"],
            value=[],
            multiselect=True,
            label="Gender",
            container=True,
            elem_classes=["slicer-dd"],
            scale=1,
            min_width=105,
        )
        medal_types = gr.CheckboxGroup(
            choices=medal_choices,
            value=list(filter_options["medal_types"]),
            label="Medal Type",
            container=True,
            elem_classes=["medal-slicer"],
            scale=0,
            min_width=140,
        )
    return {
        "countries": countries,
        "sports": sports,
        "event_formats": event_formats,
        "age_groups": age_groups,
        "genders": genders,
        "medal_types": medal_types,
    }


def build_overview_tab(initial_filtered: dict[str, Any]) -> dict[str, Any]:
    """Asymmetric 4-chart Bento grid + 5 compact KPI cards (zero scroll, zero overlap)."""
    kpi_html = gr.HTML(
        value=render_kpi_cards_html(compute_overview_kpis(initial_filtered)),
        elem_classes=["kpi-row-wrap"],
    )

    # Row 1: Top 10 Medal Standings (45%) + Delegation Efficiency Quadrant (55%)
    with gr.Row(elem_classes=["viz-grid-row"]):
        with gr.Column(scale=5, elem_classes=["viz-card"]):
            sort_by = gr.Radio(
                choices=[("Gold-First", "olympic"), ("Total", "total")],
                value="olympic",
                show_label=False,
                container=False,
                elem_classes=["inline-sort-toggle"],
            )
            top_bar_plot = gr.Plot(
                value=plot_top_countries_medals(
                    initial_filtered, top_n=10, sort_by="olympic"
                ),
                show_label=False,
                container=False,
            )
        with gr.Column(scale=6, elem_classes=["viz-card"]):
            efficiency_plot = gr.Plot(
                value=plot_delegation_efficiency(initial_filtered),
                show_label=False,
                container=False,
            )

    # Row 2: Medal Distribution Donut (33%) + Top 12 Sports by Medals & Gender (67%)
    with gr.Row(elem_classes=["viz-grid-row"]):
        with gr.Column(scale=4, elem_classes=["viz-card"]):
            donut_mode = gr.Radio(
                choices=[("Tier", "tier"), ("Continent", "continent")],
                value="tier",
                show_label=False,
                container=False,
                elem_classes=["inline-sort-toggle"],
            )
            donut_plot = gr.Plot(
                value=plot_medal_distribution_donut(initial_filtered, mode="tier"),
                show_label=False,
                container=False,
            )
        with gr.Column(scale=8, elem_classes=["viz-card"]):
            top_sports_plot = gr.Plot(
                value=plot_top_sports_medals(initial_filtered, top_n=12),
                show_label=False,
                container=False,
            )

    return {
        "kpi_html": kpi_html,
        "sort_by": sort_by,
        "donut_mode": donut_mode,
        "top_bar_plot": top_bar_plot,
        "efficiency_plot": efficiency_plot,
        "donut_plot": donut_plot,
        "top_sports_plot": top_sports_plot,
    }


def build_placeholder_page(page_id: str) -> None:
    """Clean executive placeholder card for upcoming Analytics & ML pages."""
    page = NAV_PAGES_BY_ID[page_id]
    bullets_html = "".join(
        f"<li style='margin:6px 0;'>{item}</li>" for item in page["bullets"]
    )
    gr.HTML(
        f"""
        <div class="placeholder-card">
            <h3 style="margin:0 0 6px 0; color:#0F172A; font-size:17px;">
                Planned: {page['title']}
            </h3>
            <p style="margin:0 0 12px 0; color:#64748B; font-size:12px;">
                {page['status_note']}
            </p>
            <ul style="display:inline-block; text-align:left; margin:0; padding-left:18px; color:#334155; font-size:12.5px;">
                {bullets_html}
            </ul>
        </div>
        """
    )
