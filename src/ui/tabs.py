"""Modular Power BI–style left rail, full-width slicers, and Bento Overview page."""

from typing import Any, Callable

import gradio as gr
import plotly.graph_objects as go

from src.analytics.filters import (
    apply_global_filters,
    format_filter_badge,
    load_datasets,
)
from src.analytics.geography import (
    compute_geography_kpis,
    plot_continental_or_compare_or_migration,
    plot_delegation_roi_scatter,
    plot_medal_hierarchy,
    plot_world_choropleth,
)
from src.analytics.overview import (
    compute_overview_kpis,
    plot_daily_medals_or_format,
    plot_medal_distribution_donut,
    plot_top_countries_medals,
    render_kpi_cards_html,
    render_top_stars_table_html,
)
from src.ui.theme import (
    build_page_header_html,
    build_sidebar_brand_html,
    build_sidebar_footer_html,
)

# Single source of truth for the left vertical navbar (2 sections, 7 pages)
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
        "label": "Global & Delegation ROI",
        "title": "Global & Delegation ROI",
        "show_filters": True,
        "status_note": "Live",
        "bullets": [],
    },
    {
        "id": "analytics_athletes",
        "section": "Analytics",
        "label": "Athletes, Parity & Profiles",
        "title": "Athletes, Parity & Profiles",
        "show_filters": True,
        "status_note": "Step 2 — src/analytics/athletes.py",
        "bullets": [
            "Searchable Athlete Profile Card (bio, coach, events, z-score badges; zero NaN clutter)",
            "Medallist vs. non-medallist drivers bridging directly into Step 3 ML",
            "Age &amp; height distributions by sport with extreme-outlier flags",
            "True gender parity across Athletes, Coaches &amp; Technical Officials",
        ],
    },
    {
        "id": "analytics_sports",
        "section": "Analytics",
        "label": "Sports, Teams & Results",
        "title": "Sports, Teams & Results",
        "show_filters": True,
        "status_note": "Step 2 — src/analytics/sports.py",
        "bullets": [
            "Sport dominance &amp; concentration (Top-3 NOC share per sport)",
            "Team vs. Individual ecosystem (roster size &amp; medal share)",
            "Disruptions &amp; outcomes (DNF/DSQ/DNS IRM rates &amp; qualification marks)",
            "Interactive event stage results drill-down (21,316 rows)",
        ],
    },
    {
        "id": "analytics_schedule",
        "section": "Analytics",
        "label": "Venues & Schedule Ops",
        "title": "Venues & Schedule Ops",
        "show_filters": True,
        "status_note": "Step 2 — src/analytics/schedule.py",
        "bullets": [
            "All 35 geocoded venues map (Paris / Regional France / Tahiti toggle)",
            "Competition schedule timeline / Gantt charts with medal sessions highlighted",
            "Venue load &amp; daily peak heatmap plus cancelled-session audit",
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


def render_overview_outputs(
    filtered: dict[str, Any],
    sort_by: str = "olympic",
    top_right_mode: str = "daily",
    donut_mode: str = "tier",
) -> tuple[str, go.Figure, go.Figure, go.Figure, str]:
    """Render the 5 reactive outputs for Tab 1 Executive Overview."""
    kpi_html = render_kpi_cards_html(compute_overview_kpis(filtered))
    top_bar_fig = plot_top_countries_medals(
        filtered, top_n=10, sort_by=sort_by or "olympic", height=414
    )
    top_right_fig = plot_daily_medals_or_format(
        filtered, mode=top_right_mode or "daily", height=198
    )
    donut_fig = plot_medal_distribution_donut(
        filtered, mode=donut_mode or "tier", height=198
    )
    stars_html = render_top_stars_table_html(filtered, top_n=6)
    return kpi_html, top_bar_fig, top_right_fig, donut_fig, stars_html


def render_geography_outputs(
    filtered: dict[str, Any],
    map_metric: str = "medals",
    roi_scale: str = "log",
    hier_mode: str = "treemap",
    compare_mode: str = "continents",
) -> tuple[str, go.Figure, go.Figure, go.Figure, go.Figure]:
    """Render the 5 reactive outputs for Tab 2 Global & Delegation ROI."""
    kpi_html = render_kpi_cards_html(compute_geography_kpis(filtered))
    map_fig = plot_world_choropleth(
        filtered, metric=map_metric or "medals", height=218
    )
    roi_fig = plot_delegation_roi_scatter(
        filtered, scale=roi_scale or "log", height=218
    )
    hier_fig = plot_medal_hierarchy(
        filtered, mode=hier_mode or "treemap", height=196
    )
    compare_fig = plot_continental_or_compare_or_migration(
        filtered, mode=compare_mode or "continents", height=196
    )
    return kpi_html, map_fig, roi_fig, hier_fig, compare_fig


def _apply_filters_from_inputs(
    countries: list[str] | None,
    sports: list[str] | None,
    event_formats: list[str] | None,
    age_groups: list[str] | None,
    genders: list[str] | None,
    medal_types: list[str] | None,
) -> dict[str, Any]:
    datasets = load_datasets()
    return apply_global_filters(
        datasets,
        countries=countries or [],
        sports=sports or [],
        event_formats=event_formats or [],
        age_groups=age_groups or [],
        genders=genders or [],
        medal_types=[] if medal_types is None else medal_types,
    )


def make_page_switch_fn(target_page_id: str) -> Callable[..., tuple[Any, ...]]:
    """Create callback switching active page, header scope pill, slicers, nav state, and active tab charts."""
    if target_page_id not in NAV_PAGES_BY_ID:
        raise KeyError(f"Unknown navigation page id: {target_page_id}")
    target = NAV_PAGES_BY_ID[target_page_id]

    def _switch(
        countries: list[str] | None,
        sports: list[str] | None,
        event_formats: list[str] | None,
        age_groups: list[str] | None,
        genders: list[str] | None,
        medal_types: list[str] | None,
        sort_by: str,
        top_right_mode: str,
        donut_mode: str,
        map_metric: str,
        roi_scale: str,
        hier_mode: str,
        compare_mode: str,
    ) -> tuple[Any, ...]:
        if target["show_filters"]:
            filtered = _apply_filters_from_inputs(
                countries, sports, event_formats, age_groups, genders, medal_types
            )
            scope = format_filter_badge(filtered["active_filters"])
        else:
            filtered = None
            scope = ""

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

        if target_page_id == "analytics_overview" and filtered is not None:
            ov_updates: tuple[Any, ...] = render_overview_outputs(
                filtered, sort_by, top_right_mode, donut_mode
            )
            geo_updates: tuple[Any, ...] = tuple(gr.skip() for _ in range(5))
        elif target_page_id == "analytics_geography" and filtered is not None:
            ov_updates = tuple(gr.skip() for _ in range(5))
            geo_updates = render_geography_outputs(
                filtered, map_metric, roi_scale, hier_mode, compare_mode
            )
        else:
            ov_updates = tuple(gr.skip() for _ in range(5))
            geo_updates = tuple(gr.skip() for _ in range(5))

        return (
            target_page_id,
            header_html,
            filter_vis,
            reset_vis,
            *page_updates,
            *btn_updates,
            *ov_updates,
            *geo_updates,
        )

    return _switch


def build_overview_update(
    countries: list[str] | None,
    sports: list[str] | None,
    event_formats: list[str] | None,
    age_groups: list[str] | None,
    genders: list[str] | None,
    medal_types: list[str] | None,
    sort_by: str,
    top_right_mode: str,
    donut_mode: str,
) -> tuple[str, str, go.Figure, go.Figure, go.Figure, str]:
    """Recompute scope pill, 5 KPI cards, and Layout A 3-panel hero visuals."""
    filtered = _apply_filters_from_inputs(
        countries, sports, event_formats, age_groups, genders, medal_types
    )
    scope_label = format_filter_badge(filtered["active_filters"])
    header_html = build_page_header_html("Executive Overview", scope_label)
    ov_outputs = render_overview_outputs(filtered, sort_by, top_right_mode, donut_mode)
    return (header_html, *ov_outputs)


def build_overview_local_update(
    countries: list[str] | None,
    sports: list[str] | None,
    event_formats: list[str] | None,
    age_groups: list[str] | None,
    genders: list[str] | None,
    medal_types: list[str] | None,
    sort_by: str,
    top_right_mode: str,
    donut_mode: str,
) -> tuple[str, go.Figure, go.Figure, go.Figure, str]:
    """Refresh only Tab 1 visuals when an inline Tab 1 chart toggle changes."""
    filtered = _apply_filters_from_inputs(
        countries, sports, event_formats, age_groups, genders, medal_types
    )
    return render_overview_outputs(filtered, sort_by, top_right_mode, donut_mode)


def build_geography_update(
    countries: list[str] | None,
    sports: list[str] | None,
    event_formats: list[str] | None,
    age_groups: list[str] | None,
    genders: list[str] | None,
    medal_types: list[str] | None,
    map_metric: str,
    roi_scale: str,
    hier_mode: str,
    compare_mode: str,
) -> tuple[str, str, go.Figure, go.Figure, go.Figure, go.Figure]:
    """Recompute scope pill, 5 KPI cards, and Tab 2 Global & Delegation ROI visuals."""
    filtered = _apply_filters_from_inputs(
        countries, sports, event_formats, age_groups, genders, medal_types
    )
    scope_label = format_filter_badge(filtered["active_filters"])
    header_html = build_page_header_html("Global & Delegation ROI", scope_label)
    geo_outputs = render_geography_outputs(
        filtered, map_metric, roi_scale, hier_mode, compare_mode
    )
    return (header_html, *geo_outputs)


def build_geography_local_update(
    countries: list[str] | None,
    sports: list[str] | None,
    event_formats: list[str] | None,
    age_groups: list[str] | None,
    genders: list[str] | None,
    medal_types: list[str] | None,
    map_metric: str,
    roi_scale: str,
    hier_mode: str,
    compare_mode: str,
) -> tuple[str, go.Figure, go.Figure, go.Figure, go.Figure]:
    """Refresh only Tab 2 visuals when an inline Tab 2 chart toggle changes."""
    filtered = _apply_filters_from_inputs(
        countries, sports, event_formats, age_groups, genders, medal_types
    )
    return render_geography_outputs(
        filtered, map_metric, roi_scale, hier_mode, compare_mode
    )


def build_global_slicer_update(
    active_page_id: str,
    countries: list[str] | None,
    sports: list[str] | None,
    event_formats: list[str] | None,
    age_groups: list[str] | None,
    genders: list[str] | None,
    medal_types: list[str] | None,
    sort_by: str,
    top_right_mode: str,
    donut_mode: str,
    map_metric: str,
    roi_scale: str,
    hier_mode: str,
    compare_mode: str,
) -> tuple[Any, ...]:
    """Update header scope pill and recompute only the currently visible live tab."""
    page = NAV_PAGES_BY_ID.get(active_page_id, NAV_PAGES_BY_ID[DEFAULT_PAGE_ID])
    filtered = _apply_filters_from_inputs(
        countries, sports, event_formats, age_groups, genders, medal_types
    )
    scope_label = (
        format_filter_badge(filtered["active_filters"]) if page["show_filters"] else ""
    )
    header_html = build_page_header_html(page["title"], scope_label)

    if active_page_id == "analytics_overview":
        ov_updates: tuple[Any, ...] = render_overview_outputs(
            filtered, sort_by, top_right_mode, donut_mode
        )
        geo_updates: tuple[Any, ...] = tuple(gr.skip() for _ in range(5))
    elif active_page_id == "analytics_geography":
        ov_updates = tuple(gr.skip() for _ in range(5))
        geo_updates = render_geography_outputs(
            filtered, map_metric, roi_scale, hier_mode, compare_mode
        )
    else:
        ov_updates = tuple(gr.skip() for _ in range(5))
        geo_updates = tuple(gr.skip() for _ in range(5))

    return (header_html, *ov_updates, *geo_updates)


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
    """Layout A (3-Panel Hero): 5 KPI cards + tall Standings + Daily/Format + Donut & Stars."""
    kpi_html = gr.HTML(
        value=render_kpi_cards_html(compute_overview_kpis(initial_filtered)),
        elem_classes=["kpi-row-wrap"],
    )

    with gr.Row(elem_classes=["hero-layout-row"]):
        # Left Hero (44% width, full height): #1 Top 10 Medal Standings
        with gr.Column(scale=5, elem_classes=["hero-left-col", "viz-card"]):
            sort_by = gr.Radio(
                choices=[("Gold-First", "olympic"), ("Total", "total")],
                value="olympic",
                show_label=False,
                container=False,
                elem_classes=["inline-sort-toggle"],
            )
            top_bar_plot = gr.Plot(
                value=plot_top_countries_medals(
                    initial_filtered, top_n=10, sort_by="olympic", height=414
                ),
                show_label=False,
                container=False,
            )

        # Right Stack (56% width): Top (#5 Daily / #8 Solo vs. Team) + Bottom (#4 Donut & #10 Stars)
        with gr.Column(scale=7, elem_classes=["hero-right-col"]):
            with gr.Column(elem_classes=["hero-right-top", "viz-card"]):
                top_right_mode = gr.Radio(
                    choices=[("Daily Pace", "daily"), ("Solo vs. Team", "format")],
                    value="daily",
                    show_label=False,
                    container=False,
                    elem_classes=["inline-sort-toggle"],
                )
                top_right_plot = gr.Plot(
                    value=plot_daily_medals_or_format(
                        initial_filtered, mode="daily", height=198
                    ),
                    show_label=False,
                    container=False,
                )

            with gr.Row(elem_classes=["hero-right-bottom"]):
                with gr.Column(scale=4, elem_classes=["viz-card"]):
                    donut_mode = gr.Radio(
                        choices=[
                            ("Tier", "tier"),
                            ("Continent", "continent"),
                            ("Format", "format"),
                        ],
                        value="tier",
                        show_label=False,
                        container=False,
                        elem_classes=["inline-sort-toggle"],
                    )
                    donut_plot = gr.Plot(
                        value=plot_medal_distribution_donut(
                            initial_filtered, mode="tier", height=198
                        ),
                        show_label=False,
                        container=False,
                    )
                with gr.Column(scale=6, elem_classes=["viz-card"]):
                    stars_html = gr.HTML(
                        value=render_top_stars_table_html(initial_filtered, top_n=6)
                    )

    return {
        "kpi_html": kpi_html,
        "sort_by": sort_by,
        "top_right_mode": top_right_mode,
        "donut_mode": donut_mode,
        "top_bar_plot": top_bar_plot,
        "top_right_plot": top_right_plot,
        "donut_plot": donut_plot,
        "stars_html": stars_html,
    }


def build_geography_tab(initial_filtered: dict[str, Any]) -> dict[str, Any]:
    """Tab 2 Global & Delegation ROI: 5 KPIs + 2x2 executive visual grid."""
    geo_kpi_html = gr.HTML(
        value=render_kpi_cards_html(compute_geography_kpis(initial_filtered)),
        elem_classes=["kpi-row-wrap"],
    )

    with gr.Row(elem_classes=["viz-grid-row", "geo-top-row"]):
        with gr.Column(scale=6, elem_classes=["viz-card"]):
            map_metric = gr.Radio(
                choices=[
                    ("Medals", "medals"),
                    ("ROI/100", "roi"),
                    ("Athletes", "athletes"),
                ],
                value="medals",
                show_label=False,
                container=False,
                elem_classes=["inline-sort-toggle"],
            )
            map_plot = gr.Plot(
                value=plot_world_choropleth(
                    initial_filtered, metric="medals", height=218
                ),
                show_label=False,
                container=False,
            )
        with gr.Column(scale=5, elem_classes=["viz-card"]):
            roi_scale = gr.Radio(
                choices=[("Log", "log"), ("Linear", "linear")],
                value="log",
                show_label=False,
                container=False,
                elem_classes=["inline-sort-toggle"],
            )
            roi_plot = gr.Plot(
                value=plot_delegation_roi_scatter(
                    initial_filtered, scale="log", height=218
                ),
                show_label=False,
                container=False,
            )

    with gr.Row(elem_classes=["viz-grid-row", "geo-bottom-row"]):
        with gr.Column(scale=5, elem_classes=["viz-card"]):
            hier_mode = gr.Radio(
                choices=[("Treemap", "treemap"), ("Sunburst", "sunburst")],
                value="treemap",
                show_label=False,
                container=False,
                elem_classes=["inline-sort-toggle"],
            )
            hier_plot = gr.Plot(
                value=plot_medal_hierarchy(
                    initial_filtered, mode="treemap", height=196
                ),
                show_label=False,
                container=False,
            )
        with gr.Column(scale=6, elem_classes=["viz-card"]):
            compare_mode = gr.Radio(
                choices=[
                    ("Continents", "continents"),
                    ("NOC Compare", "noc_compare"),
                    ("Talent Flow", "migration"),
                ],
                value="continents",
                show_label=False,
                container=False,
                elem_classes=["inline-sort-toggle"],
            )
            compare_plot = gr.Plot(
                value=plot_continental_or_compare_or_migration(
                    initial_filtered, mode="continents", height=196
                ),
                show_label=False,
                container=False,
            )

    return {
        "kpi_html": geo_kpi_html,
        "map_metric": map_metric,
        "roi_scale": roi_scale,
        "hier_mode": hier_mode,
        "compare_mode": compare_mode,
        "map_plot": map_plot,
        "roi_plot": roi_plot,
        "hier_plot": hier_plot,
        "compare_plot": compare_plot,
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
