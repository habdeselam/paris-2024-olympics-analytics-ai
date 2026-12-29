"""Modular Power BI shell, persistent filter ribbon + chips, 5 inverted-pyramid analytics tabs."""

import html
import json
from typing import Any

import gradio as gr
import plotly.graph_objects as go

from src.analytics.athletes import (
    compute_athletes_kpis,
    get_athlete_choices,
    plot_age_height_distribution,
    plot_bio_and_occupations,
    plot_gender_parity_audit,
    plot_medallist_drivers,
    plot_peak_age_windows,
    render_athlete_profile_card_html,
)
from src.analytics.filters import (
    ALL_MEDAL_TYPES,
    format_filter_badge,
    get_filtered_datasets,
    make_filter_key,
)
from src.analytics.geography import (
    compute_geography_kpis,
    plot_continental_or_compare_or_migration,
    plot_delegation_roi_scatter,
    plot_medal_hierarchy,
    plot_noc_sport_matrix,
    plot_sport_investment_roi,
    plot_world_choropleth,
    render_geography_matrix_html,
)
from src.analytics.overview import (
    compute_overview_kpis,
    plot_daily_medals_or_format,
    plot_medal_distribution_donut,
    plot_top_countries_medals,
    render_top_stars_table_html,
)
from src.analytics.schedule import (
    compute_schedule_kpis,
    plot_schedule_gantt,
    plot_schedule_load_heatmap,
    plot_venue_load_or_cancellations,
    plot_venue_map,
    render_venue_ops_table_html,
)
from src.analytics.sports import (
    compute_sports_kpis,
    plot_head_to_head_analytics,
    plot_irm_and_outcomes,
    plot_road_to_final_funnel,
    plot_sport_dominance,
    plot_team_ecosystem,
    render_results_table_html,
)
from src.ui.components import (
    card_header,
    render_active_filter_chips_html,
    render_kpi_cards_html,
)
from src.ui.theme import build_sidebar_brand_html, build_sidebar_footer_html

NAV_PAGES: list[dict[str, Any]] = [
    {"id": "analytics_overview", "section": "Analytics", "label": "Executive Overview", "title": "Executive Overview", "show_filters": True, "status_note": "Live", "bullets": []},
    {"id": "analytics_geography", "section": "Analytics", "label": "Global & Delegation ROI", "title": "Global & Delegation ROI", "show_filters": True, "status_note": "Live", "bullets": []},
    {"id": "analytics_athletes", "section": "Analytics", "label": "Athletes, Parity & Profiles", "title": "Athletes, Parity & Profiles", "show_filters": True, "status_note": "Live", "bullets": []},
    {"id": "analytics_sports", "section": "Analytics", "label": "Sports, Teams & Results", "title": "Sports, Teams & Results", "show_filters": True, "status_note": "Live", "bullets": []},
    {"id": "analytics_schedule", "section": "Analytics", "label": "Venues & Schedule Ops", "title": "Venues & Schedule Ops", "show_filters": True, "status_note": "Live", "bullets": []},
    {"id": "ml_predictor", "section": "Machine Learning", "label": "AI Predictor & Studio", "title": "AI Predictor & Studio", "show_filters": False, "status_note": "Live", "bullets": []},
    {"id": "ml_monitoring", "section": "Machine Learning", "label": "W&B MLOps & Monitor", "title": "W&B MLOps & Monitor", "show_filters": False, "status_note": "Live", "bullets": []},
]

NAV_PAGES_BY_ID: dict[str, dict[str, Any]] = {p["id"]: p for p in NAV_PAGES}
DEFAULT_PAGE_ID = "analytics_overview"

INITIAL_RESIZE_JS = """() => {
  const fitPlots = (root) => {
    if (!window.Plotly) return;
    const scope = root || document.querySelector(".page-body.page-active") || document;
    scope.querySelectorAll('[data-testid="plotly"].js-plotly-plot').forEach((gd) => {
      if (!gd.offsetParent) return;
      const box = gd.parentElement || gd;
      const w = Math.floor(box.getBoundingClientRect().width);
      if (w < 80) return;
      const curW = Math.floor(gd._fullLayout?.width || 0);
      if (Math.abs(curW - w) > 6) {
        const mlMap = gd._fullLayout?.map && gd._fullLayout.map._subplot && gd._fullLayout.map._subplot.map;
        if (mlMap && typeof mlMap.isStyleLoaded === "function" && !mlMap.isStyleLoaded()) return;
        try {
          Promise.resolve(window.Plotly.relayout(gd, { width: w })).catch(() => {});
        } catch (e) {
          try { Promise.resolve(window.Plotly.Plots.resize(gd)).catch(() => {}); } catch (_) {}
        }
      }
    });
  };
  window.__parisFitPlots = fitPlots;

  const applyPlaceholders = () => {
    const map = {
      "slicer-countries": "All Countries",
      "slicer-sports": "All Sports",
      "slicer-formats": "All Formats",
      "slicer-ages": "All Ages",
      "slicer-genders": "All Divisions",
    };
    Object.entries(map).forEach(([id, txt]) => {
      const host = document.getElementById(id);
      if (!host) return;
      const inp = host.querySelector("input");
      if (!inp) return;
      const hasTokens = host.querySelectorAll(".token").length > 0;
      const desired = hasTokens ? "" : txt;
      if (inp.getAttribute("placeholder") !== desired) {
        inp.setAttribute("placeholder", desired);
      }
    });
  };

  const syncSidebarAria = () => {
    const shell = document.querySelector(".app-shell");
    const btn = document.getElementById("sidebar-toggle-btn");
    if (!shell || !btn) return;
    const expanded = window.innerWidth > 1120
      ? !shell.classList.contains("sidebar-collapsed")
      : shell.classList.contains("sidebar-open");
    btn.setAttribute("aria-expanded", expanded ? "true" : "false");
  };

  if (!window.__parisGlobalHandlersReady) {
    window.__parisGlobalHandlersReady = true;
    document.addEventListener("click", (evt) => {
      // Dismissible active filter chip handler -> hidden Gradio bridge
      const chipBtn = evt.target && evt.target.closest ? evt.target.closest(".filter-chip-x") : null;
      if (chipBtn) {
        const dim = chipBtn.getAttribute("data-dim");
        const val = chipBtn.getAttribute("data-val");
        const bridge = document.querySelector("#chip-clear-trigger textarea, #chip-clear-trigger input");
        if (bridge && dim && val) {
          const payload = JSON.stringify({ dim, val, ts: Date.now() });
          const proto = bridge.tagName === "TEXTAREA" ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype;
          const setter = Object.getOwnPropertyDescriptor(proto, "value")?.set;
          if (setter) setter.call(bridge, payload); else bridge.value = payload;
          bridge.dispatchEvent(new Event("input", { bubbles: true }));
          bridge.dispatchEvent(new Event("change", { bubbles: true }));
        }
        return;
      }

      // Refit Plotly charts after sub-tab or mode toggle clicks
      const triggerEl = evt.target && evt.target.closest
        ? evt.target.closest(".ml-subtabs .tab-nav button, .sp-mode-radio label, .card-toggle label")
        : null;
      if (triggerEl) {
        [60, 180, 420].forEach((ms) => setTimeout(() => fitPlots(), ms));
      }

      // Collapsible sidebar toggle
      const sbBtn = evt.target && evt.target.closest ? evt.target.closest("#sidebar-toggle-btn") : null;
      if (!sbBtn) return;
      const shell = document.querySelector(".app-shell");
      if (!shell) return;
      if (window.innerWidth > 1120) {
        shell.classList.toggle("sidebar-collapsed");
      } else {
        shell.classList.toggle("sidebar-open");
      }
      syncSidebarAria();
      [120, 260].forEach((ms) => setTimeout(() => fitPlots(), ms));
    });

    window.addEventListener("resize", () => {
      syncSidebarAria();
      setTimeout(() => fitPlots(), 100);
    });

    const mo = new MutationObserver(() => applyPlaceholders());
    mo.observe(document.body, { childList: true, subtree: true });
  }

  applyPlaceholders();
  syncSidebarAria();
  requestAnimationFrame(() => fitPlots());
  [120, 350, 750].forEach((ms) => setTimeout(() => { applyPlaceholders(); fitPlots(); }, ms));
}"""


def make_page_switch_js(target_page_id: str) -> str:
    """Pure client-side <5 ms tab switcher (zero Python round-trip)."""
    target = NAV_PAGES_BY_ID[target_page_id]
    pid_json = json.dumps(target_page_id)
    title_json = json.dumps(f"{target['title']} — Paris 2024 Olympic Games")
    show_json = "true" if target["show_filters"] else "false"
    return f"""() => {{
  const pid = {pid_json};
  const titleText = {title_json};
  const showFilters = {show_json};
  document.querySelectorAll(".page-body").forEach((el) => {{
    const match = el.id === "page-" + pid;
    el.classList.toggle("page-active", match);
    el.classList.toggle("page-inactive", !match);
  }});
  document.querySelectorAll(".side-nav .nav-btn").forEach((el) => {{
    const match = el.id === "nav-" + pid || (el.closest && el.closest("[id]")?.id === "nav-" + pid);
    el.classList.toggle("nav-active", match);
  }});
  if (window.innerWidth <= 1120) {{
    const shell = document.querySelector(".app-shell");
    if (shell) shell.classList.remove("sidebar-open");
    const btn = document.getElementById("sidebar-toggle-btn");
    if (btn) btn.setAttribute("aria-expanded", "false");
  }}
  const titleEl = document.getElementById("exec-page-title");
  if (titleEl) titleEl.textContent = titleText;
  const sw = document.getElementById("slicers-wrapper");
  if (sw) sw.classList.toggle("is-hidden", !showFilters);
  const rb = document.getElementById("reset-slicer-btn");
  if (rb) rb.classList.toggle("is-hidden", !showFilters);
  const sp = document.getElementById("exec-scope-pill");
  if (sp) sp.classList.toggle("is-hidden", !showFilters);
  const resizePlots = () => {{
    const container = document.getElementById("page-" + pid);
    if (window.__parisFitPlots && container) {{
      window.__parisFitPlots(container);
    }} else {{
      window.dispatchEvent(new Event("resize"));
    }}
  }};
  window.scrollTo({{ top: 0, behavior: "instant" }});
  requestAnimationFrame(resizePlots);
  [80, 220, 480].forEach((ms) => setTimeout(resizePlots, ms));
}}"""


def build_scope_pill_html(scope_label: str) -> str:
    return f'<span id="exec-scope-pill" class="scope-pill">{html.escape(scope_label)}</span>'


def build_vertical_navbar() -> dict[str, gr.Button]:
    """Always-visible sticky left rail with Analytics & Machine Learning sections."""
    gr.HTML(value=build_sidebar_brand_html())
    buttons: dict[str, gr.Button] = {}

    gr.HTML(value='<div class="nav-section-label">Analytics</div>')
    for page in NAV_PAGES:
        if page["section"] != "Analytics":
            continue
        is_default = page["id"] == DEFAULT_PAGE_ID
        buttons[page["id"]] = gr.Button(
            page["label"],
            variant="secondary",
            size="sm",
            elem_id=f"nav-{page['id']}",
            elem_classes=["nav-btn", "nav-active"] if is_default else ["nav-btn"],
        )

    gr.HTML(value='<div class="nav-section-label nav-section-divider">Machine Learning</div>')
    for page in NAV_PAGES:
        if page["section"] != "Machine Learning":
            continue
        buttons[page["id"]] = gr.Button(
            page["label"],
            variant="secondary",
            size="sm",
            elem_id=f"nav-{page['id']}",
            elem_classes=["nav-btn"],
        )

    with gr.Column(elem_classes=["nav-guide-wrap"]):
        gr.HTML(value=build_sidebar_footer_html())
    return buttons


def _get_cached_filtered(
    countries: list[str] | None,
    sports: list[str] | None,
    event_formats: list[str] | None,
    age_groups: list[str] | None,
    genders: list[str] | None,
    medal_types: list[str] | None,
) -> dict[str, Any]:
    key = make_filter_key(
        countries,
        sports,
        event_formats,
        age_groups,
        genders,
        [] if medal_types is None else medal_types,
    )
    return get_filtered_datasets(*key)


def clear_single_filter_chip(
    trigger_json: str,
    countries: list[str] | None,
    sports: list[str] | None,
    event_formats: list[str] | None,
    age_groups: list[str] | None,
    genders: list[str] | None,
    medal_types: list[str] | None,
) -> tuple[list[str], list[str], list[str], list[str], list[str], list[str]]:
    """Remove a single active filter value clicked from the dismissible chips bar."""
    c = list(countries or [])
    s = list(sports or [])
    ef = list(event_formats or [])
    ag = list(age_groups or [])
    g = list(genders or [])
    m = list(ALL_MEDAL_TYPES if medal_types is None else medal_types)
    if not trigger_json:
        return c, s, ef, ag, g, m
    try:
        payload = json.loads(trigger_json)
        dim = str(payload.get("dim", ""))
        val = str(payload.get("val", ""))
    except Exception:
        return c, s, ef, ag, g, m

    if dim == "countries":
        c = [x for x in c if x != val]
    elif dim == "sports":
        s = [x for x in s if x != val]
    elif dim == "event_formats":
        ef = [x for x in ef if x != val]
    elif dim == "age_groups":
        ag = [x for x in ag if x != val]
    elif dim == "genders":
        g = [x for x in g if x != val]
    elif dim == "medal_types":
        if val == "ALL_NONE":
            m = list(ALL_MEDAL_TYPES)
        else:
            m = [x for x in m if x != val]
    return c, s, ef, ag, g, m


def render_overview_outputs(
    filtered: dict[str, Any],
    sort_by: str = "olympic",
    top_right_mode: str = "daily",
    donut_mode: str = "tier",
) -> tuple[str, go.Figure, go.Figure, go.Figure, str]:
    return (
        render_kpi_cards_html(compute_overview_kpis(filtered)),
        plot_top_countries_medals(filtered, top_n=10, sort_by=sort_by or "olympic", height=370),
        plot_daily_medals_or_format(filtered, mode=top_right_mode or "daily", height=370),
        plot_medal_distribution_donut(filtered, mode=donut_mode or "tier", height=340),
        render_top_stars_table_html(filtered, top_n=10),
    )


def render_geography_outputs(
    filtered: dict[str, Any],
    map_metric: str = "medals",
    roi_scale: str = "log",
    hier_mode: str = "roi_rank",
    compare_mode: str = "continents",
    sport_roi_mode: str = "win_rate",
    noc_sport_mode: str = "medals",
) -> tuple[str, go.Figure, go.Figure, go.Figure, go.Figure, go.Figure, go.Figure, str]:
    return (
        render_kpi_cards_html(compute_geography_kpis(filtered)),
        plot_world_choropleth(filtered, metric=map_metric or "medals", height=370),
        plot_delegation_roi_scatter(filtered, scale=roi_scale or "log", height=370),
        plot_medal_hierarchy(filtered, mode=hier_mode or "roi_rank", height=340),
        plot_continental_or_compare_or_migration(filtered, mode=compare_mode or "continents", height=340),
        plot_sport_investment_roi(filtered, mode=sport_roi_mode or "win_rate", height=350),
        plot_noc_sport_matrix(filtered, mode=noc_sport_mode or "medals", height=350),
        render_geography_matrix_html(filtered, top_n=25),
    )


def _resolve_picker_and_profile(
    filtered: dict[str, Any],
    search_query: str = "",
    selected_code: str | None = None,
    compare_code: str | None = None,
) -> tuple[Any, Any, str]:
    choices = get_athlete_choices(filtered, search_query=search_query or "", limit=200)
    valid_codes = {code for _, code in choices}
    target_code = selected_code if (selected_code and str(selected_code) in valid_codes) else (choices[0][1] if choices else None)
    compare_choices = [("None (single profile)", "NONE"), *choices[:100]]
    comp_val = compare_code if (compare_code and str(compare_code) in {c for _, c in compare_choices}) else "NONE"
    return (
        gr.update(choices=choices, value=target_code),
        gr.update(choices=compare_choices, value=comp_val),
        render_athlete_profile_card_html(filtered, target_code, compare_code=comp_val),
    )


def render_athletes_outputs(
    filtered: dict[str, Any],
    search_query: str = "",
    selected_code: str | None = None,
    compare_code: str | None = None,
    dist_mode: str = "age_box",
    parity_mode: str = "roles",
    driver_mode: str = "lift",
    peak_age_mode: str = "extremes",
    bio_occ_mode: str = "occupations",
) -> tuple[str, Any, Any, str, go.Figure, go.Figure, go.Figure, go.Figure, go.Figure]:
    kpi_html = render_kpi_cards_html(compute_athletes_kpis(filtered))
    picker_u, compare_u, profile_html = _resolve_picker_and_profile(
        filtered, search_query=search_query, selected_code=selected_code, compare_code=compare_code
    )
    return (
        kpi_html,
        picker_u,
        compare_u,
        profile_html,
        plot_age_height_distribution(filtered, mode=dist_mode or "age_box", height=360),
        plot_gender_parity_audit(filtered, mode=parity_mode or "roles", height=340),
        plot_medallist_drivers(filtered, mode=driver_mode or "lift", height=340),
        plot_peak_age_windows(filtered, mode=peak_age_mode or "extremes", height=350),
        plot_bio_and_occupations(filtered, mode=bio_occ_mode or "occupations", height=350),
    )


def render_sports_outputs(
    filtered: dict[str, Any],
    dom_mode: str = "open",
    team_mode: str = "rosters",
    adv_mode: str = "by_round",
    h2h_mode: str = "by_noc",
    irm_mode: str = "by_sport",
    stage_filter: str = "finals",
) -> tuple[str, go.Figure, go.Figure, go.Figure, go.Figure, go.Figure, str]:
    return (
        render_kpi_cards_html(compute_sports_kpis(filtered)),
        plot_sport_dominance(filtered, mode=dom_mode or "open", height=360),
        plot_team_ecosystem(filtered, mode=team_mode or "rosters", height=360),
        plot_road_to_final_funnel(filtered, mode=adv_mode or "by_round", height=350),
        plot_head_to_head_analytics(filtered, mode=h2h_mode or "by_noc", height=350),
        plot_irm_and_outcomes(filtered, mode=irm_mode or "by_sport", height=330),
        render_results_table_html(filtered, stage_filter=stage_filter or "finals", max_rows=30),
    )


def render_schedule_outputs(
    filtered: dict[str, Any],
    venue_region: str = "paris",
    gantt_mode: str = "spans",
    heat_mode: str = "all",
    ops_mode: str = "venues",
) -> tuple[str, go.Figure, go.Figure, go.Figure, go.Figure, str]:
    return (
        render_kpi_cards_html(compute_schedule_kpis(filtered)),
        plot_venue_map(filtered, region_view=venue_region or "paris", height=360),
        plot_schedule_gantt(filtered, mode=gantt_mode or "spans", height=360),
        plot_schedule_load_heatmap(filtered, mode=heat_mode or "all", height=340),
        plot_venue_load_or_cancellations(filtered, mode=ops_mode or "venues", height=340),
        render_venue_ops_table_html(filtered, top_n=20),
    )


def build_global_slicer_update_all(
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
    sport_roi_mode: str,
    noc_sport_mode: str,
    search_query: str,
    athlete_code: str | None,
    compare_code: str | None,
    dist_mode: str,
    parity_mode: str,
    driver_mode: str,
    peak_age_mode: str,
    bio_occ_mode: str,
    dom_mode: str,
    team_mode: str,
    adv_mode: str,
    h2h_mode: str,
    irm_mode: str,
    stage_filter: str,
    venue_region: str,
    gantt_mode: str,
    heat_mode: str,
    ops_mode: str,
) -> tuple[Any, ...]:
    """Update scope pill, active filter chips, and all 5 eager analytics tabs."""
    filtered = _get_cached_filtered(countries, sports, event_formats, age_groups, genders, medal_types)
    scope_html = build_scope_pill_html(format_filter_badge(filtered["active_filters"]))
    chips_html = render_active_filter_chips_html(filtered["active_filters"], filtered)
    ov_u = render_overview_outputs(filtered, sort_by, top_right_mode, donut_mode)
    geo_u = render_geography_outputs(filtered, map_metric, roi_scale, hier_mode, compare_mode, sport_roi_mode, noc_sport_mode)
    ath_u = render_athletes_outputs(
        filtered, search_query, athlete_code, compare_code, dist_mode, parity_mode, driver_mode, peak_age_mode, bio_occ_mode
    )
    sp_u = render_sports_outputs(filtered, dom_mode, team_mode, adv_mode, h2h_mode, irm_mode, stage_filter)
    sch_u = render_schedule_outputs(filtered, venue_region, gantt_mode, heat_mode, ops_mode)
    return (scope_html, chips_html, *ov_u, *geo_u, *ath_u, *sp_u, *sch_u)


# ---------- Surgical 1-Plot Local Toggle Callbacks ----------

def update_ov_top_bar(c, s, ef, ag, g, m, sort_by: str) -> go.Figure:
    return plot_top_countries_medals(_get_cached_filtered(c, s, ef, ag, g, m), top_n=10, sort_by=sort_by or "olympic", height=370)


def update_ov_top_right(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_daily_medals_or_format(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "daily", height=370)


def update_ov_donut(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_medal_distribution_donut(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "tier", height=340)


def update_geo_map(c, s, ef, ag, g, m, metric: str) -> go.Figure:
    return plot_world_choropleth(_get_cached_filtered(c, s, ef, ag, g, m), metric=metric or "medals", height=370)


def update_geo_roi(c, s, ef, ag, g, m, scale: str) -> go.Figure:
    return plot_delegation_roi_scatter(_get_cached_filtered(c, s, ef, ag, g, m), scale=scale or "log", height=370)


def update_geo_hier(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_medal_hierarchy(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "roi_rank", height=340)


def update_geo_compare(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_continental_or_compare_or_migration(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "continents", height=340)


def update_geo_sport_roi(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_sport_investment_roi(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "win_rate", height=350)


def update_geo_noc_sport(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_noc_sport_matrix(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "medals", height=350)


def build_athletes_search_update(c, s, ef, ag, g, m, search_query: str, current_code: str | None, compare_code: str | None) -> tuple[Any, Any, str]:
    return _resolve_picker_and_profile(_get_cached_filtered(c, s, ef, ag, g, m), search_query=search_query, selected_code=current_code, compare_code=compare_code)


def build_athletes_profile_only_update(c, s, ef, ag, g, m, selected_code: str | None, compare_code: str | None = None) -> str:
    return render_athlete_profile_card_html(_get_cached_filtered(c, s, ef, ag, g, m), selected_code, compare_code=compare_code)


def update_ath_dist(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_age_height_distribution(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "age_box", height=360)


def update_ath_parity(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_gender_parity_audit(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "roles", height=340)


def update_ath_driver(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_medallist_drivers(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "lift", height=340)


def update_ath_peak_age(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_peak_age_windows(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "extremes", height=350)


def update_ath_bio_occ(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_bio_and_occupations(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "occupations", height=350)


def update_sp_dom(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_sport_dominance(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "open", height=360)


def update_sp_team(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_team_ecosystem(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "rosters", height=360)


def update_sp_adv(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_road_to_final_funnel(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "by_round", height=350)


def update_sp_h2h(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_head_to_head_analytics(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "by_noc", height=350)


def update_sp_irm(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_irm_and_outcomes(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "by_sport", height=330)


def update_sp_results(c, s, ef, ag, g, m, stage_filter: str) -> str:
    return render_results_table_html(_get_cached_filtered(c, s, ef, ag, g, m), stage_filter=stage_filter or "finals", max_rows=30)


def update_sch_map(c, s, ef, ag, g, m, region: str) -> go.Figure:
    return plot_venue_map(_get_cached_filtered(c, s, ef, ag, g, m), region_view=region or "paris", height=360)


def update_sch_gantt(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_schedule_gantt(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "spans", height=360)


def update_sch_heat(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_schedule_load_heatmap(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "all", height=340)


def update_sch_ops(c, s, ef, ag, g, m, mode: str) -> go.Figure:
    return plot_venue_load_or_cancellations(_get_cached_filtered(c, s, ef, ag, g, m), mode=mode or "venues", height=340)


# ---------- Persistent Filter Ribbon ----------

def build_slicers_bar(filter_options: dict[str, Any], initial_filtered: dict[str, Any] | None = None) -> dict[str, Any]:
    """Explicitly labeled 6-slicer ribbon + dismissible active filter chips strip."""
    medal_choices = [
        ("Gold", "Gold Medal"),
        ("Silver", "Silver Medal"),
        ("Bronze", "Bronze Medal"),
    ]
    with gr.Row(elem_classes=["slicers-row"]):
        with gr.Column(elem_classes=["slicer-col"], min_width=40):
            countries = gr.Dropdown(
                choices=filter_options["countries"], value=[], multiselect=True,
                label="Country (NOC)", container=True, elem_id="slicer-countries", elem_classes=["slicer-dd"],
            )
        with gr.Column(elem_classes=["slicer-col"], min_width=40):
            sports = gr.Dropdown(
                choices=filter_options["sports"], value=[], multiselect=True,
                label="Sport", container=True, elem_id="slicer-sports", elem_classes=["slicer-dd"],
            )
        with gr.Column(elem_classes=["slicer-col"], min_width=40):
            event_formats = gr.Dropdown(
                choices=filter_options["event_formats"], value=[], multiselect=True,
                label="Event Format", container=True, elem_id="slicer-formats", elem_classes=["slicer-dd"],
            )
        with gr.Column(elem_classes=["slicer-col"], min_width=40):
            age_groups = gr.Dropdown(
                choices=filter_options["age_groups"], value=[], multiselect=True,
                label="Age Group", container=True, elem_id="slicer-ages", elem_classes=["slicer-dd"],
            )
        with gr.Column(elem_classes=["slicer-col"], min_width=40):
            genders = gr.Dropdown(
                choices=filter_options["genders"], value=[], multiselect=True,
                label="Division", container=True, elem_id="slicer-genders", elem_classes=["slicer-dd"],
            )
        with gr.Column(elem_classes=["slicer-col"], min_width=40):
            medal_types = gr.CheckboxGroup(
                choices=medal_choices, value=list(filter_options["medal_types"]),
                label="Medal Type", container=True, elem_classes=["medal-slicer"],
            )
    init_af = initial_filtered["active_filters"] if initial_filtered else {}
    active_chips_html = gr.HTML(
        value=render_active_filter_chips_html(init_af, initial_filtered),
        elem_classes=["active-chips-wrap"],
    )
    chip_clear_trigger = gr.Textbox(
        value="", show_label=False, container=False,
        elem_id="chip-clear-trigger", elem_classes=["sr-only-bridge"],
    )
    return {
        "countries": countries,
        "sports": sports,
        "event_formats": event_formats,
        "age_groups": age_groups,
        "genders": genders,
        "medal_types": medal_types,
        "active_chips_html": active_chips_html,
        "chip_clear_trigger": chip_clear_trigger,
    }


# ---------- Tab 1: Executive Overview (Inverted Pyramid) ----------

def build_overview_tab(initial_filtered: dict[str, Any]) -> dict[str, Any]:
    kpi_html, bar_fig, right_fig, donut_fig, stars_val = render_overview_outputs(initial_filtered, "olympic", "daily", "tier")
    ov_kpi = gr.HTML(value=kpi_html, elem_classes=["kpi-row-wrap"])

    with gr.Row(elem_classes=["viz-pair-55-45"]):
        with gr.Column(elem_classes=["viz-card"]):
            sort_by = card_header(
                "Top 10 Medal Standings",
                "Official event-level medals (excludes duplicate team member counts)",
                [("Gold-First", "olympic"), ("Total", "total")],
                "olympic",
            )
            top_bar_plot = gr.Plot(value=bar_fig, show_label=False, container=False, elem_classes=["plot-primary"])

        with gr.Column(elem_classes=["viz-card"]):
            top_right_mode = card_header(
                "Medal Pace & Format Mix",
                "Daily awards, cumulative trajectory, or individual vs. team split",
                [("Daily", "daily"), ("Cumulative", "cumulative"), ("Format", "format")],
                "daily",
            )
            top_right_plot = gr.Plot(value=right_fig, show_label=False, container=False, elem_classes=["plot-primary"])

    with gr.Row(elem_classes=["viz-pair-36-64"]):
        with gr.Column(elem_classes=["viz-card"]):
            donut_mode = card_header(
                "Medal Share",
                "Breakdown of awarded medals",
                [("Tier", "tier"), ("Region", "continent"), ("Format", "format")],
                "tier",
            )
            donut_plot = gr.Plot(value=donut_fig, show_label=False, container=False, elem_classes=["plot-secondary"])

        with gr.Column(elem_classes=["viz-card"]):
            card_header("Top Multi-Medal Stars", "Individual + team/relay medals combined, sorted by total")
            stars_html = gr.HTML(value=stars_val, elem_classes=["stars-card-wrap"])

    return {
        "kpi_html": ov_kpi,
        "sort_by": sort_by,
        "top_right_mode": top_right_mode,
        "donut_mode": donut_mode,
        "top_bar_plot": top_bar_plot,
        "top_right_plot": top_right_plot,
        "donut_plot": donut_plot,
        "stars_html": stars_html,
    }


# ---------- Tab 2: Global & Delegation ROI ----------

def build_geography_tab(initial_filtered: dict[str, Any]) -> dict[str, Any]:
    kpi_html, map_fig, roi_fig, hier_fig, compare_fig, sport_roi_fig, noc_sport_fig, matrix_val = render_geography_outputs(
        initial_filtered, "medals", "log", "roi_rank", "continents", "win_rate", "medals"
    )
    geo_kpi = gr.HTML(value=kpi_html, elem_classes=["kpi-row-wrap"])

    with gr.Row(elem_classes=["viz-pair-55-45"]):
        with gr.Column(elem_classes=["viz-card"]):
            map_metric = card_header(
                "Global Medal & Participation Map",
                "Natural Earth projection · hover any nation for full breakdown",
                [("Medals", "medals"), ("ROI / 100", "roi"), ("Athletes", "athletes")],
                "medals",
            )
            map_plot = gr.Plot(value=map_fig, show_label=False, container=False, elem_classes=["plot-primary"])

        with gr.Column(elem_classes=["viz-card"]):
            roi_scale = card_header(
                "Delegation ROI: Athletes vs. Medals",
                "Bubble size = Gold medals · dashed benchmarks = median squad & avg efficiency",
                [("Log Scale", "log"), ("Linear", "linear")],
                "log",
            )
            roi_plot = gr.Plot(value=roi_fig, show_label=False, container=False, elem_classes=["plot-primary"])

    with gr.Row(elem_classes=["viz-pair-50-50"]):
        with gr.Column(elem_classes=["viz-card"]):
            hier_mode = card_header(
                "Efficiency Ranking & Hierarchy",
                "Medals per 100 athletes (min 5-athlete squad) or regional breakdown",
                [("ROI Ranking", "roi_rank"), ("Treemap", "treemap"), ("Sunburst", "sunburst")],
                "roi_rank",
            )
            hier_plot = gr.Plot(value=hier_fig, show_label=False, container=False, elem_classes=["plot-secondary"])

        with gr.Column(elem_classes=["viz-card"]):
            compare_mode = card_header(
                "Continental Totals & Talent Flow",
                "Gold/Silver/Bronze counts, normalized NOC profile (0–100), or migration flows",
                [("Continents", "continents"), ("NOC Profile", "noc_compare"), ("Talent Flow", "migration")],
                "continents",
            )
            compare_plot = gr.Plot(value=compare_fig, show_label=False, container=False, elem_classes=["plot-secondary"])

    with gr.Row(elem_classes=["viz-pair-50-50"]):
        with gr.Column(elem_classes=["viz-card"]):
            sport_roi_mode = card_header(
                "Sport Medal Conversion ROI",
                "% of entering countries winning ≥1 medal · exploratory setup for Best Sport to Fund",
                [("Win Rate", "win_rate"), ("Open Gems", "open_gems")],
                "win_rate",
            )
            sport_roi_plot = gr.Plot(value=sport_roi_fig, show_label=False, container=False, elem_classes=["plot-secondary"])

        with gr.Column(elem_classes=["viz-card"]):
            noc_sport_mode = card_header(
                "Country × Sport Medal Matrix",
                "Top delegations × top sports yield · hover for athletes sent vs. official medals",
                [("Medals Won", "medals"), ("Medals / Ath", "efficiency")],
                "medals",
            )
            noc_sport_plot = gr.Plot(value=noc_sport_fig, show_label=False, container=False, elem_classes=["plot-secondary"])

    with gr.Column(elem_classes=["viz-card"]):
        card_header("Delegation Medal & Efficiency Matrix", "Pinned country column · tabular numeric alignment")
        matrix_html = gr.HTML(value=matrix_val)

    return {
        "kpi_html": geo_kpi,
        "map_metric": map_metric,
        "roi_scale": roi_scale,
        "hier_mode": hier_mode,
        "compare_mode": compare_mode,
        "sport_roi_mode": sport_roi_mode,
        "noc_sport_mode": noc_sport_mode,
        "map_plot": map_plot,
        "roi_plot": roi_plot,
        "hier_plot": hier_plot,
        "compare_plot": compare_plot,
        "sport_roi_plot": sport_roi_plot,
        "noc_sport_plot": noc_sport_plot,
        "matrix_html": matrix_html,
    }


# ---------- Tab 3: Athletes, Parity & Profiles ----------

def build_athletes_tab(initial_filtered: dict[str, Any]) -> dict[str, Any]:
    init_choices = get_athlete_choices(initial_filtered, search_query="", limit=200)
    init_code = init_choices[0][1] if init_choices else None
    compare_choices = [("None (single profile)", "NONE"), *init_choices[:100]]
    ath_kpi = gr.HTML(value=render_kpi_cards_html(compute_athletes_kpis(initial_filtered)), elem_classes=["kpi-row-wrap"])

    with gr.Row(elem_classes=["viz-pair-45-55"]):
        with gr.Column(elem_classes=["viz-card"]):
            card_header("Athlete Profile Dossier", "Search any Olympian or select Athlete B to compare side by side")
            with gr.Row(elem_classes=["ath-search-row"]):
                search_query = gr.Textbox(
                    value="", placeholder="Search name, NOC, sport…",
                    show_label=False, container=False, elem_classes=["ath-search-box"],
                )
                athlete_picker = gr.Dropdown(
                    choices=init_choices, value=init_code, multiselect=False,
                    allow_custom_value=True,
                    show_label=False, container=False, elem_classes=["ath-picker-dd"],
                )
            with gr.Row(elem_classes=["ath-compare-row"]):
                gr.HTML('<span style="font-size:11px;font-weight:600;color:#64748B;white-space:nowrap;">Compare with:</span>')
                compare_picker = gr.Dropdown(
                    choices=compare_choices, value="NONE", multiselect=False,
                    allow_custom_value=True,
                    show_label=False, container=False, elem_classes=["ath-picker-dd"], scale=1,
                )
            profile_html = gr.HTML(value=render_athlete_profile_card_html(initial_filtered, init_code, "NONE"))

        with gr.Column(elem_classes=["viz-card"]):
            dist_mode = card_header(
                "Age & Height Distributions by Sport",
                "Box/violin spread with overall median line and IQR summary",
                [("Age Box", "age_box"), ("Violin", "age_violin"), ("Height (cm)", "height_box")],
                "age_box",
            )
            dist_plot = gr.Plot(value=plot_age_height_distribution(initial_filtered, mode="age_box", height=360), show_label=False, container=False, elem_classes=["plot-primary"])

    with gr.Row(elem_classes=["viz-pair-50-50"]):
        with gr.Column(elem_classes=["viz-card"]):
            parity_mode = card_header(
                "Gender Parity Audit",
                "Female share vs. 50% parity benchmark across roles or widest sport gaps",
                [("By Role", "roles"), ("By Sport", "by_sport")],
                "roles",
            )
            parity_plot = gr.Plot(value=plot_gender_parity_audit(initial_filtered, mode="roles", height=340), show_label=False, container=False, elem_classes=["plot-secondary"])

        with gr.Column(elem_classes=["viz-card"]):
            driver_mode = card_header(
                "Medallist Feature Lift",
                "Sorted % difference between medallists and non-medallists (or conversion by age)",
                [("Feature Lift", "lift"), ("Age Curve", "age_curve")],
                "lift",
            )
            driver_plot = gr.Plot(value=plot_medallist_drivers(initial_filtered, mode="lift", height=340), show_label=False, container=False, elem_classes=["plot-secondary"])

    with gr.Row(elem_classes=["viz-pair-50-50"]):
        with gr.Column(elem_classes=["viz-card"]):
            peak_age_mode = card_header(
                "Medallist Peak Age Windows",
                "P25–P75 gold prime band & P50 peak vs. field median · setup for Peak Age & Career",
                [("Youngest / Oldest", "extremes"), ("Prime vs Field", "med_vs_all")],
                "extremes",
            )
            peak_age_plot = gr.Plot(value=plot_peak_age_windows(initial_filtered, mode="extremes", height=350), show_label=False, container=False, elem_classes=["plot-secondary"])

        with gr.Column(elem_classes=["viz-card"]):
            bio_occ_mode = card_header(
                "Athlete Bio & Occupation Profiles",
                "Pre-Games occupation mix & bio text coverage (0–8) · setup for Bio → Sport Fit",
                [("Occupations", "occupations"), ("Bio by Sport", "bio_by_sport")],
                "occupations",
            )
            bio_occ_plot = gr.Plot(value=plot_bio_and_occupations(initial_filtered, mode="occupations", height=350), show_label=False, container=False, elem_classes=["plot-secondary"])

    return {
        "kpi_html": ath_kpi,
        "search_query": search_query,
        "athlete_picker": athlete_picker,
        "compare_picker": compare_picker,
        "profile_html": profile_html,
        "dist_mode": dist_mode,
        "parity_mode": parity_mode,
        "driver_mode": driver_mode,
        "peak_age_mode": peak_age_mode,
        "bio_occ_mode": bio_occ_mode,
        "dist_plot": dist_plot,
        "parity_plot": parity_plot,
        "driver_plot": driver_plot,
        "peak_age_plot": peak_age_plot,
        "bio_occ_plot": bio_occ_plot,
    }


# ---------- Tab 4: Sports, Teams & Results ----------

def build_sports_tab(initial_filtered: dict[str, Any]) -> dict[str, Any]:
    kpi_html, dom_fig, team_fig, adv_fig, h2h_fig, irm_fig, results_val = render_sports_outputs(
        initial_filtered, "open", "rosters", "by_round", "by_noc", "by_sport", "finals"
    )
    sp_kpi = gr.HTML(value=kpi_html, elem_classes=["kpi-row-wrap"])

    with gr.Row(elem_classes=["viz-pair-50-50"]):
        with gr.Column(elem_classes=["viz-card"]):
            dom_mode = card_header(
                "Sport Dominance",
                "Share of medals won by the top 3 NOCs in each discipline (%)",
                [("Most Open", "open"), ("Most Conc.", "concentrated"), ("Volume", "volume")],
                "open",
            )
            dom_plot = gr.Plot(value=dom_fig, show_label=False, container=False, elem_classes=["plot-primary"])

        with gr.Column(elem_classes=["viz-card"]):
            team_mode = card_header(
                "Team Ecosystem & Sport DNA",
                "Active team rosters, format mix (%), or 45-sport structural DNA · setup for Sport Atlas",
                [("Rosters", "rosters"), ("Format Mix", "format_mix"), ("Sport DNA", "sport_dna")],
                "rosters",
            )
            team_plot = gr.Plot(value=team_fig, show_label=False, container=False, elem_classes=["plot-primary"])

    with gr.Row(elem_classes=["viz-pair-50-50"]):
        with gr.Column(elem_classes=["viz-card"]):
            adv_mode = card_header(
                "Road-to-Final Advancement Funnel",
                "% of round entrants reaching the medal final · exploratory setup for Road to Final",
                [("By Round", "by_round"), ("By Sport", "by_sport")],
                "by_round",
            )
            adv_plot = gr.Plot(value=adv_fig, show_label=False, container=False, elem_classes=["plot-secondary"])

        with gr.Column(elem_classes=["viz-card"]):
            h2h_mode = card_header(
                "Head-to-Head Match Win Rates",
                "Win % & bout volume across 21 head-to-head sports · setup for Match Winner A vs. B",
                [("Top NOCs", "by_noc"), ("By Sport", "by_sport")],
                "by_noc",
            )
            h2h_plot = gr.Plot(value=h2h_fig, show_label=False, container=False, elem_classes=["plot-secondary"])

    with gr.Column(elem_classes=["viz-card"]):
        irm_mode = card_header(
            "IRM Disruptions & Qualification Marks",
            "DNF / DNS / DSQ incidents by sport, status breakdown, or decoded qualification marks",
            [("By Sport", "by_sport"), ("IRM Codes", "irm_types"), ("Qual Marks", "qual_marks")],
            "by_sport",
        )
        irm_plot = gr.Plot(value=irm_fig, show_label=False, container=False, elem_classes=["plot-secondary"])

    with gr.Column(elem_classes=["viz-card"]):
        stage_filter = card_header(
            "Stage Results Explorer",
            "Full-width sticky table · Final B & classification races excluded from Gold/Silver/Bronze tags",
            [("Finals", "finals"), ("Semis", "semis"), ("IRM", "irm"), ("All", "all")],
            "finals",
        )
        results_html = gr.HTML(value=results_val, elem_classes=["results-card-wrap"])

    return {
        "kpi_html": sp_kpi,
        "dom_mode": dom_mode,
        "team_mode": team_mode,
        "adv_mode": adv_mode,
        "h2h_mode": h2h_mode,
        "irm_mode": irm_mode,
        "stage_filter": stage_filter,
        "dom_plot": dom_plot,
        "team_plot": team_plot,
        "adv_plot": adv_plot,
        "h2h_plot": h2h_plot,
        "irm_plot": irm_plot,
        "results_html": results_html,
    }


# ---------- Tab 5: Venues & Schedule Ops ----------

def build_schedule_tab(initial_filtered: dict[str, Any]) -> dict[str, Any]:
    kpi_html, map_fig, gantt_fig, heat_fig, ops_fig, venues_val = render_schedule_outputs(
        initial_filtered, "paris", "spans", "all", "venues"
    )
    sch_kpi = gr.HTML(value=kpi_html, elem_classes=["kpi-row-wrap"])

    with gr.Row(elem_classes=["viz-pair-50-50"]):
        with gr.Column(elem_classes=["viz-card"]):
            venue_region = card_header(
                "Competition Venue Map",
                "35 geocoded Olympic venues · bubble size reflects session volume",
                [("Paris", "paris"), ("All France", "france"), ("Tahiti", "tahiti")],
                "paris",
            )
            map_plot = gr.Plot(value=map_fig, show_label=False, container=False, elem_classes=["plot-primary"])

        with gr.Column(elem_classes=["viz-card"]):
            gantt_mode = card_header(
                "Competition Timeline",
                "Date spans with gold medal-day markers or daily session volume",
                [("Gantt", "spans"), ("Daily Pace", "daily")],
                "spans",
            )
            gantt_plot = gr.Plot(value=gantt_fig, show_label=False, container=False, elem_classes=["plot-primary"])

    with gr.Row(elem_classes=["viz-pair-52-48"]):
        with gr.Column(elem_classes=["viz-card"]):
            heat_mode = card_header(
                "Peak Load Heatmap (Paris Local Hour)",
                "Scheduled sessions per day × Europe/Paris time block",
                [("All Sessions", "all"), ("Medal Only", "medal")],
                "all",
            )
            heat_plot = gr.Plot(value=heat_fig, show_label=False, container=False, elem_classes=["plot-secondary"])

        with gr.Column(elem_classes=["viz-card"]):
            ops_mode = card_header(
                "Venues & Cancellations",
                "Sorted by total scheduled sessions (includes regular, finals & cancelled)",
                [("Top Venues", "venues"), ("Cancelled", "cancellations")],
                "venues",
            )
            ops_plot = gr.Plot(value=ops_fig, show_label=False, container=False, elem_classes=["plot-secondary"])

    with gr.Column(elem_classes=["viz-card"]):
        card_header("Venue Utilization & Completion Matrix", "Pinned venue column with inline completion progress bars")
        venues_html = gr.HTML(value=venues_val)

    return {
        "kpi_html": sch_kpi,
        "venue_region": venue_region,
        "gantt_mode": gantt_mode,
        "heat_mode": heat_mode,
        "ops_mode": ops_mode,
        "map_plot": map_plot,
        "gantt_plot": gantt_plot,
        "heat_plot": heat_plot,
        "ops_plot": ops_plot,
        "venues_html": venues_html,
    }


def build_placeholder_page(page_id: str) -> None:
    page = NAV_PAGES_BY_ID[page_id]
    bullets_html = "".join(f"<li style='margin:7px 0; line-height:1.45;'>{item}</li>" for item in page["bullets"])
    gr.HTML(
        f'<div class="viz-card" style="max-width:640px;margin:24px auto;text-align:center;">'
        f'<div class="status-pill-ok" style="align-self:center;">{page["status_note"]}</div>'
        f'<h3 style="margin:6px 0 12px 0; color:#0F172A;">Planned: {page["title"]}</h3>'
        f'<ul style="display:inline-block;text-align:left;margin:0;padding-left:20px;color:#334155;">{bullets_html}</ul>'
        f"</div>"
    )
