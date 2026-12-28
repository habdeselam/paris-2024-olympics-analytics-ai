"""Executive Power BI–style theme, flush-top zero-scroll CSS, and HTML shell helpers."""

import html

import gradio as gr

CUSTOM_CSS = """
html, body {
    margin: 0 !important;
    padding: 0 !important;
    background: #F4F6F9 !important;
    font-family: "Segoe UI", Inter, -apple-system, BlinkMacSystemFont, sans-serif !important;
}

.gradio-container {
    width: 100% !important;
    max-width: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    background: #F4F6F9 !important;
    border: none !important;
    box-shadow: none !important;
}

.gradio-container .main,
.gradio-container .contain,
.gradio-container > .wrap,
.gradio-container .fillable {
    max-width: 100% !important;
    width: 100% !important;
    padding: 0 !important;
    margin: 0 !important;
    gap: 0 !important;
}

.app-shell {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: stretch !important;
    gap: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
    width: 100vw !important;
    max-width: 100vw !important;
    box-sizing: border-box !important;
}

@media (min-width: 900px) {
    html,
    body,
    .gradio-container,
    .gradio-container > .main,
    .gradio-container .contain,
    .gradio-container .fillable,
    .app-shell {
        height: 100vh !important;
        max-height: 100vh !important;
        overflow: hidden !important;
    }
    .side-nav {
        height: 100vh !important;
        overflow-y: auto !important;
    }
    .main-workspace {
        height: 100vh !important;
        max-height: 100vh !important;
        overflow: hidden !important;
    }
}

/* ---------- Slim Left Vertical Rail (174px) ---------- */
.side-nav {
    width: 174px !important;
    min-width: 174px !important;
    max-width: 174px !important;
    flex: 0 0 174px !important;
    background: #E7F0F2 !important;
    border-right: 1px solid #D3E1E5 !important;
    border-radius: 0 !important;
    padding: 10px 7px 10px 7px !important;
    display: flex !important;
    flex-direction: column !important;
    flex-wrap: nowrap !important;
    gap: 2px !important;
    box-shadow: none !important;
    box-sizing: border-box !important;
}

.side-nav > div,
.side-nav .block,
.side-nav .html-container,
.side-nav .prose {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
    min-height: 0 !important;
}

.nav-brand {
    padding: 0 6px 10px 6px;
    border-bottom: 1px solid #CBDADE;
    margin-bottom: 4px;
}

.nav-brand-kicker {
    font-size: 8.5px;
    font-weight: 800;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #0F5C6E;
    margin-bottom: 1px;
}

.nav-brand-title {
    margin: 0;
    font-size: 14px;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.15;
}

.nav-brand-sub {
    margin: 2px 0 0 0;
    font-size: 9.5px;
    color: #64748B;
}

.nav-section-label {
    font-size: 8.5px;
    font-weight: 800;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #475569;
    padding: 8px 7px 3px 7px;
}

.nav-section-divider {
    border-top: 1px solid #CBDADE;
    margin-top: 6px;
}

.side-nav button {
    border-radius: 3px !important;
    text-align: left !important;
    justify-content: flex-start !important;
    padding: 6px 9px !important;
    font-size: 11.5px !important;
    line-height: 1.2 !important;
    min-height: 0 !important;
    height: auto !important;
    box-shadow: none !important;
    width: 100% !important;
    transition: background 0.12s ease !important;
}

.side-nav button.secondary {
    background: transparent !important;
    color: #334155 !important;
    font-weight: 500 !important;
    border: 1px solid transparent !important;
    border-left: 3px solid transparent !important;
}

.side-nav button.secondary:hover {
    background: #DCE8EB !important;
    color: #0F172A !important;
}

.side-nav button.primary,
.side-nav button.nav-active,
.side-nav .nav-active button {
    background: #FFFFFF !important;
    color: #0F172A !important;
    font-weight: 700 !important;
    border: 1px solid #D3E1E5 !important;
    border-left: 3px solid #0F5C6E !important;
}

.nav-guide-wrap {
    margin-top: auto !important;
    padding-top: 8px !important;
}

.nav-guide {
    border-top: 1px solid #CBDADE;
    padding: 8px 5px 0 5px;
    font-size: 9px;
    line-height: 1.45;
    color: #475569;
}

.nav-guide-title {
    font-size: 8.5px;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #0F5C6E;
    margin-bottom: 3px;
}

/* ---------- Right Full-Viewport Workspace (Flush Top) ---------- */
.main-workspace {
    flex: 1 1 0% !important;
    width: calc(100% - 174px) !important;
    max-width: calc(100% - 174px) !important;
    min-width: 0 !important;
    background: #F4F6F9 !important;
    padding: 4px 10px 4px 10px !important;
    display: flex !important;
    flex-direction: column !important;
    flex-wrap: nowrap !important;
    gap: 4px !important;
    margin: 0 !important;
    box-sizing: border-box !important;
    overflow: hidden !important;
}

.main-workspace > div,
.main-workspace .html-container,
.main-workspace .prose {
    margin: 0 !important;
    padding: 0 !important;
    min-height: 0 !important;
}

/* Row 1: Flush-top Title + Scope Pill + Reset Button */
.title-row {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    justify-content: flex-start !important;
    gap: 8px !important;
    padding: 0 !important;
    margin: 0 !important;
    min-height: 22px !important;
    max-height: 24px !important;
    flex: 0 0 auto !important;
}

.title-text-wrap,
.scope-pill-wrap {
    flex: 0 0 auto !important;
    width: auto !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
}

.exec-title-wrap {
    display: flex;
    align-items: center;
    gap: 8px;
    min-width: 0;
}

.exec-title {
    margin: 0;
    font-size: 15px;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: #0F172A;
    line-height: 1.15;
    white-space: nowrap;
}

.scope-pill {
    display: inline-block;
    background: #E7F0F2;
    border: 1px solid #CBDADE;
    color: #0F5C6E;
    font-size: 9.5px;
    font-weight: 700;
    padding: 1px 7px;
    border-radius: 2px;
    white-space: nowrap;
}

.reset-slicer-btn {
    margin-left: auto !important;
    background: #FFFFFF !important;
    color: #334155 !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 3px !important;
    height: 22px !important;
    min-height: 22px !important;
    padding: 0 10px !important;
    font-size: 10.5px !important;
    font-weight: 600 !important;
    box-shadow: none !important;
    white-space: nowrap !important;
    flex: 0 0 auto !important;
}

.reset-slicer-btn:hover {
    background: #E7F0F2 !important;
    border-color: #0F5C6E !important;
    color: #0F172A !important;
}

/* Row 2: Dedicated Full-Width Slicer Bar (5 slicers, 100% visible) */
.slicers-row-wrap {
    flex: 0 0 auto !important;
    padding: 0 0 3px 0 !important;
    border-bottom: 1px solid #DCE4EC !important;
    margin: 0 !important;
}

.slicers-row {
    display: grid !important;
    grid-template-columns: minmax(0, 2fr) minmax(0, 2fr) minmax(0, 1.8fr) minmax(0, 1fr) minmax(0, 1fr) 150px !important;
    gap: 6px !important;
    align-items: end !important;
    width: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
}

.slicer-col {
    flex-wrap: nowrap !important;
    min-width: 0 !important;
    width: 100% !important;
    padding: 0 !important;
    margin: 0 !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

.slicers-row > div,
.slicers-row .block,
.slicers-row .form {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
    min-width: 0 !important;
}

.slicer-dd span[data-testid="block-info"],
.slicer-dd label > span,
.medal-slicer span[data-testid="block-info"],
.medal-slicer > span {
    display: block !important;
    background: transparent !important;
    color: #64748B !important;
    border: none !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    font-size: 8.5px !important;
    font-weight: 700 !important;
    letter-spacing: 0.06em !important;
    text-transform: uppercase !important;
    padding: 0 0 2px 1px !important;
    margin: 0 !important;
    line-height: 1.1 !important;
}

.slicer-dd .wrap-inner,
.slicer-dd .wrap {
    background: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 3px !important;
    min-height: 24px !important;
    max-height: 24px !important;
    overflow: hidden !important;
    padding: 0 6px !important;
    box-shadow: none !important;
    font-size: 11px !important;
}

.slicer-dd input {
    font-size: 10.5px !important;
    color: #0F172A !important;
    padding: 1px 0 !important;
    height: 20px !important;
}

.slicer-dd .token {
    background: #E7F0F2 !important;
    color: #0F172A !important;
    border: 1px solid #CBDADE !important;
    border-radius: 2px !important;
    font-size: 9.5px !important;
    padding: 0 4px !important;
    margin: 1px 2px 1px 0 !important;
}

.medal-slicer {
    overflow: visible !important;
}

.medal-slicer .wrap {
    display: flex !important;
    flex-wrap: nowrap !important;
    gap: 4px !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow: visible !important;
}

.medal-slicer label {
    background: #FFFFFF !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 3px !important;
    padding: 1px 5px !important;
    margin: 0 !important;
    height: 24px !important;
    display: inline-flex !important;
    align-items: center !important;
    gap: 3px !important;
    font-size: 10px !important;
    font-weight: 700 !important;
    color: #334155 !important;
    cursor: pointer !important;
    box-shadow: none !important;
    white-space: nowrap !important;
}

.medal-slicer label.selected {
    background: #E7F0F2 !important;
    border-color: #0F5C6E !important;
    color: #0F172A !important;
}

.medal-slicer input[type="checkbox"] {
    width: 11px !important;
    height: 11px !important;
    accent-color: #0F5C6E !important;
    margin: 0 !important;
}

/* ---------- Page Body & Zero-Overlap Bento Grid ---------- */
.page-body {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    display: flex !important;
    flex-direction: column !important;
    flex-wrap: nowrap !important;
    gap: 5px !important;
    padding: 0 !important;
    margin: 0 !important;
    overflow: hidden !important;
}

.page-body.page-inactive {
    display: none !important;
}

.page-body.page-active {
    display: flex !important;
}

.kpi-row-wrap {
    flex: 0 0 auto !important;
    padding: 0 !important;
    margin: 0 !important;
    background: transparent !important;
    border: none !important;
}

.viz-grid-row {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    gap: 6px !important;
    margin: 0 !important;
    padding: 0 !important;
    align-items: stretch !important;
    overflow: hidden !important;
}

.geo-top-row {
    flex: 104 1 0% !important;
}

.geo-bottom-row {
    flex: 100 1 0% !important;
}

.viz-card {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: 3px !important;
    padding: 3px 6px 2px 6px !important;
    margin: 0 !important;
    min-width: 0 !important;
    min-height: 0 !important;
    height: 100% !important;
    display: flex !important;
    flex-direction: column !important;
    flex-wrap: nowrap !important;
    gap: 0 !important;
    overflow: hidden !important;
    position: relative !important;
    box-shadow: none !important;
    box-sizing: border-box !important;
}

.viz-card > div:not(.card-header):not(.ath-search-row) {
    flex: 1 1 0% !important;
    width: 100% !important;
    max-width: 100% !important;
    min-width: 0 !important;
    min-height: 0 !important;
    height: 100% !important;
    display: flex !important;
    flex-direction: column !important;
    flex-wrap: nowrap !important;
    overflow: hidden !important;
}

.viz-card > div:not(.card-header):not(.ath-search-row) > div,
.viz-card [data-testid="plotly"],
.viz-card .stars-card-wrap .html-container,
.viz-card .stars-card-wrap .prose,
.viz-card .ath-card-wrap .html-container,
.viz-card .ath-card-wrap .prose,
.viz-card .results-card-wrap .html-container,
.viz-card .results-card-wrap .prose {
    flex: 1 1 0% !important;
    width: 100% !important;
    max-width: 100% !important;
    min-width: 0 !important;
    min-height: 0 !important;
    height: 100% !important;
    max-height: 100% !important;
    display: flex !important;
    flex-direction: column !important;
    overflow: hidden !important;
}

.card-header {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    justify-content: space-between !important;
    gap: 6px !important;
    padding: 0 2px 2px 2px !important;
    margin: 0 0 1px 0 !important;
    border-bottom: 1px solid #F1F5F9 !important;
    flex: 0 0 auto !important;
    min-height: 20px !important;
    width: 100% !important;
    box-sizing: border-box !important;
}

.card-header > .block,
.card-header > .html-container,
.card-header .prose {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
    min-height: 0 !important;
}

.card-title-wrap {
    flex: 1 1 0% !important;
    min-width: 0 !important;
}

.card-title {
    font-size: 11px;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.2;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.card-toggle {
    flex: 0 0 auto !important;
    width: auto !important;
    max-width: fit-content !important;
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    margin: 0 !important;
    box-shadow: none !important;
}

.card-toggle > span {
    display: none !important;
}

.card-toggle .wrap {
    display: flex !important;
    flex-wrap: nowrap !important;
    gap: 2px !important;
    margin: 0 !important;
    padding: 0 !important;
}

.card-toggle label {
    background: #F4F6F9 !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 2px !important;
    padding: 1px 5px !important;
    font-size: 8.6px !important;
    font-weight: 600 !important;
    color: #475569 !important;
    margin: 0 !important;
    line-height: 1.25 !important;
    box-shadow: none !important;
    cursor: pointer !important;
    white-space: nowrap !important;
}

.card-toggle label.selected {
    background: #0F5C6E !important;
    border-color: #0F5C6E !important;
    color: #FFFFFF !important;
}

.card-toggle input[type="radio"] {
    display: none !important;
}

.viz-card .plot-container,
.viz-card .js-plotly-plot {
    width: 100% !important;
    max-width: 100% !important;
    min-width: 0 !important;
    box-sizing: border-box !important;
}

.card-header .card-title-wrap {
    flex: 1 1 auto !important;
    width: auto !important;
    min-width: 0 !important;
}

.card-header .card-toggle {
    flex: 0 0 auto !important;
    width: auto !important;
    max-width: fit-content !important;
}

.viz-card > .plot-container,
.viz-card .plot-wrap {
    flex: 1 1 0% !important;
    min-height: 0 !important;
}

.viz-card .block,
.viz-card .plot-container,
.viz-card .js-plotly-plot {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
}

/* Hide Plotly floating toolbar icons */
.viz-card .modebar,
.viz-card .modebar-container {
    display: none !important;
}

/* ---------- Layout A: 3-Panel Hero Grid ---------- */
.hero-layout-row {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    gap: 6px !important;
    margin: 0 !important;
    padding: 0 !important;
    align-items: stretch !important;
    overflow: hidden !important;
}

.hero-left-col {
    height: 100% !important;
    min-height: 0 !important;
    display: flex !important;
    flex-direction: column !important;
    flex-wrap: nowrap !important;
    gap: 0 !important;
    min-width: 0 !important;
    margin: 0 !important;
    padding: 3px 6px 2px 6px !important;
}

.hero-right-col {
    height: 100% !important;
    min-height: 0 !important;
    display: flex !important;
    flex-direction: column !important;
    flex-wrap: nowrap !important;
    gap: 6px !important;
    min-width: 0 !important;
    margin: 0 !important;
    padding: 0 !important;
}

.hero-right-top {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    height: auto !important;
    flex-wrap: nowrap !important;
    overflow: hidden !important;
}

.hero-right-bottom {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    gap: 6px !important;
    margin: 0 !important;
    padding: 0 !important;
    align-items: stretch !important;
    overflow: hidden !important;
}

.hero-right-bottom > .viz-card {
    height: 100% !important;
    min-height: 0 !important;
}

/* ---------- Compact Power BI Top Multi-Medal Stars Table ---------- */
.stars-card-wrap,
.results-card-wrap {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    width: 100% !important;
    overflow: hidden !important;
}

.stars-card {
    background: #FFFFFF;
    padding: 2px 3px 0 3px;
    flex: 1 1 0%;
    min-height: 0;
    box-sizing: border-box;
    display: flex;
    flex-direction: column;
    overflow-y: auto;
    font-family: "Segoe UI", Inter, sans-serif;
}

.stars-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 9.6px;
    table-layout: fixed;
}

.stars-table th {
    font-size: 8px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748B;
    text-align: left;
    padding: 2px 2px 3px 2px;
    border-bottom: 1px solid #E2E8F0;
}

.stars-table th.num,
.stars-table td.num {
    text-align: center;
    font-variant-numeric: tabular-nums;
}

.stars-table td {
    padding: 3px 2px;
    border-bottom: 1px solid #F1F5F9;
    color: #1E293B;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.stars-table th:nth-child(1) { width: 16px; }
.stars-table th:nth-child(2) { width: 37%; }
.stars-table th:nth-child(3) { width: 30px; }
.stars-table th:nth-child(4) { width: 24%; }
.stars-table th:nth-child(5),
.stars-table th:nth-child(6),
.stars-table th:nth-child(7) { width: 20px; }
.stars-table th:nth-child(8) { width: 24px; }

.stars-table td.ath-name { font-weight: 600; color: #0F172A; }
.stars-table td.noc { font-weight: 600; color: #475569; font-size: 9px; }
.stars-table td.sport { color: #64748B; font-size: 9px; }
.stars-table td.muted { color: #94A3B8; }
.stars-table td.tot { font-weight: 800; color: #0F172A; }

.m-pill {
    display: inline-block;
    min-width: 15px;
    padding: 0 3px;
    border-radius: 2px;
    font-size: 9px;
    font-weight: 700;
    line-height: 15px;
}

.m-g { background: rgba(197, 155, 39, 0.16); color: #8A6A10; }
.m-s { background: rgba(148, 163, 184, 0.22); color: #475569; }
.m-b { background: rgba(161, 94, 43, 0.16); color: #7C4319; }

/* Slim inline chart toggles (top-right inside Standings, Daily & Donut cards) */
.inline-sort-toggle {
    position: absolute !important;
    top: 5px !important;
    right: 8px !important;
    z-index: 15 !important;
    width: auto !important;
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    margin: 0 !important;
}

.inline-sort-toggle > span {
    display: none !important;
}

.inline-sort-toggle .wrap {
    display: flex !important;
    gap: 2px !important;
    margin: 0 !important;
    padding: 0 !important;
}

.inline-sort-toggle label {
    background: #F4F6F9 !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 2px !important;
    padding: 1px 6px !important;
    font-size: 9px !important;
    font-weight: 600 !important;
    color: #475569 !important;
    margin: 0 !important;
    box-shadow: none !important;
    cursor: pointer !important;
}

.inline-sort-toggle label.selected {
    background: #0F5C6E !important;
    border-color: #0F5C6E !important;
    color: #FFFFFF !important;
}

.inline-sort-toggle input[type="radio"] {
    display: none !important;
}

.placeholder-card {
    background: #FFFFFF;
    border: 1px dashed #CBD5E1;
    border-radius: 4px;
    padding: 36px 28px;
    text-align: center;
    color: #475569;
    margin-top: 10px;
}

/* ---------- Tab 3: Athlete Search & Profile Card ---------- */
.ath-search-row {
    display: flex !important;
    flex-direction: row !important;
    align-items: center !important;
    gap: 5px !important;
    margin: 1px 0 3px 0 !important;
    padding: 0 !important;
    flex: 0 0 auto !important;
}

.ath-search-row .block,
.ath-search-row .form {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
    min-width: 0 !important;
}

.ath-search-box input,
.ath-picker-dd .wrap-inner,
.ath-picker-dd .wrap {
    background: #F8FAFC !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 3px !important;
    min-height: 23px !important;
    max-height: 23px !important;
    height: 23px !important;
    font-size: 10px !important;
    padding: 0 6px !important;
    box-shadow: none !important;
}

.ath-card-wrap {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    overflow: hidden !important;
}

.ath-card {
    background: #FFFFFF;
    padding: 3px 5px;
    height: 100%;
    box-sizing: border-box;
    display: flex;
    flex-direction: column;
    gap: 3px;
    overflow-y: auto;
    font-family: "Segoe UI", Inter, sans-serif;
}

.ath-empty {
    font-size: 11px;
    color: #64748B;
    text-align: center;
    padding: 30px 10px;
}

.ath-head {
    display: flex;
    align-items: center;
    gap: 7px;
    border-bottom: 1px solid #EEF2F6;
    padding-bottom: 3px;
}

.ath-avatar {
    width: 28px;
    height: 28px;
    border-radius: 50%;
    color: #FFFFFF;
    font-size: 11px;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    flex: 0 0 28px;
    letter-spacing: 0.03em;
}

.ath-id {
    flex: 1 1 0%;
    min-width: 0;
}

.ath-name {
    font-size: 12.5px;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.15;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.ath-sub {
    font-size: 9.5px;
    color: #64748B;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.ath-medals {
    display: flex;
    gap: 3px;
    flex: 0 0 auto;
}

.ath-rank-badge {
    font-size: 9px;
    font-weight: 700;
    color: #475569;
    background: #F1F5F9;
    border: 1px solid #E2E8F0;
    border-radius: 2px;
    padding: 1px 5px;
    white-space: nowrap;
}

.ath-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 3px;
}

.ath-pill {
    font-size: 8.5px;
    font-weight: 700;
    padding: 1px 5px;
    border-radius: 2px;
    letter-spacing: 0.02em;
}

.ath-pill-warn { background: rgba(185, 28, 28, 0.12); color: #991B1B; }
.ath-pill-teal { background: rgba(15, 92, 110, 0.12); color: #0F5C6E; }
.ath-pill-slate { background: #F1F5F9; color: #334155; }

.ath-meta-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 3px 8px;
}

.ath-meta-item {
    min-width: 0;
}

.ath-meta-lbl {
    font-size: 8px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #64748B;
    line-height: 1.1;
}

.ath-meta-val {
    font-size: 9.4px;
    line-height: 1.22;
    color: #0F172A;
    font-weight: 500;
    white-space: normal;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
}

.ath-bio {
    margin-top: auto;
    font-size: 9px;
    line-height: 1.25;
    color: #334155;
    background: #F8FAFC;
    border-left: 2.5px solid #0F5C6E;
    padding: 3px 5px;
}

.ath-bio-lbl {
    font-weight: 700;
    color: #0F5C6E;
}

/* ---------- Tab 4: Stage Results Drill-Down Table ---------- */
.results-card {
    background: #FFFFFF;
    padding: 1px 2px 0 2px;
    flex: 1 1 0%;
    min-height: 0;
    height: 100%;
    overflow: hidden;
    box-sizing: border-box;
    display: flex;
    flex-direction: column;
    font-family: "Segoe UI", Inter, sans-serif;
}

.results-meta {
    font-size: 8.5px;
    color: #64748B;
    padding: 0 2px 2px 2px;
    flex: 0 0 auto;
}

.results-scroll {
    flex: 1 1 0%;
    min-height: 0;
    overflow-y: auto;
    overflow-x: hidden;
    max-height: none;
}

.results-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 9px;
    table-layout: fixed;
}

.results-table thead th {
    position: sticky;
    top: 0;
    background: #FFFFFF;
    font-size: 7.8px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748B;
    text-align: left;
    padding: 2px 2px 3px 2px;
    border-bottom: 1px solid #E2E8F0;
    z-index: 2;
}

.results-table th.num,
.results-table td.num {
    text-align: center;
    font-variant-numeric: tabular-nums;
}

.results-table td {
    padding: 2.5px 2px;
    border-bottom: 1px solid #F1F5F9;
    color: #1E293B;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.results-table th:nth-child(1) { width: 15%; }
.results-table th:nth-child(2) { width: 20%; }
.results-table th:nth-child(3) { width: 13%; }
.results-table th:nth-child(4) { width: 24%; }
.results-table th:nth-child(5) { width: 32px; }
.results-table th:nth-child(6) { width: 30px; }
.results-table th:nth-child(7) { width: 12%; }
.results-table th:nth-child(8) { width: 30px; }

.results-table td.r-sport { font-weight: 600; color: #0F5C6E; }
.results-table td.r-part { font-weight: 600; color: #0F172A; }
.results-table td.r-noc { font-weight: 600; color: #475569; font-size: 8.6px; }
.results-table td.r-muted, .r-muted { color: #94A3B8; }

.r-pill {
    display: inline-block;
    min-width: 18px;
    padding: 0 3px;
    border-radius: 2px;
    font-size: 8px;
    font-weight: 700;
    line-height: 13px;
}

.r-g { background: rgba(197, 155, 39, 0.18); color: #8A6A10; }
.r-s { background: rgba(148, 163, 184, 0.24); color: #475569; }
.r-b { background: rgba(161, 94, 43, 0.18); color: #7C4319; }
.r-w { background: rgba(15, 92, 110, 0.14); color: #0F5C6E; }
.r-irm { background: rgba(185, 28, 28, 0.14); color: #991B1B; }
.r-q { background: rgba(30, 41, 59, 0.12); color: #1E293B; }

footer {
    display: none !important;
}

@media (max-width: 899px) {
    html,
    body,
    .gradio-container,
    .app-shell,
    .main-workspace,
    .page-body {
        height: auto !important;
        max-height: none !important;
        overflow: visible !important;
    }
    .app-shell {
        flex-direction: column !important;
        width: 100% !important;
    }
    .side-nav {
        width: 100% !important;
        max-width: 100% !important;
        min-width: 0 !important;
        flex: none !important;
    }
    .main-workspace {
        width: 100% !important;
        max-width: 100% !important;
    }
    .viz-card {
        min-height: 290px !important;
        height: auto !important;
    }
    .slicers-row {
        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    }
}
"""


def build_gradio_theme() -> gr.themes.Base:
    """Minimal neutral base theme without rounded pastel-blue pills."""
    return gr.themes.Base(
        primary_hue=gr.themes.colors.slate,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_none,
        spacing_size=gr.themes.sizes.spacing_sm,
    ).set(
        body_background_fill="#F4F6F9",
        block_background_fill="#FFFFFF",
        block_border_color="#E2E8F0",
        block_border_width="0px",
        block_label_background_fill="transparent",
        block_label_text_color="#64748B",
        block_label_text_size="9px",
        block_shadow="none",
        checkbox_background_color_selected="#0F5C6E",
        checkbox_border_color_selected="#0F5C6E",
        input_background_fill="#FFFFFF",
        input_border_color="#CBD5E1",
        input_border_width="1px",
        input_radius="3px",
        button_primary_background_fill="#0F5C6E",
        button_primary_text_color="#FFFFFF",
    )


def build_sidebar_brand_html() -> str:
    """Clean editorial brand block at top of the slim left rail."""
    return """
    <div class="nav-brand">
        <div class="nav-brand-kicker">Paris 2024 Studio</div>
        <p class="nav-brand-title">Olympic Monitor</p>
        <p class="nav-brand-sub">206 NOCs | 45 Sports</p>
    </div>
    """


def build_sidebar_footer_html() -> str:
    """Compact data & reading guide anchored to bottom of left rail."""
    return """
    <div class="nav-guide">
        <div class="nav-guide-title">Data &amp; Reading Guide</div>
        &bull; 11,113 athletes &middot; 1,044 medals<br/>
        &bull; 21,316 stage results<br/>
        &bull; Event-level medal grain<br/>
        &bull; W&amp;B: <code>v3-step1-final</code>
    </div>
    """


def build_page_header_html(title: str, scope_label: str = "") -> str:
    """Flush-top single-line page title (no redundant subtitle) + optional scope pill."""
    safe_title = html.escape(title)
    pill_html = (
        f'<span class="scope-pill">{html.escape(scope_label)}</span>'
        if scope_label
        else ""
    )
    return (
        '<div class="exec-title-wrap">'
        f'<h1 class="exec-title">{safe_title} &mdash; Paris 2024 Olympic Games</h1>'
        f"{pill_html}"
        "</div>"
    )
