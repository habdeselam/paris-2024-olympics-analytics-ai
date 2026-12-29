"""Editorial-analytics theme, responsive collapsible shell CSS, and HTML helpers."""

import html

import gradio as gr

from src.ui.chart_theme import configure_matplotlib_theme

CUSTOM_CSS = """
:root {
    color-scheme: light !important;
    --bg-canvas: #F6F7F9;
    --bg-surface: #FFFFFF;
    --bg-subtle: #F8FAFC;
    --bg-muted: #F1F5F9;
    --border-subtle: #E2E8F0;
    --border-strong: #CBD5E1;
    --ink-primary: #0F172A;
    --ink-secondary: #334155;
    --ink-muted: #64748B;
    --brand-primary: #0F5C6E;
    --brand-primary-dark: #0B4654;
    --brand-primary-tint: rgba(15, 92, 110, 0.09);
    --accent-gold: #C59B27;
    --accent-gold-ink: #85630D;
    --accent-gold-tint: rgba(197, 155, 39, 0.14);
    --radius-card: 12px;
    --radius-panel: 10px;
    --radius-control: 8px;
    --shadow-card: 0 1px 2px rgba(15, 23, 42, 0.04), 0 4px 12px -4px rgba(15, 23, 42, 0.05);
    --shadow-popover: 0 12px 28px -6px rgba(15, 23, 42, 0.14);
    --font-sans: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    --font-mono: "JetBrains Mono", ui-monospace, SFMono-Regular, Consolas, monospace;
}

html, body {
    margin: 0 !important;
    padding: 0 !important;
    background: var(--bg-canvas) !important;
    color: var(--ink-primary) !important;
    font-family: var(--font-sans) !important;
    font-feature-settings: "cv02", "cv03", "cv04", "cv11";
    -webkit-font-smoothing: antialiased;
}

.gradio-container {
    width: 100% !important;
    max-width: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    background: var(--bg-canvas) !important;
    border: none !important;
    box-shadow: none !important;
    font-family: var(--font-sans) !important;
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
    width: 100% !important;
    max-width: 100vw !important;
    min-height: 100vh !important;
    box-sizing: border-box !important;
    overflow-x: hidden !important;
}

@media (min-width: 1024px) and (min-height: 780px) {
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

/* ---------- Collapsible Left Navigation Sidebar (214px) ---------- */
.side-nav {
    width: 214px !important;
    min-width: 214px !important;
    max-width: 214px !important;
    flex: 0 0 214px !important;
    background: var(--bg-surface) !important;
    border-right: 1px solid var(--border-subtle) !important;
    border-radius: 0 !important;
    padding: 14px 10px 14px 10px !important;
    display: flex !important;
    flex-direction: column !important;
    flex-wrap: nowrap !important;
    gap: 3px !important;
    box-shadow: none !important;
    box-sizing: border-box !important;
    transition: width 200ms ease, min-width 200ms ease, max-width 200ms ease, padding 200ms ease, opacity 160ms ease !important;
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
    padding: 2px 8px 12px 8px;
    border-bottom: 1px solid #EDF2F7;
    margin-bottom: 4px;
}

.nav-brand-rings {
    display: flex;
    align-items: center;
    gap: 4px;
    margin-bottom: 8px;
}

.nav-dot {
    width: 5px;
    height: 5px;
    border-radius: 999px;
    display: inline-block;
}

.nav-dot-teal { background: #0F5C6E; }
.nav-dot-gold { background: #C59B27; }
.nav-dot-slate { background: #334155; }
.nav-dot-steel { background: #3B7A9E; }
.nav-dot-bronze { background: #A15E2B; }

.nav-brand-kicker {
    font-size: 9.5px;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--brand-primary);
    margin-bottom: 2px;
}

.nav-brand-title {
    margin: 0;
    font-size: 15.5px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--ink-primary);
    line-height: 1.15;
}

.nav-brand-sub {
    margin: 3px 0 0 0;
    font-size: 11px;
    color: var(--ink-muted);
    font-variant-numeric: tabular-nums;
}

.nav-section-label {
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--ink-muted);
    padding: 12px 10px 4px 10px;
}

.nav-section-divider {
    border-top: 1px solid #EDF2F7;
    margin-top: 10px;
    padding-top: 12px;
}

.side-nav button {
    border-radius: 8px !important;
    text-align: left !important;
    justify-content: flex-start !important;
    padding: 8px 11px !important;
    font-size: 12.5px !important;
    font-weight: 500 !important;
    line-height: 1.25 !important;
    min-height: 0 !important;
    height: auto !important;
    box-shadow: none !important;
    width: 100% !important;
    color: var(--ink-secondary) !important;
    border: 1px solid transparent !important;
    transition: background 140ms ease, color 140ms ease, border-color 140ms ease, box-shadow 140ms ease !important;
}

.side-nav button.secondary {
    background: transparent !important;
    color: var(--ink-secondary) !important;
}

.side-nav button.secondary:hover {
    background: var(--bg-muted) !important;
    color: var(--ink-primary) !important;
}

.side-nav button:focus-visible {
    outline: 2px solid var(--brand-primary) !important;
    outline-offset: 1px !important;
}

.side-nav button.primary,
.side-nav button.nav-active,
.side-nav .nav-active button {
    background: var(--brand-primary-tint) !important;
    color: #0F4C5C !important;
    font-weight: 600 !important;
    border: 1px solid rgba(15, 92, 110, 0.16) !important;
    box-shadow: inset 3px 0 0 var(--brand-primary) !important;
}

.nav-guide-wrap {
    margin-top: auto !important;
    padding-top: 12px !important;
}

.nav-guide {
    background: var(--bg-subtle);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-panel);
    padding: 10px 11px;
    font-size: 10.5px;
    line-height: 1.45;
    color: var(--ink-secondary);
}

.nav-guide-title {
    font-size: 9.5px;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: var(--brand-primary);
    margin-bottom: 7px;
}

.nav-guide-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    padding: 2px 0;
    font-size: 10.5px;
    border-bottom: 1px solid rgba(226, 232, 240, 0.65);
}

.nav-guide-row:last-child {
    border-bottom: none;
    padding-bottom: 0;
}

.nav-guide-key {
    color: var(--ink-muted);
    font-weight: 500;
}

.nav-guide-val {
    color: var(--ink-primary);
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    text-align: right;
}

.nav-guide code {
    font-family: var(--font-mono);
    font-size: 9.5px;
    font-weight: 500;
    color: #0F4C5C;
    background: var(--brand-primary-tint);
    border: 1px solid rgba(15, 92, 110, 0.16);
    border-radius: 5px;
    padding: 1px 5px;
}

/* Desktop collapsed sidebar */
@media (min-width: 960px) {
    .app-shell.sidebar-collapsed .side-nav {
        width: 0 !important;
        min-width: 0 !important;
        max-width: 0 !important;
        flex: 0 0 0px !important;
        padding: 0 !important;
        border-right: none !important;
        opacity: 0 !important;
        overflow: hidden !important;
        pointer-events: none !important;
    }
    .app-shell.sidebar-collapsed .main-workspace {
        width: 100% !important;
        max-width: 100% !important;
    }
}

/* ---------- Main Workspace ---------- */
.main-workspace {
    flex: 1 1 0% !important;
    width: calc(100% - 214px) !important;
    max-width: calc(100% - 214px) !important;
    min-width: 0 !important;
    background: var(--bg-canvas) !important;
    padding: 10px 14px 12px 14px !important;
    display: flex !important;
    flex-direction: column !important;
    flex-wrap: nowrap !important;
    gap: 10px !important;
    margin: 0 !important;
    box-sizing: border-box !important;
    overflow-x: hidden !important;
    transition: width 200ms ease, max-width 200ms ease !important;
}

.main-workspace > div,
.main-workspace .html-container,
.main-workspace .prose {
    margin: 0 !important;
    padding: 0 !important;
    min-height: 0 !important;
}

/* Row 1: Header + Sidebar Toggle + Scope Pill + Reset Button */
.title-row {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    justify-content: flex-start !important;
    gap: 10px !important;
    padding: 0 !important;
    margin: 0 !important;
    min-height: 34px !important;
    flex: 0 0 auto !important;
}

.title-text-wrap,
.scope-pill-wrap {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: 0 !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
}

.title-text-wrap {
    min-width: 0 !important;
    flex: 0 1 auto !important;
}

.exec-header-left {
    display: flex;
    align-items: center;
    gap: 10px;
    min-width: 0;
}

.sidebar-toggle-btn {
    width: 30px;
    height: 30px;
    flex: 0 0 30px;
    border-radius: var(--radius-control);
    border: 1px solid var(--border-subtle);
    background: var(--bg-surface);
    color: #334155 !important;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    cursor: pointer;
    padding: 0;
    opacity: 1 !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    transition: background 140ms ease, border-color 140ms ease, color 140ms ease;
}

.sidebar-toggle-btn svg,
.sidebar-toggle-btn svg rect {
    fill: #334155 !important;
    opacity: 1 !important;
}

.sidebar-toggle-btn:hover {
    background: var(--bg-muted);
    border-color: var(--brand-primary);
    color: var(--brand-primary) !important;
}

.sidebar-toggle-btn:hover svg,
.sidebar-toggle-btn:hover svg rect {
    fill: var(--brand-primary) !important;
}

.sidebar-toggle-btn:focus-visible {
    outline: 2px solid var(--brand-primary);
    outline-offset: 1px;
}

.exec-title-wrap {
    display: flex;
    align-items: center;
    gap: 8px;
    min-width: 0;
}

.exec-title {
    margin: 0;
    font-size: 17px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--ink-primary);
    line-height: 1.2;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.scope-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(15, 92, 110, 0.08);
    border: 1px solid rgba(15, 92, 110, 0.18);
    color: #0F4C5C;
    font-size: 11px;
    font-weight: 600;
    padding: 3px 10px;
    border-radius: 999px;
    white-space: nowrap;
    max-width: 280px;
    overflow: hidden;
    text-overflow: ellipsis;
}

.scope-pill::before {
    content: "";
    width: 6px;
    height: 6px;
    border-radius: 999px;
    background: var(--brand-primary);
    flex: 0 0 6px;
}

.reset-slicer-btn {
    margin-left: auto !important;
    background: var(--bg-surface) !important;
    color: var(--ink-secondary) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: var(--radius-control) !important;
    height: 30px !important;
    min-height: 30px !important;
    padding: 0 12px !important;
    font-size: 11.5px !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04) !important;
    white-space: nowrap !important;
    flex: 0 0 auto !important;
    transition: background 140ms ease, border-color 140ms ease, color 140ms ease !important;
}

.reset-slicer-btn:hover {
    background: var(--bg-subtle) !important;
    border-color: var(--brand-primary) !important;
    color: var(--brand-primary) !important;
}

/* ---------- Row 2: Elevated Full-Width Filter Toolbar ---------- */
.slicers-row-wrap {
    flex: 0 0 auto !important;
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: var(--radius-card) !important;
    padding: 8px 12px !important;
    margin: 0 !important;
    box-shadow: var(--shadow-card) !important;
    position: relative !important;
    z-index: 30 !important;
    overflow: visible !important;
}

.slicers-row {
    display: grid !important;
    grid-template-columns: minmax(0, 1.9fr) minmax(0, 1.9fr) minmax(0, 1.6fr) minmax(0, 1.05fr) minmax(0, 1.05fr) auto !important;
    gap: 8px !important;
    align-items: end !important;
    width: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    overflow: visible !important;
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
    overflow: visible !important;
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
    overflow: visible !important;
}

.slicer-dd,
.slicer-dd .wrap,
.medal-slicer {
    overflow: visible !important;
    max-height: none !important;
}

.slicer-dd span[data-testid="block-info"],
.slicer-dd label > span,
.medal-slicer span[data-testid="block-info"],
.medal-slicer > span {
    display: block !important;
    background: transparent !important;
    color: var(--ink-muted) !important;
    border: none !important;
    border-radius: 0 !important;
    box-shadow: none !important;
    font-size: 9.5px !important;
    font-weight: 600 !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
    padding: 0 0 4px 2px !important;
    margin: 0 !important;
    line-height: 1.1 !important;
    white-space: nowrap !important;
}

.slicer-dd .wrap {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    position: relative !important;
}

.slicer-dd .wrap-inner {
    background: var(--bg-subtle) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: var(--radius-control) !important;
    min-height: 32px !important;
    height: auto !important;
    padding: 2px 8px !important;
    box-shadow: none !important;
    display: flex !important;
    flex-wrap: wrap !important;
    align-items: center !important;
    gap: 3px !important;
    font-size: 12px !important;
    transition: border-color 140ms ease, box-shadow 140ms ease, background 140ms ease !important;
    box-sizing: border-box !important;
}

.slicer-dd .wrap-inner:focus-within {
    background: var(--bg-surface) !important;
    border-color: var(--brand-primary) !important;
    box-shadow: 0 0 0 3px rgba(15, 92, 110, 0.12) !important;
}

.slicer-dd input {
    font-size: 12px !important;
    line-height: 1.3 !important;
    color: var(--ink-primary) !important;
    padding: 0 2px !important;
    height: 24px !important;
    min-height: 24px !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

.slicer-dd .token {
    background: var(--brand-primary-tint) !important;
    color: #0F4C5C !important;
    border: 1px solid rgba(15, 92, 110, 0.18) !important;
    border-radius: 6px !important;
    font-size: 11px !important;
    font-weight: 500 !important;
    padding: 1px 6px !important;
    margin: 1px 2px 1px 0 !important;
    line-height: 1.35 !important;
}

.slicer-dd ul.options,
.slicer-dd [role="listbox"] {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: var(--radius-panel) !important;
    box-shadow: var(--shadow-popover) !important;
    z-index: 80 !important;
    margin-top: 4px !important;
    padding: 4px !important;
}

.slicer-dd ul.options li,
.slicer-dd [role="option"],
.ath-picker-dd ul.options li,
.ath-picker-dd [role="option"] {
    border-radius: 6px !important;
    font-size: 12px !important;
    color: #334155 !important;
    background: transparent !important;
    padding: 6px 8px !important;
}

.slicer-dd ul.options li:hover,
.slicer-dd ul.options li.active,
.slicer-dd ul.options li.selected,
.slicer-dd [role="option"]:hover,
.slicer-dd [role="option"][aria-selected="true"],
.ath-picker-dd ul.options li:hover,
.ath-picker-dd ul.options li.active,
.ath-picker-dd ul.options li.selected,
.ath-picker-dd [role="option"]:hover,
.ath-picker-dd [role="option"][aria-selected="true"] {
    background: rgba(15, 92, 110, 0.10) !important;
    color: #0F4C5C !important;
    font-weight: 500 !important;
}

/* ---------- Medal G / S / B Segmented Control ---------- */
.medal-slicer .wrap {
    display: inline-flex !important;
    flex-wrap: nowrap !important;
    align-items: center !important;
    gap: 2px !important;
    height: 32px !important;
    padding: 2px !important;
    margin: 0 !important;
    background: var(--bg-muted) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: var(--radius-control) !important;
    box-sizing: border-box !important;
    overflow: visible !important;
}

.medal-slicer label {
    position: relative !important;
    height: 26px !important;
    min-width: 38px !important;
    padding: 0 9px !important;
    margin: 0 !important;
    border-radius: 6px !important;
    border: 1px solid transparent !important;
    background: transparent !important;
    color: var(--ink-muted) !important;
    font-size: 11.5px !important;
    font-weight: 700 !important;
    font-variant-numeric: tabular-nums !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    gap: 5px !important;
    cursor: pointer !important;
    box-shadow: none !important;
    white-space: nowrap !important;
    transition: all 140ms ease !important;
    box-sizing: border-box !important;
}

.medal-slicer label:hover {
    color: var(--ink-primary) !important;
    background: rgba(255, 255, 255, 0.6) !important;
}

.medal-slicer label:focus-within {
    outline: 2px solid var(--brand-primary) !important;
    outline-offset: 1px !important;
}

.medal-slicer label::before {
    content: "";
    width: 7px;
    height: 7px;
    border-radius: 999px;
    flex: 0 0 7px;
    opacity: 0.45;
    transition: opacity 140ms ease;
}

.medal-slicer label:nth-of-type(1)::before { background: #C59B27; }
.medal-slicer label:nth-of-type(2)::before { background: #94A3B8; }
.medal-slicer label:nth-of-type(3)::before { background: #A15E2B; }

.medal-slicer label.selected::before,
.medal-slicer label:has(input:checked)::before {
    opacity: 1;
}

.medal-slicer label:nth-of-type(1).selected,
.medal-slicer label:nth-of-type(1):has(input:checked) {
    background: #FFFFFF !important;
    border-color: rgba(197, 155, 39, 0.45) !important;
    color: #7A5A0B !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08) !important;
}

.medal-slicer label:nth-of-type(2).selected,
.medal-slicer label:nth-of-type(2):has(input:checked) {
    background: #FFFFFF !important;
    border-color: #CBD5E1 !important;
    color: #334155 !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08) !important;
}

.medal-slicer label:nth-of-type(3).selected,
.medal-slicer label:nth-of-type(3):has(input:checked) {
    background: #FFFFFF !important;
    border-color: rgba(161, 94, 43, 0.40) !important;
    color: #7C4319 !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08) !important;
}

.medal-slicer input[type="checkbox"] {
    position: absolute !important;
    opacity: 0 !important;
    width: 0 !important;
    height: 0 !important;
    margin: 0 !important;
    pointer-events: none !important;
}

/* ---------- Page Body & Elevated Bento Grid ---------- */
.page-body {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    display: flex !important;
    flex-direction: column !important;
    flex-wrap: nowrap !important;
    gap: 10px !important;
    padding: 0 !important;
    margin: 0 !important;
    overflow: hidden !important;
    position: relative !important;
    z-index: 1 !important;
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
    box-shadow: none !important;
}

/* ---------- Unified Editorial KPI Cards ---------- */
.kpi-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 10px;
    margin: 0;
    font-family: var(--font-sans);
}

.kpi-card {
    background: var(--bg-surface);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-card);
    padding: 9px 13px;
    box-shadow: var(--shadow-card);
    display: flex;
    flex-direction: column;
    gap: 3px;
    min-width: 0;
    box-sizing: border-box;
}

.kpi-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    min-width: 0;
}

.kpi-label {
    font-size: 10.5px;
    font-weight: 600;
    color: var(--ink-muted);
    letter-spacing: 0.01em;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.kpi-chip {
    font-size: 9.5px;
    font-weight: 600;
    padding: 1px 7px;
    border-radius: 999px;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
    font-family: var(--font-mono);
    flex: 0 0 auto;
    line-height: 1.4;
}

.kpi-chip--neutral { background: #F1F5F9; color: #475569; }
.kpi-chip--teal { background: rgba(15, 92, 110, 0.09); color: #0F5C6E; }
.kpi-chip--gold { background: rgba(197, 155, 39, 0.14); color: #85630D; }
.kpi-chip--alert { background: rgba(185, 28, 28, 0.10); color: #991B1B; }

.kpi-value {
    font-size: 21px;
    font-weight: 700;
    line-height: 1.15;
    letter-spacing: -0.025em;
    color: var(--ink-primary);
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.kpi-sub {
    font-size: 10.5px;
    color: var(--ink-muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
    font-variant-numeric: tabular-nums;
}

/* ---------- Chart Grid & Cards ---------- */
.viz-grid-row {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    gap: 10px !important;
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
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: var(--radius-card) !important;
    padding: 10px 12px 8px 12px !important;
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
    box-shadow: var(--shadow-card) !important;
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
    gap: 8px !important;
    padding: 0 2px 7px 2px !important;
    margin: 0 0 4px 0 !important;
    border-bottom: 1px solid #F1F5F9 !important;
    flex: 0 0 auto !important;
    min-height: 26px !important;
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
    flex: 1 1 auto !important;
    width: auto !important;
    min-width: 0 !important;
}

.card-title {
    font-size: 12.5px;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: var(--ink-primary);
    line-height: 1.25;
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
    padding: 2px !important;
    background: var(--bg-muted) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 7px !important;
}

.card-toggle label {
    background: transparent !important;
    border: 1px solid transparent !important;
    border-radius: 5px !important;
    padding: 2px 8px !important;
    font-size: 10.5px !important;
    font-weight: 500 !important;
    color: var(--ink-muted) !important;
    margin: 0 !important;
    line-height: 1.3 !important;
    box-shadow: none !important;
    cursor: pointer !important;
    white-space: nowrap !important;
    transition: all 140ms ease !important;
}

.card-toggle label:hover {
    color: var(--ink-primary) !important;
}

.card-toggle label.selected,
.card-toggle label:has(input:checked) {
    background: #FFFFFF !important;
    border-color: var(--border-subtle) !important;
    color: #0F4C5C !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.06) !important;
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
    gap: 10px !important;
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
    padding: 10px 12px 8px 12px !important;
}

.hero-right-col {
    height: 100% !important;
    min-height: 0 !important;
    display: flex !important;
    flex-direction: column !important;
    flex-wrap: nowrap !important;
    gap: 10px !important;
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
    gap: 10px !important;
    margin: 0 !important;
    padding: 0 !important;
    align-items: stretch !important;
    overflow: hidden !important;
}

.hero-right-bottom > .viz-card {
    height: 100% !important;
    min-height: 0 !important;
}

/* ---------- Tables & gr.Dataframe Parity ---------- */
.stars-card-wrap,
.results-card-wrap {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    width: 100% !important;
    overflow: hidden !important;
}

.stars-card,
.results-card {
    background: transparent;
    padding: 0;
    flex: 1 1 0%;
    min-height: 0;
    height: 100%;
    box-sizing: border-box;
    display: flex;
    flex-direction: column;
    overflow: hidden;
    font-family: var(--font-sans);
}

.stars-scroll,
.results-scroll {
    flex: 1 1 0%;
    min-height: 0;
    overflow-y: auto;
    overflow-x: auto;
}

.stars-table,
.results-table,
.gradio-dataframe table,
[data-testid="dataframe"] table {
    width: 100%;
    border-collapse: collapse;
    font-family: var(--font-sans);
}

.stars-table {
    font-size: 11px;
    table-layout: fixed;
}

.results-table {
    font-size: 10.5px;
    table-layout: fixed;
}

.stars-table thead th,
.results-table thead th,
.gradio-dataframe thead th,
[data-testid="dataframe"] thead th {
    position: sticky;
    top: 0;
    background: #F8FAFC;
    color: #475569;
    font-size: 9.5px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    text-align: left;
    padding: 6px 6px;
    border-bottom: 1px solid #E2E8F0;
    z-index: 2;
    white-space: nowrap;
}

.stars-table th.num,
.stars-table td.num,
.results-table th.num,
.results-table td.num,
.gradio-dataframe td.num,
[data-testid="dataframe"] td.num {
    text-align: right;
    font-variant-numeric: tabular-nums;
    font-family: var(--font-mono);
}

.stars-table th.badge-col,
.stars-table td.badge-col,
.results-table th.badge-col,
.results-table td.badge-col {
    text-align: center;
}

.stars-table td,
.results-table td,
.gradio-dataframe tbody td,
[data-testid="dataframe"] tbody td {
    padding: 5px 6px;
    border-bottom: 1px solid #F1F5F9;
    color: #1E293B;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.stars-table tbody tr:nth-child(even),
.results-table tbody tr:nth-child(even),
.gradio-dataframe tbody tr:nth-child(even),
[data-testid="dataframe"] tbody tr:nth-child(even) {
    background: #FAFBFD;
}

.stars-table tbody tr:hover,
.results-table tbody tr:hover,
.gradio-dataframe tbody tr:hover,
[data-testid="dataframe"] tbody tr:hover {
    background: rgba(15, 92, 110, 0.045);
}

.stars-table th:nth-child(1) { width: 26px; }
.stars-table th:nth-child(2) { width: 34%; }
.stars-table th:nth-child(3) { width: 42px; }
.stars-table th:nth-child(4) { width: 22%; }
.stars-table th:nth-child(5),
.stars-table th:nth-child(6),
.stars-table th:nth-child(7) { width: 38px; }
.stars-table th:nth-child(8) { width: 36px; }

.stars-table th.num,
.stars-table td.num {
    padding-left: 3px;
    padding-right: 4px;
}

.stars-table td.ath-name { font-weight: 600; color: var(--ink-primary); }
.stars-table td.noc { font-weight: 600; color: var(--ink-secondary); font-size: 10px; font-family: var(--font-mono); }
.stars-table td.sport { color: var(--ink-muted); font-size: 10.5px; }
.stars-table td.muted { color: #94A3B8; }
.stars-table td.tot { font-weight: 700; color: var(--ink-primary); padding-right: 6px; }

.results-meta {
    display: inline-flex;
    align-self: flex-start;
    font-size: 10px;
    font-weight: 600;
    color: var(--ink-muted);
    background: var(--bg-subtle);
    border: 1px solid var(--border-subtle);
    border-radius: 999px;
    padding: 2px 8px;
    margin: 0 0 6px 2px;
    font-variant-numeric: tabular-nums;
    flex: 0 0 auto;
}

.results-table th:nth-child(1) { width: 15%; }
.results-table th:nth-child(2) { width: 19%; }
.results-table th:nth-child(3) { width: 12%; }
.results-table th:nth-child(4) { width: 22%; }
.results-table th:nth-child(5) { width: 40px; }
.results-table th:nth-child(6) { width: 42px; }
.results-table th:nth-child(7) { width: 13%; }
.results-table th:nth-child(8) { width: 42px; }

.results-table td.r-sport { font-weight: 600; color: var(--brand-primary); }
.results-table td.r-part { font-weight: 600; color: var(--ink-primary); }
.results-table td.r-noc { font-weight: 600; color: var(--ink-secondary); font-size: 9.5px; font-family: var(--font-mono); }
.results-table td.r-muted, .r-muted { color: #94A3B8; }

.m-pill,
.r-pill {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    min-width: 20px;
    padding: 0 5px;
    border-radius: 999px;
    font-size: 9.5px;
    font-weight: 600;
    line-height: 1.5;
    font-family: var(--font-mono);
    font-variant-numeric: tabular-nums;
    border: 1px solid transparent;
    box-sizing: border-box;
}

.m-g, .r-g { background: rgba(197, 155, 39, 0.14); border-color: rgba(197, 155, 39, 0.32); color: #85630D; }
.m-s, .r-s { background: rgba(148, 163, 184, 0.18); border-color: rgba(148, 163, 184, 0.35); color: #475569; }
.m-b, .r-b { background: rgba(161, 94, 43, 0.14); border-color: rgba(161, 94, 43, 0.30); color: #7C4319; }
.r-w { background: rgba(15, 92, 110, 0.11); border-color: rgba(15, 92, 110, 0.24); color: #0F5C6E; }
.r-irm { background: rgba(185, 28, 28, 0.11); border-color: rgba(185, 28, 28, 0.24); color: #991B1B; }
.r-q { background: rgba(30, 41, 59, 0.08); border-color: rgba(30, 41, 59, 0.18); color: #1E293B; }

.table-empty {
    font-size: 11.5px;
    color: var(--ink-muted);
    padding: 28px 12px;
    text-align: center;
}

/* ---------- ML Placeholder Card ---------- */
.placeholder-card {
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: var(--radius-card) !important;
    padding: 36px 28px;
    text-align: center;
    color: #334155 !important;
    box-shadow: var(--shadow-card);
    max-width: 640px;
    margin: 24px auto 0 auto;
}

.placeholder-card h3 {
    color: #0F172A !important;
}

.placeholder-card ul,
.placeholder-card li {
    color: #334155 !important;
}

.placeholder-badge {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    color: #0F4C5C;
    background: var(--brand-primary-tint);
    border: 1px solid rgba(15, 92, 110, 0.18);
    margin-bottom: 12px;
    font-family: var(--font-mono);
}

/* ---------- Tab 3: Athlete Search & Profile Card ---------- */
.ath-search-row {
    display: flex !important;
    flex-direction: row !important;
    align-items: center !important;
    gap: 8px !important;
    margin: 2px 0 8px 0 !important;
    padding: 0 !important;
    flex: 0 0 auto !important;
    overflow: visible !important;
    position: relative !important;
    z-index: 10 !important;
}

.ath-search-row .block,
.ath-search-row .form {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
    min-width: 0 !important;
    overflow: visible !important;
}

.ath-search-box input,
.ath-picker-dd .wrap-inner {
    background: #F8FAFC !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: var(--radius-control) !important;
    min-height: 30px !important;
    height: 30px !important;
    font-size: 11.5px !important;
    color: #0F172A !important;
    padding: 0 8px !important;
    box-shadow: none !important;
    transition: border-color 140ms ease, box-shadow 140ms ease, background 140ms ease !important;
}

.ath-search-box input::placeholder,
.ath-picker-dd input::placeholder {
    color: #64748B !important;
    opacity: 1 !important;
}

.ath-picker-dd input,
.ath-picker-dd .single-select,
.ath-picker-dd .wrap-inner span {
    color: #0F172A !important;
    background: transparent !important;
}

.ath-picker-dd ul.options,
.ath-picker-dd [role="listbox"] {
    background: #FFFFFF !important;
    border: 1px solid #E2E8F0 !important;
    border-radius: var(--radius-panel) !important;
    box-shadow: var(--shadow-popover) !important;
    z-index: 80 !important;
}

.ath-search-box input:focus,
.ath-picker-dd .wrap-inner:focus-within {
    background: #FFFFFF !important;
    border-color: var(--brand-primary) !important;
    box-shadow: 0 0 0 3px rgba(15, 92, 110, 0.12) !important;
    outline: none !important;
}

.ath-picker-dd .wrap {
    overflow: visible !important;
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}

.ath-card-wrap {
    flex: 1 1 0% !important;
    min-height: 0 !important;
    overflow: hidden !important;
}

.ath-card {
    background: transparent;
    padding: 2px;
    height: 100%;
    box-sizing: border-box;
    display: flex;
    flex-direction: column;
    gap: 8px;
    overflow-y: auto;
    font-family: var(--font-sans);
}

.ath-empty {
    font-size: 12px;
    color: var(--ink-muted);
    text-align: center;
    padding: 32px 12px;
}

.ath-head {
    display: flex;
    align-items: center;
    gap: 10px;
    border-bottom: 1px solid #F1F5F9;
    padding-bottom: 8px;
}

.ath-avatar {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    color: #FFFFFF;
    font-size: 12px;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
    flex: 0 0 34px;
    letter-spacing: 0.03em;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.12);
}

.ath-id {
    flex: 1 1 0%;
    min-width: 0;
}

.ath-name {
    font-size: 14px;
    font-weight: 700;
    letter-spacing: -0.015em;
    color: var(--ink-primary);
    line-height: 1.2;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.ath-sub {
    font-size: 10.5px;
    color: var(--ink-muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.ath-medals {
    display: flex;
    gap: 4px;
    flex: 0 0 auto;
}

.ath-rank-badge {
    font-size: 10px;
    font-weight: 600;
    font-family: var(--font-mono);
    color: var(--ink-secondary);
    background: var(--bg-muted);
    border: 1px solid var(--border-subtle);
    border-radius: 999px;
    padding: 2px 8px;
    white-space: nowrap;
}

.ath-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
}

.ath-pill {
    font-size: 9.5px;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 999px;
    letter-spacing: 0.01em;
}

.ath-pill-warn { background: rgba(185, 28, 28, 0.10); color: #991B1B; }
.ath-pill-teal { background: rgba(15, 92, 110, 0.10); color: #0F5C6E; }
.ath-pill-slate { background: #F1F5F9; color: #334155; }

.ath-meta-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 6px;
}

.ath-meta-item {
    min-width: 0;
    background: var(--bg-subtle);
    border: 1px solid #EDF2F7;
    border-radius: var(--radius-control);
    padding: 5px 8px;
}

.ath-meta-lbl {
    font-size: 9px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--ink-muted);
    line-height: 1.15;
    margin-bottom: 1px;
}

.ath-meta-val {
    font-size: 10.5px;
    line-height: 1.25;
    color: var(--ink-primary);
    font-weight: 500;
    white-space: normal;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
}

.ath-bio {
    margin-top: auto;
    font-size: 10px;
    line-height: 1.35;
    color: var(--ink-secondary);
    background: var(--bg-subtle);
    border: 1px solid #EDF2F7;
    border-left: 3px solid var(--brand-primary);
    border-radius: var(--radius-control);
    padding: 6px 9px;
}

.ath-bio-lbl {
    font-weight: 700;
    color: var(--brand-primary);
}

/* ---------- ML Studio Scrollable Pages (Pages 6 & 7 Only) ---------- */
.page-body.page-scrollable {
    overflow-y: auto !important;
    overflow-x: hidden !important;
    padding: 0 6px 22px 0 !important;
    gap: 12px !important;
    display: flex !important;
    flex-direction: column !important;
}

.page-body.page-scrollable.page-inactive {
    display: none !important;
}

/* Force crisp light-mode form surfaces & readable ink inside ML Studio (beats OS dark mode) */
.page-body.page-scrollable .block,
.page-body.page-scrollable .form,
.page-body.page-scrollable .wrap,
.page-body.page-scrollable fieldset,
.page-body.page-scrollable .accordion,
.page-body.page-scrollable .label-wrap,
.page-body.page-scrollable .input-container {
    background: var(--bg-surface) !important;
    color: var(--ink-primary) !important;
    border-color: var(--border-subtle) !important;
    box-shadow: none !important;
}

.page-body.page-scrollable .block.padded {
    background: var(--bg-surface) !important;
}

.page-body.page-scrollable label > span,
.page-body.page-scrollable span[data-testid="block-info"],
.page-body.page-scrollable .label-wrap span,
.page-body.page-scrollable .head span,
.page-body.page-scrollable .min_value,
.page-body.page-scrollable .max_value {
    color: #334155 !important;
    font-weight: 600 !important;
    background: transparent !important;
}

.page-body.page-scrollable input[type="text"],
.page-body.page-scrollable input[type="number"],
.page-body.page-scrollable textarea,
.page-body.page-scrollable .wrap-inner,
.page-body.page-scrollable select {
    background: #F8FAFC !important;
    color: #0F172A !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 8px !important;
}

.page-body.page-scrollable input::placeholder,
.page-body.page-scrollable textarea::placeholder {
    color: #64748B !important;
    opacity: 1 !important;
}

.page-body.page-scrollable .options,
.page-body.page-scrollable ul.options,
.page-body.page-scrollable [role="listbox"] {
    background: #FFFFFF !important;
    color: #0F172A !important;
    border: 1px solid #CBD5E1 !important;
    box-shadow: var(--shadow-popover) !important;
}

.page-body.page-scrollable [role="option"] {
    background: #FFFFFF !important;
    color: #1E293B !important;
}

.page-body.page-scrollable [role="option"]:hover,
.page-body.page-scrollable [role="option"][aria-selected="true"] {
    background: rgba(15, 92, 110, 0.10) !important;
    color: #0F4C5C !important;
}

.page-body.page-scrollable label.svelte-1cl284s,
.page-body.page-scrollable fieldset label {
    background: #F1F5F9 !important;
    color: #334155 !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 7px !important;
}

.page-body.page-scrollable fieldset label.selected,
.page-body.page-scrollable fieldset label:has(input:checked) {
    background: var(--brand-primary) !important;
    color: #FFFFFF !important;
    border-color: var(--brand-primary) !important;
}

.page-body.page-scrollable fieldset label.selected span,
.page-body.page-scrollable fieldset label:has(input:checked) span {
    color: #FFFFFF !important;
}

.page-body.page-scrollable input[type="checkbox"] {
    accent-color: var(--brand-primary) !important;
}

.page-body.page-scrollable input[type="range"] {
    accent-color: var(--brand-primary) !important;
}

.page-body.page-scrollable .card-toggle label {
    background: transparent !important;
    border-color: transparent !important;
    color: var(--ink-muted) !important;
}

.page-body.page-scrollable .card-toggle label.selected,
.page-body.page-scrollable .card-toggle label:has(input:checked) {
    background: #FFFFFF !important;
    border-color: var(--border-subtle) !important;
    color: #0F4C5C !important;
}

.page-body.page-scrollable .card-toggle label.selected span,
.page-body.page-scrollable .card-toggle label:has(input:checked) span {
    color: #0F4C5C !important;
}

.page-body.page-scrollable .viz-card {
    height: auto !important;
    min-height: fit-content !important;
    overflow: visible !important;
    flex: 0 0 auto !important;
    width: 100% !important;
    min-width: 0 !important;
    padding: 12px 14px !important;
    background: var(--bg-surface) !important;
    box-shadow: var(--shadow-card) !important;
}

.page-body.page-scrollable .viz-card > div:not(.card-header),
.page-body.page-scrollable .viz-card > div:not(.card-header) > div {
    height: auto !important;
    max-height: none !important;
    overflow: visible !important;
    flex: 0 0 auto !important;
}

.page-body.page-scrollable [data-testid="plotly"],
.page-body.page-scrollable .plot-container,
.page-body.page-scrollable .js-plotly-plot {
    height: auto !important;
    max-height: none !important;
    overflow: visible !important;
    width: 100% !important;
}

/* Explicit equal/proportional CSS Grids for ML Studio rows (never squish!) */
.ml-grid-4-8 {
    display: grid !important;
    grid-template-columns: minmax(0, 4.2fr) minmax(0, 7.8fr) !important;
    gap: 12px !important;
    align-items: start !important;
    width: 100% !important;
    margin: 0 !important;
}

.ml-grid-5-7 {
    display: grid !important;
    grid-template-columns: minmax(0, 5fr) minmax(0, 7fr) !important;
    gap: 12px !important;
    align-items: stretch !important;
    width: 100% !important;
    margin: 0 !important;
}

.ml-grid-6-6 {
    display: grid !important;
    grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) !important;
    gap: 12px !important;
    align-items: stretch !important;
    width: 100% !important;
    margin: 0 !important;
}

.ml-grid-7-5 {
    display: grid !important;
    grid-template-columns: minmax(0, 7fr) minmax(0, 5fr) !important;
    gap: 12px !important;
    align-items: stretch !important;
    width: 100% !important;
    margin: 0 !important;
}

.ml-grid-4-8 > *, .ml-grid-5-7 > *, .ml-grid-6-6 > *, .ml-grid-7-5 > * {
    min-width: 0 !important;
    width: 100% !important;
    max-width: 100% !important;
}

.ml-plot-box {
    min-height: 315px !important;
    width: 100% !important;
}

.ml-plot-tall {
    min-height: 395px !important;
    width: 100% !important;
}

.ml-plot-compact {
    min-height: 245px !important;
    width: 100% !important;
}

/* Editorial pill sub-tabs — NEVER override display on .tabitem so Gradio hides inactive tabs! */
.ml-subtabs {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
    margin: 0 !important;
}

.ml-subtabs .tab-nav,
.ml-subtabs [role="tablist"] {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 6px !important;
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 10px !important;
    padding: 5px !important;
    box-shadow: var(--shadow-card) !important;
    margin-bottom: 12px !important;
}

.ml-subtabs .tab-nav button,
.ml-subtabs [role="tab"] {
    border: 1px solid transparent !important;
    border-radius: 7px !important;
    background: transparent !important;
    color: var(--ink-muted) !important;
    font-size: 12px !important;
    font-weight: 500 !important;
    padding: 7px 14px !important;
    margin: 0 !important;
    transition: all 140ms ease !important;
}

.ml-subtabs .tab-nav button:hover,
.ml-subtabs [role="tab"]:hover {
    background: var(--bg-muted) !important;
    color: var(--ink-primary) !important;
}

.ml-subtabs .tab-nav button.selected,
.ml-subtabs [role="tab"][aria-selected="true"] {
    background: var(--brand-primary) !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 3px rgba(15, 92, 110, 0.25) !important;
}

.ml-subtabs .tabitem,
.ml-subtabs [role="tabpanel"] {
    border: none !important;
    background: transparent !important;
    padding: 0 !important;
    margin: 0 !important;
}

.ml-subtabs .tabitem > div {
    display: flex;
    flex-direction: column;
    gap: 12px;
}

/* Counterfactual aligned button row (higher specificity beats .viz-card > div) */
.page-body.page-scrollable .viz-card > div.cf-btn-row,
.page-body.page-scrollable .viz-card > div > div.cf-btn-row,
.cf-btn-row {
    display: grid !important;
    grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
    gap: 10px !important;
    width: 100% !important;
    align-items: stretch !important;
}

.page-body.page-scrollable .viz-card .cf-btn-row > *,
.page-body.page-scrollable .viz-card .cf-btn-row > button,
.cf-btn-row > * {
    width: 100% !important;
    min-width: 0 !important;
    max-width: 100% !important;
    flex: unset !important;
}

/* Override Gradio inline flex-shrink/wrap inside scrollable ML control forms */
.page-body.page-scrollable .block {
    min-height: fit-content !important;
    overflow: visible !important;
}

.page-body.page-scrollable fieldset .wrap {
    flex-wrap: wrap !important;
    min-height: fit-content !important;
    overflow: visible !important;
}

.page-body.page-scrollable .kpi-card {
    min-width: 0 !important;
}

.page-body.page-scrollable .kpi-label {
    font-size: 10px !important;
}

/* Feedback single-row grid */
.feedback-strip {
    display: grid !important;
    grid-template-columns: auto minmax(160px, 1fr) auto auto auto !important;
    align-items: center !important;
    gap: 8px !important;
    background: var(--bg-subtle) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 10px !important;
    padding: 8px 12px !important;
    width: 100% !important;
    box-sizing: border-box !important;
}

.feedback-strip .block,
.feedback-strip .form,
.feedback-strip .html-container {
    background: transparent !important;
    border: none !important;
    padding: 0 !important;
    margin: 0 !important;
    min-width: 0 !important;
}

/* Legend Preset Strip */
.legend-bar {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: wrap !important;
    align-items: center !important;
    gap: 6px !important;
    background: var(--bg-surface) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: var(--radius-card) !important;
    padding: 8px 12px !important;
    box-shadow: var(--shadow-card) !important;
}

.legend-bar-label {
    font-size: 10.5px;
    font-weight: 700;
    color: var(--ink-muted);
    letter-spacing: 0.04em;
    text-transform: uppercase;
    margin-right: 4px;
    white-space: nowrap;
}

.legend-chip-btn {
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: 0 !important;
    border-radius: 999px !important;
    background: var(--bg-subtle) !important;
    border: 1px solid var(--border-strong) !important;
    color: var(--ink-primary) !important;
    font-size: 11px !important;
    font-weight: 600 !important;
    padding: 5px 11px !important;
    min-height: 28px !important;
    height: auto !important;
    box-shadow: none !important;
}

.legend-chip-btn:hover {
    background: var(--brand-primary-tint) !important;
    border-color: var(--brand-primary) !important;
    color: var(--brand-primary-dark) !important;
}

/* ML Input Column */
.ml-row {
    display: flex !important;
    flex-direction: row !important;
    align-items: flex-start !important;
    gap: 12px !important;
    margin: 0 !important;
    width: 100% !important;
}

.ml-cta-btn {
    background: var(--brand-primary) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
    padding: 9px 14px !important;
    box-shadow: 0 1px 3px rgba(15, 92, 110, 0.28) !important;
}

.ml-cta-btn:hover {
    background: var(--brand-primary-dark) !important;
}

.ml-sec-btn {
    background: var(--bg-surface) !important;
    color: var(--ink-secondary) !important;
    border: 1px solid var(--border-strong) !important;
    border-radius: 8px !important;
    font-size: 11.5px !important;
    font-weight: 600 !important;
    padding: 6px 11px !important;
    box-shadow: none !important;
}

.ml-sec-btn:hover {
    border-color: var(--brand-primary) !important;
    color: var(--brand-primary) !important;
}

.ml-alert-btn {
    background: rgba(185, 28, 28, 0.08) !important;
    color: #991B1B !important;
    border: 1px solid rgba(185, 28, 28, 0.28) !important;
    border-radius: 8px !important;
    font-size: 11.5px !important;
    font-weight: 600 !important;
    padding: 6px 11px !important;
}

/* Verdict Hero Card + SVG Gauge */
.verdict-hero {
    display: flex;
    align-items: center;
    gap: 18px;
    padding: 4px 2px;
    flex-wrap: wrap;
}

.verdict-gauge-wrap {
    flex: 0 0 190px;
    text-align: center;
}

.verdict-details {
    flex: 1 1 260px;
    min-width: 0;
    display: flex;
    flex-direction: column;
    gap: 8px;
}

.verdict-title-row {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}

.verdict-athlete-name {
    font-size: 17px;
    font-weight: 700;
    letter-spacing: -0.02em;
    color: var(--ink-primary);
}

.verdict-sub {
    font-size: 11.5px;
    color: var(--ink-muted);
    font-variant-numeric: tabular-nums;
}

.verdict-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    align-items: center;
}

.member-pill {
    font-family: var(--font-mono);
    font-size: 10.5px;
    font-weight: 600;
    background: var(--bg-muted);
    border: 1px solid var(--border-subtle);
    color: var(--ink-secondary);
    padding: 2px 8px;
    border-radius: 999px;
}

.status-pill-ok {
    font-size: 10.5px;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 999px;
    background: rgba(15, 92, 110, 0.11);
    border: 1px solid rgba(15, 92, 110, 0.28);
    color: #0F5C6E;
}

.status-pill-gold {
    font-size: 10.5px;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 999px;
    background: rgba(197, 155, 39, 0.16);
    border: 1px solid rgba(197, 155, 39, 0.40);
    color: #85630D;
}

.status-pill-warn {
    font-size: 10.5px;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 999px;
    background: #F1F5F9;
    border: 1px solid #CBD5E1;
    color: #334155;
}

.status-pill-alert {
    font-size: 10.5px;
    font-weight: 700;
    padding: 3px 9px;
    border-radius: 999px;
    background: rgba(185, 28, 28, 0.11);
    border: 1px solid rgba(185, 28, 28, 0.30);
    color: #991B1B;
}

/* Counterfactual Lever Grid */
.cf-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
    margin-bottom: 8px;
}

.cf-card {
    background: var(--bg-subtle);
    border: 1px solid var(--border-subtle);
    border-top: 3px solid var(--brand-primary);
    border-radius: 10px;
    padding: 9px 11px;
    display: flex;
    flex-direction: column;
    gap: 4px;
}

.cf-cat {
    font-size: 9.5px;
    font-weight: 700;
    color: var(--ink-muted);
    letter-spacing: 0.04em;
    text-transform: uppercase;
}

.cf-title {
    font-size: 12.5px;
    font-weight: 700;
    color: var(--ink-primary);
}

.cf-delta {
    font-family: var(--font-mono);
    font-size: 13px;
    font-weight: 700;
    color: #0F5C6E;
}

.cf-delta.neg {
    color: #B85D4B;
}

.cf-detail {
    font-size: 10.5px;
    color: var(--ink-muted);
    line-height: 1.35;
}

.shap-note {
    font-size: 10.5px;
    color: var(--ink-muted);
    border-top: 1px solid #F1F5F9;
    padding-top: 6px;
    margin-top: 2px;
    line-height: 1.35;
}

/* Feedback Strip */
.feedback-strip {
    display: flex !important;
    align-items: center !important;
    gap: 8px !important;
    background: var(--bg-subtle) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 10px !important;
    padding: 8px 12px !important;
}

/* Duel Hero Banner */
.duel-banner {
    display: grid;
    grid-template-columns: 1fr auto 1fr;
    gap: 14px;
    align-items: center;
    padding: 6px 2px;
}

.duel-side {
    background: var(--bg-subtle);
    border: 1px solid var(--border-subtle);
    border-radius: 10px;
    padding: 10px 14px;
}

.duel-side.side-a { border-left: 4px solid #0F5C6E; }
.duel-side.side-b { border-right: 4px solid #C59B27; text-align: right; }

.duel-prob {
    font-family: var(--font-mono);
    font-size: 24px;
    font-weight: 700;
    color: var(--ink-primary);
}

.duel-vs {
    text-align: center;
    font-family: var(--font-mono);
    font-size: 11px;
    font-weight: 700;
    color: var(--ink-muted);
    background: var(--bg-muted);
    border: 1px solid var(--border-subtle);
    padding: 6px 10px;
    border-radius: 999px;
}

.duel-bar-track {
    grid-column: 1 / -1;
    height: 10px;
    border-radius: 999px;
    background: rgba(197, 155, 39, 0.30);
    overflow: hidden;
    display: flex;
}

.duel-bar-fill-a {
    background: #0F5C6E;
    height: 100%;
    transition: width 240ms ease;
}

/* Twin List */
.twin-list {
    display: flex;
    flex-direction: column;
    gap: 7px;
}

.twin-row {
    display: flex;
    align-items: center;
    gap: 10px;
    background: var(--bg-subtle);
    border: 1px solid var(--border-subtle);
    border-radius: 9px;
    padding: 7px 10px;
}

.twin-row.top {
    border-color: rgba(197, 155, 39, 0.55);
    background: rgba(197, 155, 39, 0.06);
}

.twin-rank {
    font-family: var(--font-mono);
    font-size: 11px;
    font-weight: 700;
    color: var(--ink-muted);
    width: 18px;
    text-align: center;
}

.twin-info {
    flex: 1 1 0%;
    min-width: 0;
}

.twin-name {
    font-size: 12px;
    font-weight: 700;
    color: var(--ink-primary);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.twin-meta {
    font-size: 10.5px;
    color: var(--ink-muted);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.twin-sim {
    font-family: var(--font-mono);
    font-size: 12px;
    font-weight: 700;
    color: #0F5C6E;
    background: rgba(15, 92, 110, 0.10);
    padding: 2px 8px;
    border-radius: 999px;
    flex: 0 0 auto;
}

/* W&B Lineage Ribbon */
.lineage-ribbon {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 8px;
    align-items: stretch;
}

.lineage-node {
    background: var(--bg-subtle);
    border: 1px solid var(--border-subtle);
    border-top: 3px solid var(--brand-primary);
    border-radius: 10px;
    padding: 9px 11px;
    position: relative;
    display: flex;
    flex-direction: column;
    gap: 3px;
}

.lineage-node.gold { border-top-color: #C59B27; }

.lineage-step {
    font-size: 9.5px;
    font-weight: 700;
    color: var(--ink-muted);
    letter-spacing: 0.04em;
    text-transform: uppercase;
}

.lineage-title {
    font-size: 12px;
    font-weight: 700;
    color: var(--ink-primary);
}

.lineage-sub {
    font-family: var(--font-mono);
    font-size: 10px;
    color: var(--ink-secondary);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.lineage-link {
    font-size: 10px;
    font-weight: 600;
    color: var(--brand-primary);
    text-decoration: none;
    margin-top: 2px;
}

.lineage-link:hover { text-decoration: underline; }

@media (max-width: 959px) {
    .cf-grid, .cf-btn-row, .lineage-ribbon, .duel-banner, .ml-grid-4-8, .ml-grid-5-7, .ml-grid-6-6, .ml-grid-7-5, .feedback-strip {
        grid-template-columns: 1fr !important;
    }
    .ml-row {
        flex-direction: column !important;
    }
}

footer {
    display: none !important;
}

/* ---------- Responsive Breakpoints ---------- */
@media (max-width: 1140px) {
    .slicers-row {
        grid-template-columns: repeat(3, minmax(0, 1fr)) !important;
    }
}

@media (max-height: 779px) and (min-width: 960px) {
    html,
    body,
    .gradio-container,
    .app-shell,
    .page-body {
        height: auto !important;
        max-height: none !important;
        overflow-y: auto !important;
    }
    .side-nav {
        position: sticky !important;
        top: 0 !important;
        height: 100vh !important;
        overflow-y: auto !important;
    }
    .main-workspace {
        height: auto !important;
        max-height: none !important;
        overflow: visible !important;
    }
    .viz-card {
        min-height: 300px !important;
        height: auto !important;
    }
}

@media (max-width: 959px) {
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
        display: none !important;
        width: 100% !important;
        min-width: 0 !important;
        max-width: 100% !important;
        flex: none !important;
        height: auto !important;
        border-right: none !important;
        border-bottom: 1px solid var(--border-subtle) !important;
        padding: 12px 14px !important;
    }
    .app-shell.sidebar-open .side-nav {
        display: flex !important;
    }
    .main-workspace {
        width: 100% !important;
        max-width: 100% !important;
        padding: 10px 12px 18px 12px !important;
    }
    .kpi-grid {
        grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
    }
    .kpi-card {
        padding: 8px 10px;
    }
    .hero-layout-row,
    .hero-right-bottom,
    .viz-grid-row {
        flex-direction: column !important;
    }
    .viz-card {
        min-height: 300px !important;
        height: auto !important;
    }
    .title-row {
        flex-wrap: wrap !important;
    }
    .exec-title {
        font-size: 15px;
    }
}

@media (max-width: 699px) {
    .slicers-row {
        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    }
}
"""


def build_gradio_theme() -> gr.themes.Base:
    """Editorial light analytics theme with Inter + JetBrains Mono typography."""
    configure_matplotlib_theme()
    return gr.themes.Base(
        primary_hue=gr.themes.colors.slate,
        secondary_hue=gr.themes.colors.slate,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_md,
        spacing_size=gr.themes.sizes.spacing_sm,
        font=(
            gr.themes.GoogleFont("Inter", weights=(400, 500, 600, 700)),
            "-apple-system",
            "BlinkMacSystemFont",
            "Segoe UI",
            "sans-serif",
        ),
        font_mono=(
            gr.themes.GoogleFont("JetBrains Mono", weights=(400, 500, 600)),
            "ui-monospace",
            "SFMono-Regular",
            "Consolas",
            "monospace",
        ),
    ).set(
        body_background_fill="#F6F7F9",
        body_background_fill_dark="#F6F7F9",
        body_text_color="#0F172A",
        body_text_color_dark="#0F172A",
        body_text_color_subdued="#64748B",
        body_text_color_subdued_dark="#64748B",
        background_fill_primary="#FFFFFF",
        background_fill_primary_dark="#FFFFFF",
        background_fill_secondary="#F8FAFC",
        background_fill_secondary_dark="#F8FAFC",
        color_accent_soft="rgba(15, 92, 110, 0.10)",
        color_accent_soft_dark="rgba(15, 92, 110, 0.10)",
        border_color_accent="#0F5C6E",
        border_color_accent_dark="#0F5C6E",
        border_color_accent_subdued="rgba(15, 92, 110, 0.24)",
        border_color_accent_subdued_dark="rgba(15, 92, 110, 0.24)",
        block_background_fill="#FFFFFF",
        block_background_fill_dark="#FFFFFF",
        block_border_color="#E2E8F0",
        block_border_color_dark="#E2E8F0",
        block_border_width="1px",
        block_border_width_dark="1px",
        block_radius="12px",
        block_shadow="0 1px 2px rgba(15, 23, 42, 0.04)",
        block_label_background_fill="transparent",
        block_label_background_fill_dark="transparent",
        block_label_text_color="#64748B",
        block_label_text_color_dark="#64748B",
        block_label_text_size="10px",
        block_label_text_weight="600",
        panel_background_fill="#F8FAFC",
        panel_background_fill_dark="#F8FAFC",
        table_text_color="#1E293B",
        table_text_color_dark="#1E293B",
        table_even_background_fill="#FAFBFD",
        table_even_background_fill_dark="#FAFBFD",
        table_odd_background_fill="#FFFFFF",
        table_odd_background_fill_dark="#FFFFFF",
        table_border_color="#E2E8F0",
        table_border_color_dark="#E2E8F0",
        table_row_focus="#EDF2F7",
        table_row_focus_dark="#EDF2F7",
        input_background_fill="#F8FAFC",
        input_background_fill_dark="#F8FAFC",
        input_background_fill_focus="#FFFFFF",
        input_background_fill_focus_dark="#FFFFFF",
        input_background_fill_hover="#FFFFFF",
        input_background_fill_hover_dark="#FFFFFF",
        input_border_color="#CBD5E1",
        input_border_color_dark="#CBD5E1",
        input_border_color_focus="#0F5C6E",
        input_border_color_focus_dark="#0F5C6E",
        input_border_width="1px",
        input_border_width_dark="1px",
        input_placeholder_color="#64748B",
        input_placeholder_color_dark="#64748B",
        input_radius="8px",
        input_shadow="none",
        input_shadow_dark="none",
        checkbox_background_color="#FFFFFF",
        checkbox_background_color_dark="#FFFFFF",
        checkbox_background_color_selected="#0F5C6E",
        checkbox_background_color_selected_dark="#0F5C6E",
        checkbox_border_color="#CBD5E1",
        checkbox_border_color_dark="#CBD5E1",
        checkbox_border_color_selected="#0F5C6E",
        checkbox_border_color_selected_dark="#0F5C6E",
        checkbox_label_background_fill="#FFFFFF",
        checkbox_label_background_fill_dark="#FFFFFF",
        checkbox_label_text_color="#334155",
        checkbox_label_text_color_dark="#334155",
        button_primary_background_fill="#0F5C6E",
        button_primary_background_fill_dark="#0F5C6E",
        button_primary_text_color="#FFFFFF",
        button_primary_text_color_dark="#FFFFFF",
        button_secondary_background_fill="#FFFFFF",
        button_secondary_background_fill_dark="#FFFFFF",
        button_secondary_border_color="#CBD5E1",
        button_secondary_border_color_dark="#CBD5E1",
        button_secondary_text_color="#334155",
        button_secondary_text_color_dark="#334155",
    )


def build_sidebar_brand_html() -> str:
    """Clean editorial brand block with minimal Olympic accent dots."""
    return """
    <div class="nav-brand">
        <div class="nav-brand-rings" aria-hidden="true">
            <span class="nav-dot nav-dot-teal"></span>
            <span class="nav-dot nav-dot-gold"></span>
            <span class="nav-dot nav-dot-slate"></span>
            <span class="nav-dot nav-dot-steel"></span>
            <span class="nav-dot nav-dot-bronze"></span>
        </div>
        <div class="nav-brand-kicker">Paris 2024 Studio</div>
        <p class="nav-brand-title">Olympic Monitor</p>
        <p class="nav-brand-sub">206 NOCs &middot; 45 Sports</p>
    </div>
    """


def build_sidebar_footer_html() -> str:
    """Structured data & reading guide inset card anchored to bottom of sidebar."""
    return """
    <div class="nav-guide">
        <div class="nav-guide-title">Data &amp; Reading Guide</div>
        <div class="nav-guide-row">
            <span class="nav-guide-key">Athletes</span>
            <span class="nav-guide-val">11,113</span>
        </div>
        <div class="nav-guide-row">
            <span class="nav-guide-key">Medals</span>
            <span class="nav-guide-val">1,044</span>
        </div>
        <div class="nav-guide-row">
            <span class="nav-guide-key">Stage results</span>
            <span class="nav-guide-val">21,316</span>
        </div>
        <div class="nav-guide-row">
            <span class="nav-guide-key">Grain</span>
            <span class="nav-guide-val">Event-level</span>
        </div>
        <div class="nav-guide-row">
            <span class="nav-guide-key">ML Suite</span>
            <span class="nav-guide-val">3 Models</span>
        </div>
        <div class="nav-guide-row">
            <span class="nav-guide-key">W&amp;B</span>
            <span class="nav-guide-val"><code>v2-final</code></span>
        </div>
    </div>
    """


def build_page_header_html(title: str, scope_label: str = "") -> str:
    """Single-line editorial page title with optional scope pill."""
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
