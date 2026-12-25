"""Custom Paris 2024 Gradio theme, dark vertical navbar CSS, and HTML shell components."""

import html

import gradio as gr

CUSTOM_CSS = """
.gradio-container {
    max-width: 1560px !important;
    margin: 0 auto !important;
    padding: 14px 16px !important;
    background: #F1F5F9 !important;
    font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
}

.app-shell {
    display: flex !important;
    align-items: flex-start !important;
    gap: 18px !important;
}

/* ---------- Persistent Left Vertical Navbar ---------- */
.side-nav {
    background: linear-gradient(180deg, #0F172A 0%, #0B1530 100%) !important;
    border-radius: 16px !important;
    padding: 18px 14px !important;
    min-width: 255px !important;
    max-width: 270px !important;
    min-height: calc(100vh - 36px) !important;
    position: sticky !important;
    top: 14px !important;
    border: 1px solid #1E293B !important;
    box-shadow: 0 10px 28px rgba(15, 23, 42, 0.22) !important;
    gap: 10px !important;
}

.side-nav .block,
.side-nav .form,
.side-nav .padded,
.side-nav .html-container {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    padding: 0 !important;
}

.nav-brand {
    padding: 4px 6px 14px 6px;
    border-bottom: 1px solid rgba(212, 175, 55, 0.35);
    margin-bottom: 8px;
}

.nav-brand-row {
    display: flex;
    align-items: center;
    gap: 10px;
}

.nav-emblem {
    width: 34px;
    height: 34px;
    border-radius: 10px;
    background: linear-gradient(135deg, #D4AF37 0%, #FDE68A 100%);
    color: #0F172A;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 900;
    font-size: 13px;
    letter-spacing: -0.04em;
    flex-shrink: 0;
}

.nav-brand-title {
    margin: 0;
    font-size: 16px;
    font-weight: 800;
    color: #FFFFFF;
    line-height: 1.15;
}

.nav-brand-sub {
    margin: 2px 0 0 0;
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    color: #94A3B8;
}

/* Accordion section headers inside sidebar */
.side-nav .nav-section {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    margin-top: 6px !important;
    padding: 0 !important;
}

.side-nav .nav-section > button.label-wrap,
.side-nav .nav-section .label-wrap {
    background: transparent !important;
    border: none !important;
    padding: 8px 8px 6px 8px !important;
    color: #FDE68A !important;
    font-size: 11px !important;
    font-weight: 800 !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
}

.side-nav .nav-section .label-wrap span,
.side-nav .nav-section .label-wrap svg {
    color: #FDE68A !important;
    fill: #FDE68A !important;
    stroke: #FDE68A !important;
}

.side-nav .nav-section .accordion-content,
.side-nav .nav-section .gr-accordion-content {
    display: flex !important;
    flex-direction: column !important;
    gap: 6px !important;
    padding: 2px 0 8px 0 !important;
}

/* Sidebar nav buttons */
.side-nav button.secondary {
    background: transparent !important;
    color: #CBD5E1 !important;
    border: 1px solid transparent !important;
    border-left: 3px solid transparent !important;
    border-radius: 10px !important;
    text-align: left !important;
    justify-content: flex-start !important;
    padding: 10px 12px !important;
    font-size: 13.5px !important;
    font-weight: 500 !important;
    box-shadow: none !important;
    transition: background 0.15s ease, color 0.15s ease !important;
}

.side-nav button.secondary:hover {
    background: rgba(255, 255, 255, 0.08) !important;
    color: #FFFFFF !important;
}

.side-nav button.primary {
    background: rgba(212, 175, 55, 0.16) !important;
    color: #FFFFFF !important;
    border: 1px solid rgba(212, 175, 55, 0.35) !important;
    border-left: 3px solid #D4AF37 !important;
    border-radius: 10px !important;
    text-align: left !important;
    justify-content: flex-start !important;
    padding: 10px 12px !important;
    font-size: 13.5px !important;
    font-weight: 700 !important;
    box-shadow: none !important;
}

.side-nav button.primary:hover {
    background: rgba(212, 175, 55, 0.24) !important;
}

.nav-footer {
    margin-top: 16px;
    padding: 12px 10px 4px 10px;
    border-top: 1px solid rgba(148, 163, 184, 0.2);
    font-size: 11px;
    line-height: 1.5;
    color: #94A3B8;
}

.nav-footer-pill {
    display: inline-block;
    margin-bottom: 6px;
    padding: 2px 8px;
    border-radius: 999px;
    background: rgba(16, 185, 129, 0.14);
    border: 1px solid rgba(16, 185, 129, 0.45);
    color: #6EE7B7;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

/* ---------- Right Workspace ---------- */
.main-workspace {
    min-width: 0 !important;
    gap: 12px !important;
}

.page-header {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 5px solid #D4AF37;
    border-radius: 14px;
    padding: 16px 22px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}

.page-breadcrumb {
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #1E3A8A;
    margin-bottom: 4px;
}

.page-title {
    margin: 0;
    font-size: 24px;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #0F172A;
    line-height: 1.2;
}

.page-subtitle {
    margin: 4px 0 0 0;
    font-size: 13.5px;
    color: #64748B;
}

.filter-panel {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 14px 16px 10px 16px;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
}

.filter-meta-row {
    align-items: center;
    margin-top: 2px;
}

.chart-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 6px;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
}

.placeholder-card {
    background: #FFFFFF;
    border: 1px dashed #CBD5E1;
    border-radius: 14px;
    padding: 40px 28px;
    text-align: center;
    color: #475569;
    margin: 6px 0;
}

footer {
    display: none !important;
}

@media (max-width: 900px) {
    .app-shell {
        flex-direction: column !important;
    }
    .side-nav {
        position: relative !important;
        top: 0 !important;
        max-width: 100% !important;
        min-height: auto !important;
        width: 100% !important;
    }
}
"""


def build_gradio_theme() -> gr.themes.Base:
    """Build a clean Paris 2024 light theme anchored on navy blue and gold."""
    return gr.themes.Soft(
        primary_hue=gr.themes.colors.blue,
        secondary_hue=gr.themes.colors.amber,
        neutral_hue=gr.themes.colors.slate,
        radius_size=gr.themes.sizes.radius_md,
    ).set(
        body_background_fill="#F1F5F9",
        block_background_fill="#FFFFFF",
        block_border_color="#E2E8F0",
        button_primary_background_fill="#1E3A8A",
        button_primary_background_fill_hover="#0F172A",
        button_primary_text_color="#FFFFFF",
    )


def build_sidebar_brand_html() -> str:
    """Paris 2024 brand mark at top of the vertical sidebar."""
    return """
    <div class="nav-brand">
        <div class="nav-brand-row">
            <div class="nav-emblem">P24</div>
            <div>
                <p class="nav-brand-title">Paris 2024</p>
                <p class="nav-brand-sub">Analytics &amp; AI Studio</p>
            </div>
        </div>
    </div>
    """


def build_sidebar_footer_html() -> str:
    """Compact dataset & W&B status block at bottom of the vertical sidebar."""
    return """
    <div class="nav-footer">
        <span class="nav-footer-pill">W&amp;B Dataset v3</span><br/>
        11,113 Athletes &middot; 206 NOCs<br/>
        45 Sports &middot; 1,044 Medals<br/>
        35 Geocoded Venues
    </div>
    """


def build_page_header_html(section: str, title: str, subtitle: str) -> str:
    """Top breadcrumb header inside the right-hand workspace."""
    safe_section = html.escape(section.upper())
    safe_title = html.escape(title)
    safe_sub = html.escape(subtitle)
    return f"""
    <div class="page-header">
        <div class="page-breadcrumb">{safe_section} &nbsp;/&nbsp; {safe_title}</div>
        <h1 class="page-title">{safe_title}</h1>
        <p class="page-subtitle">{safe_sub}</p>
    </div>
    """
