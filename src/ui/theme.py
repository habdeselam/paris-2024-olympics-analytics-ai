"""Custom Paris 2024 Gradio theme, CSS, and executive header banner."""

import gradio as gr

CUSTOM_CSS = """
.gradio-container {
    max-width: 1400px !important;
    margin: 0 auto !important;
    background: #F8FAFC !important;
    font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
}

.paris-header {
    background: linear-gradient(125deg, #0F172A 0%, #1E3A8A 68%, #0F2958 100%);
    color: #FFFFFF;
    border-radius: 14px;
    padding: 20px 26px;
    margin-bottom: 14px;
    border-bottom: 4px solid #D4AF37;
    box-shadow: 0 6px 20px rgba(15, 23, 42, 0.14);
}

.paris-header-top {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
}

.paris-title {
    margin: 0;
    font-size: 26px;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #FFFFFF !important;
}

.paris-subtitle {
    margin: 6px 0 0 0;
    font-size: 13.5px;
    color: #CBD5E1;
}

.paris-badge {
    display: inline-block;
    background: rgba(212, 175, 55, 0.18);
    border: 1px solid rgba(212, 175, 55, 0.65);
    color: #FDE68A;
    font-size: 11.5px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    padding: 5px 11px;
    border-radius: 999px;
    white-space: nowrap;
}

.filter-panel {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 14px 16px 10px 16px;
    margin-bottom: 14px;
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

.tab-nav button.selected {
    color: #0F172A !important;
    font-weight: 700 !important;
    border-bottom: 3px solid #D4AF37 !important;
}

.placeholder-card {
    background: #FFFFFF;
    border: 1px dashed #CBD5E1;
    border-radius: 12px;
    padding: 36px 28px;
    text-align: center;
    color: #475569;
    margin: 14px 0;
}

footer {
    display: none !important;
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
        body_background_fill="#F8FAFC",
        block_background_fill="#FFFFFF",
        block_border_color="#E2E8F0",
        button_primary_background_fill="#1E3A8A",
        button_primary_background_fill_hover="#0F172A",
        button_primary_text_color="#FFFFFF",
    )


def build_header_html() -> str:
    """Executive Paris 2024 header banner displayed at the top of the app."""
    return """
    <div class="paris-header">
        <div class="paris-header-top">
            <div>
                <h1 class="paris-title">Paris 2024 Olympics &mdash; Analytics &amp; AI Studio</h1>
                <p class="paris-subtitle">
                    11,113 Athletes &middot; 206 NOCs &middot; 45 Sports &middot; 1,044 Official Medals &middot; 35 Venues
                </p>
            </div>
            <span class="paris-badge">W&amp;B Dataset v3 &middot; Live Filters</span>
        </div>
    </div>
    """
