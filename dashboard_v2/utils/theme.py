import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stApp { font-family: 'Inter', 'Segoe UI', sans-serif; }
.stApp { background: #F5F7FA; }
.block-container { padding-top: 2rem; max-width: 1280px; }
#MainMenu, footer { visibility: hidden; }
section[data-testid="stSidebar"] { background: #0F1B2D; }
section[data-testid="stSidebar"] * { color: #E2E8F0 !important; }
.page-title { font-size: 1.75rem; font-weight: 700; color: #0F1B2D; margin: 0; letter-spacing: -0.01em; }
.page-sub { color: #475569; margin: .25rem 0 1.5rem 0; font-size: .95rem; }
.metric-card { background: #fff; border: 1px solid #E2E8F0; border-radius: 12px; padding: 16px 18px; margin-bottom: 12px; }
.mc-label { font-size: .72rem; text-transform: uppercase; letter-spacing: .06em; color: #64748B; font-weight: 600; }
.mc-value { font-size: 1.6rem; font-weight: 700; color: #0F1B2D; margin-top: 2px; }
.mc-sub { font-size: .78rem; color: #64748B; margin-top: 2px; }
.panel { background: #fff; border: 1px solid #E2E8F0; border-radius: 12px; padding: 16px 18px; }
.note { background: #EFF4FB; border-left: 4px solid #2563EB; border-radius: 8px; padding: 12px 14px;
        color: #334155; font-size: .85rem; line-height: 1.5; }
.strip { color: #64748B; font-size: .8rem; margin-bottom: 1rem; }
div[data-testid="stForm"] { background: #fff; border: 1px solid #E2E8F0; border-radius: 12px; }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title: str, subtitle: str):
    st.markdown(f'<p class="page-title">{title}</p><p class="page-sub">{subtitle}</p>', unsafe_allow_html=True)


def metric_card(label: str, value: str, sub: str = "", color: str | None = None):
    style = f' style="color:{color}"' if color else ""
    st.markdown(
        f'<div class="metric-card"><div class="mc-label">{label}</div>'
        f'<div class="mc-value"{style}>{value}</div><div class="mc-sub">{sub}</div></div>',
        unsafe_allow_html=True,
    )
