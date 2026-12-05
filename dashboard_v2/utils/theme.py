from pathlib import Path
from html import escape

import streamlit as st

from .scene import icon


def inject_css():
    st.markdown(f"<style>{Path(__file__).with_name('cockpit.css').read_text(encoding='utf-8')}</style>",
                unsafe_allow_html=True)


def nav_dock(home, simulator, active):
    with st.container(key="roadsense_dock"):
        brand, nav = st.columns([1.2, 1])
        with brand:
            st.markdown(f'<div class="rs-brand">{icon("cockpit")}<span>RoadSense <b>AI</b></span></div>',
                        unsafe_allow_html=True)
        with nav:
            links = st.columns(2)
            for column, page, label, artwork in zip(
                links, (home, simulator), ("Home", "Simulator"), ("home", "cockpit")
            ):
                with column, st.container(key=f"nav_{artwork}_{'active' if page is active else 'idle'}"):
                    st.markdown(f'<div class="rs-nav-icon">{icon(artwork)}</div>', unsafe_allow_html=True)
                    st.page_link(page, label=label, use_container_width=True)


def page_header(title, subtitle, context):
    st.markdown(
        f'<header class="rs-title"><div class="rs-meta">{escape(context)}</div>'
        f'<h1>{escape(title)}</h1><p>{escape(subtitle)}</p></header>',
        unsafe_allow_html=True,
    )


def metric_card(label, value, sub=""):
    st.markdown(
        f'<div class="rs-metric"><span>{escape(label)}</span>'
        f'<strong>{escape(value)}</strong><small>{escape(sub)}</small></div>',
        unsafe_allow_html=True,
    )
