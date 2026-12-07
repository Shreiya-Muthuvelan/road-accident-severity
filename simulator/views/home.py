from html import escape

import streamlit as st

from utils.model_loader import require_bundle


def metrics_section(title, cards):
    entries = "".join(
        f'<div class="overview-metric"><dt>{escape(label)}</dt><dd>{escape(value)}</dd>'
        + (f'<p>{escape(detail)}</p>' if detail else "")
        + "</div>"
        for label, value, detail in cards
    )
    return f'<section><h3>{escape(title)}</h3><dl class="overview-grid">{entries}</dl></section>'


def render_home():
    bundle = require_bundle()
    meta, artifact = bundle.meta, bundle.artifact
    years = f"{meta['years'][0]}–{meta['years'][-1]}"
    holdout = meta["holdout"]

    dataset = metrics_section("Dataset at a glance", [
        ("Recorded collisions", f"{meta['n_rows']:,}", ""),
        ("Dataset years", years, ""),
        ("Serious / Fatal share", f"{meta['base_rate']:.1%}", ""),
        ("Model inputs", str(meta["n_features"]), "After feature engineering"),
    ])
    performance = metrics_section("Model performance", [
        ("Algorithm", artifact["model_name"].upper(), f"Imbalance strategy {artifact['strategy']}"),
        ("Evaluation threshold", "0.50", "Used for the reported holdout metrics"),
        ("Holdout ROC-AUC", f"{holdout['roc_auc']:.3f}", f"PR-AUC {holdout['pr_auc']:.3f}"),
        ("Holdout recall", f"{holdout['recall']:.0%}", f"Precision {holdout['precision']:.0%}"),
    ])

    st.html(f"""
        <article class="roadsense-overview">
            <header class="overview-hero">
                <p class="overview-source">UK STATS19 <span>{escape(years)}</span></p>
                <h2>Road collision severity</h2>
                <p>Explore how the XGBoost model classifies recorded UK road collisions.</p>
            </header>
            {dataset}
            {performance}
        </article>
    """)
