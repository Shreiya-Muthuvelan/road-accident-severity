import streamlit as st

from utils.cockpit_component import ADVANCED_ORDER, FIELD_NAMES
from utils.labels import label_for
from utils.model_loader import require_bundle
from utils.theme import metric_card
from utils.visualizations import probability_gauge, shap_chart


EXPLANATION_LABELS = {
    **{name: FIELD_NAMES[name] for name in ADVANCED_ORDER},
    "mean_driver_age": "Mean driver age",
    "share_male_drivers": "Male drivers (%)",
    "n_vehicles_listed": "Vehicles involved",
}


def display_input(field, value):
    if field == "driver_details_unknown":
        value = not value
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if field == "share_male":
        return f"{value}%"
    return label_for(field, value) if isinstance(value, str) else str(value)


def show_prediction(run, bundle):
    prediction = run["prediction"]
    gauge, metrics = st.columns([1.45, 1])
    with gauge:
        st.plotly_chart(probability_gauge(prediction.p_severe, prediction.threshold),
                        use_container_width=True, theme=None, config={"displayModeBar": False})
    with metrics:
        metric_card("Predicted severity", prediction.label)
        metric_card("Slight probability", f"{prediction.p_slight:.1%}")
        metric_card("Decision threshold", f"{prediction.threshold:.1%}",
                    f"Dataset Serious / Fatal share {bundle.meta['base_rate']:.1%}")
    st.caption("These are model estimates for a hypothetical recorded collision. Verified collision outcomes come from observed data.")

    with st.expander("Local model explanation · TreeSHAP"):
        explanation = run["explanation"]
        contributions = [
            (EXPLANATION_LABELS[name], value) for name, value in explanation[0]
            if name in EXPLANATION_LABELS
        ] if explanation is not None else []
        if contributions:
            baseline = explanation[1]
            st.plotly_chart(shap_chart(contributions), theme=None, use_container_width=True,
                            config={"displayModeBar": False})
            st.caption(
                f"Shown contributions are for inputs available in the cockpit. The model baseline is {baseline:+.3f} log-odds. "
                "Positive values push the model toward Serious / Fatal and negative values push it toward Slight."
            )
        else:
            st.info("Local feature contributions for the cockpit inputs are unavailable for this result.")


def comparison(a, b):
    st.subheader("What-if comparison")
    left, right = st.columns(2)
    for name, column, run in (("Scenario A", left, a), ("Scenario B", right, b)):
        with column:
            if run is None:
                st.info("Change one or more inputs and run Scenario B.")
                continue
            result = run["prediction"]
            metric_card(name, f"{result.p_severe:.1%}",
                        f"Serious / Fatal probability · Predicted {result.label} · Slight {result.p_slight:.1%}")
    if b is None:
        return
    delta = (b["prediction"].p_severe - a["prediction"].p_severe) * 100
    st.markdown(f"**Change in Serious / Fatal probability (B − A)**  {delta:+.2f} percentage points")
    changes = [
        {"Changed input": FIELD_NAMES[field], "Scenario A": display_input(field, a["inputs"][field]),
         "Scenario B": display_input(field, b["inputs"][field])}
        for field in ADVANCED_ORDER
        if a["inputs"][field] != b["inputs"][field]
    ]
    if changes:
        st.dataframe(changes, hide_index=True, use_container_width=True)
    else:
        st.caption("Both runs used the same inputs.")
    st.caption("The difference compares two model outputs. It does not estimate a causal effect.")


latest = st.session_state.get("rs_latest")
if latest is not None:
    st.subheader("Last run details")
    show_prediction(latest, require_bundle())
    a = st.session_state.get("rs_a")

    def save_a():
        st.session_state.rs_a = st.session_state.rs_latest
        st.session_state.pop("rs_b", None)

    def clear_comparison():
        st.session_state.pop("rs_a", None)
        st.session_state.pop("rs_b", None)

    if a is None:
        st.button("Save last run as Scenario A", on_click=save_a)
    else:
        comparison(a, st.session_state.get("rs_b"))
        left, right = st.columns(2)
        with left:
            st.button("Replace Scenario A with last run", on_click=save_a)
        with right:
            st.button("Clear comparison", on_click=clear_comparison)
