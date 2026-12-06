"""Connect the supplied cockpit to the existing scenario and prediction pipeline."""
import logging

import streamlit as st
import streamlit.components.v1 as components

from . import DASH_ROOT
from .cockpit import default_scenario
from .explanations import local_contributions
from .labels import label_for, ordered_options
from .prediction import predict
from .preprocessing import build_raw_row

logger = logging.getLogger(__name__)
component = components.declare_component("roadsense_cockpit", path=DASH_ROOT / "component")

WEATHER = {"Clear": "1.0", "Rain": "2.0", "Fog": "7.0"}
ROADS = ("Straight", "Junction", "Curve")
VEHICLES = ("Car", "Motorcycle", "Truck")
DEFAULT_DRAFT = {"speed": 40, "weather": "Clear", "road": "Junction", "vehicle": "Car", "advanced": {}}
DEMO_PRESETS = {
    "severe": {
        "speed": 70, "weather": "Clear", "road": "Straight", "vehicle": "Motorcycle",
        "advanced": {
            "has_motorcycle": True, "has_hgv": True, "n_vehicles": 2,
            "road_type": "6.0", "junction_detail_historic": "0.0",
            "light_conditions": "6.0", "road_surface_conditions": "4.0",
            "weather_conditions": "4.0", "share_male": 100, "youngest_driver": 70,
            "driver_details_unknown": False, "pedestrian_crossing_physical_facilities_historic": "0.0",
        },
    },
    "slight": {
        "speed": 30, "weather": "Clear", "road": "Straight", "vehicle": "Car",
        "advanced": {
            "has_motorcycle": False, "has_hgv": False, "n_vehicles": 2,
            "road_type": "6.0", "junction_detail_historic": "0.0",
            "light_conditions": "1.0", "road_surface_conditions": "1.0",
            "weather_conditions": "1.0", "share_male": 50, "youngest_driver": 39,
            "driver_details_unknown": False, "pedestrian_crossing_physical_facilities_historic": "0.0",
        },
    },
}
FIELD_NAMES = {
    "has_motorcycle": "Motorcycle involved",
    "driver_details_unknown": "Driver / vehicle details recorded",
    "junction_detail_historic": "Junction layout",
    "speed_limit": "Speed limit",
    "road_surface_conditions": "Road surface",
    "share_male": "Male drivers (%)",
    "light_conditions": "Light conditions",
    "youngest_driver": "Mean driver age",
    "road_type": "Road type",
    "has_hgv": "Heavy goods vehicle involved",
    "pedestrian_crossing_physical_facilities_historic": "Pedestrian crossing facilities",
    "weather_conditions": "Weather",
    "n_vehicles": "Vehicles involved",
}
ADVANCED_ORDER = (
    "has_motorcycle", "driver_details_unknown", "junction_detail_historic", "speed_limit",
    "road_surface_conditions", "share_male", "light_conditions", "youngest_driver", "road_type",
    "has_hgv", "pedestrian_crossing_physical_facilities_historic", "weather_conditions", "n_vehicles",
)


def advanced_fields(meta):
    defaults = default_scenario(meta)
    bounds = {"youngest_driver": meta["driver_age_bounds"], "share_male": (0, 100)}
    flags = {"has_motorcycle", "has_hgv", "driver_details_unknown"}
    fields = []
    for name in ADVANCED_ORDER:
        field = {"name": name, "label": FIELD_NAMES[name], "value": defaults[name]}
        if name in bounds:
            low, high = bounds[name]
            field.update(type="range", min=low, max=high)
        elif name in flags:
            yes = name != "driver_details_unknown"
            field.update(type="cards", options=[(yes, "Yes"), (not yes, "No")])
        elif name == "n_vehicles":
            field.update(type="cards", options=[(value, str(value)) for value in range(1, 9)])
        else:
            field.update(type="cards", options=[
                (value, label_for(name, value)) for value in ordered_options(name, meta)
            ])
        fields.append(field)
    return fields


def clean_draft(draft, fields, meta):
    speed = draft["speed"]
    if type(speed) is not int or f"{speed}.0" not in ordered_options("speed_limit", meta):
        raise ValueError("Unsupported speed limit")
    if draft["weather"] not in WEATHER or draft["road"] not in ROADS or draft["vehicle"] not in VEHICLES:
        raise ValueError("Unsupported scenario selection")

    advanced = {}
    for spec in fields:
        name = spec["name"]
        if name == "speed_limit":
            continue
        value = draft["advanced"].get(name, spec["value"])
        if spec["type"] == "range":
            valid = type(value) is int and spec["min"] <= value <= spec["max"]
        else:
            valid = any(type(value) is type(option) and value == option for option, _ in spec["options"])
        if not valid:
            raise ValueError(f"Invalid value for {name}")
        advanced[name] = value
    return {**{name: draft[name] for name in ("speed", "weather", "road", "vehicle")}, "advanced": advanced}


def model_scenario(draft, meta):
    advanced = draft["advanced"]
    junction = advanced["junction_detail_historic"] not in {"0.0", "Missing"}
    scenario = {
        **default_scenario(meta),
        "speed_limit": f"{draft['speed']}.0",
        "junction_control": "4.0" if junction else "Missing",
        "second_road_class": "6.0" if junction else "0.0",
        **advanced,
        "oldest_driver": advanced["youngest_driver"],
    }
    return scenario


def render_cockpit(active, pages, bundle):
    session = st.session_state
    fields = advanced_fields(bundle.meta)
    result = session.get("rs_latest")
    summary = None
    if result is not None:
        prediction = result["prediction"]
        summary = {
            "label": prediction.label, "severe": prediction.p_severe, "slight": prediction.p_slight,
            "threshold": prediction.threshold, "request": result.get("request"), "draft": result.get("draft"),
        }

    event = component(
        page=active, draft=session.get("rs_component_draft", DEFAULT_DRAFT),
        fields=fields, presets=DEMO_PRESETS, result=summary, feedback=session.get("rs_component_feedback"),
        key="roadsense_cockpit",
    )
    if not event or event["id"] == session.get("rs_component_event"):
        return
    session.rs_component_event = event["id"]
    action = event["action"]
    try:
        draft = clean_draft(event["draft"], fields, bundle.meta)
        session.rs_component_draft = draft
        session.rs_scenario = model_scenario(draft, bundle.meta)
    except (KeyError, TypeError, ValueError):
        if action == "predict":
            session.rs_component_feedback = {"request": event["id"], "message": "Check the scenario inputs and try again."}
            st.rerun()
        return

    if action == "navigate" and event["page"] in pages and event["page"] != active:
        st.switch_page(pages[event["page"]])
    if action != "predict" or active != "Simulator":
        return

    session.rs_component_feedback = None
    inputs = session.rs_scenario
    try:
        prediction = predict(bundle, build_raw_row(inputs, bundle.meta))
    except Exception:
        logger.exception("RoadSense prediction failed")
        session.rs_component_feedback = {
            "request": event["id"], "message": "The model could not evaluate this scenario. Try running it again.",
        }
    else:
        try:
            explanation = local_contributions(bundle, prediction)
        except Exception:
            logger.exception("RoadSense local explanation failed")
            explanation = None

        session.rs_latest = {
            "inputs": inputs, "prediction": prediction, "explanation": explanation,
            "request": event["id"], "draft": draft,
        }
        if session.get("rs_a") is not None:
            session.rs_b = session.rs_latest
    st.rerun()
