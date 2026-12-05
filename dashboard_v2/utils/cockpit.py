"""Scenario state and reusable cockpit controls."""
from base64 import b64encode
from html import escape

import streamlit as st

from .labels import label_for, ordered_options
from .scene import JUNCTION, LIGHT, ROAD, SPEED, SURFACE, WEATHER, code, icon, scene_svg

CROSSING = "pedestrian_crossing_physical_facilities_historic"
PRESETS = {
    "Urban Collision": ("urban", {ROAD: 6, JUNCTION: 6, SPEED: 30, WEATHER: 1, LIGHT: 1, SURFACE: 1}),
    "Highway Collision": ("highway", {ROAD: 3, JUNCTION: 0, SPEED: 70, WEATHER: 1, LIGHT: 1, SURFACE: 1}),
    "Adverse Weather": ("rain", {ROAD: 6, JUNCTION: 0, SPEED: 40, WEATHER: 2, LIGHT: 1, SURFACE: 2}),
    "Night Driving": ("night", {ROAD: 6, JUNCTION: 0, SPEED: 60, WEATHER: 1, LIGHT: 6, SURFACE: 1}),
}
INPUT_LABELS = {
    ROAD: "Road type", JUNCTION: "Junction layout", SPEED: "Speed limit",
    WEATHER: "Weather", LIGHT: "Lighting", SURFACE: "Road surface", CROSSING: "Pedestrian crossing",
    "has_motorcycle": "Motorcycle involved", "has_hgv": "Heavy goods vehicle involved",
    "n_vehicles": "Vehicles involved", "youngest_driver": "Mean driver age", "share_male": "Male drivers (%)",
    "driver_details_unknown": "Driver / vehicle details not recorded",
}


def default_scenario(meta):
    numeric = meta["numeric_defaults"]
    age = (int(numeric["min_driver_age"]) + int(numeric["max_driver_age"])) // 2
    return dict(
        meta["defaults"], hour=12, max_vehicle_age=int(numeric["max_vehicle_age"]),
        youngest_driver=age, oldest_driver=age, share_male=int(round(numeric["share_male"])),
        n_vehicles=int(numeric["n_vehicles"]), has_motorcycle=False, has_hgv=False,
        driver_details_unknown=False,
    )


def preset_scenario(meta, name):
    scenario = default_scenario(meta)
    for field, desired in PRESETS[name][1].items():
        options = ordered_options(field, meta)
        scenario[field] = next((value for value in options if code(value) == str(desired)), scenario[field])
    return scenario


def apply_preset(meta, name):
    scenario = preset_scenario(meta, name)
    st.session_state.rs_scenario = scenario
    st.session_state.rs_preset = name
    for field in (LIGHT, SURFACE, CROSSING, "n_vehicles", "youngest_driver", "share_male", "driver_details_unknown"):
        st.session_state[f"rs_input_{field}"] = scenario[field]


def update_input(field, value):
    st.session_state.rs_scenario[field] = value
    if field == "youngest_driver":
        st.session_state.rs_scenario["oldest_driver"] = value
    st.session_state.rs_preset = None


def update_from_widget(field):
    update_input(field, st.session_state[f"rs_input_{field}"])


def input_options(field, widget, **kwargs):
    key = f"rs_input_{field}"
    if key not in st.session_state:
        st.session_state[key] = st.session_state.rs_scenario[field]
    return widget(INPUT_LABELS[field], key=key, on_change=update_from_widget, args=(field,), **kwargs)


def tiles(group, options, on_select, *, per_row=3):
    styles = []
    for index, (_, _, svg, _) in enumerate(options):
        encoded = b64encode(svg.encode()).decode("ascii")
        styles.append(f'.st-key-rs_tile_{group}_{index}{{--rs-icon:url("data:image/svg+xml;base64,{encoded}")}}')
    st.markdown(f"<style>{''.join(styles)}</style>", unsafe_allow_html=True)
    for start in range(0, len(options), per_row):
        row = options[start:start + per_row]
        for index, (column, (value, label, _, selected)) in enumerate(zip(st.columns(len(row)), row), start):
            with column, st.container(key=f"rs_tile_{group}_{index}"):
                st.button(
                    label, key=f"rs_select_{group}_{index}", type="primary" if selected else "secondary",
                    use_container_width=True, on_click=on_select, args=(value,),
                    help=f"{label} (selected)" if selected else label,
                )


def option_tiles(field, meta, artwork):
    selected = st.session_state.rs_scenario[field]
    tiles(
        field,
        [(value, label_for(field, value), artwork(value), selected == value)
         for value in ordered_options(field, meta)],
        lambda value: update_input(field, value),
    )


def scenario_preview(scenario):
    chips = [label_for(field, scenario[field]) for field in (ROAD, JUNCTION, WEATHER, LIGHT, SURFACE)]
    chips.append(f"Vehicles: {scenario['n_vehicles']}")
    if scenario["has_motorcycle"]:
        chips.append("Motorcycle flagged")
    if scenario["has_hgv"]:
        chips.append("HGV flagged")
    tags = "".join(f"<span>{escape(label)}</span>" for label in chips)
    st.markdown(
        '<section class="rs-preview"><header><strong>Live scenario preview</strong>'
        '<span class="rs-meta">Illustration · No collision physics</span></header>'
        f'{scene_svg(scenario)}<footer>{tags}</footer></section>',
        unsafe_allow_html=True,
    )


def display_input(field, value):
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if field == "share_male":
        return f"{value}%"
    if field in {ROAD, JUNCTION, SPEED, WEATHER, LIGHT, SURFACE, CROSSING}:
        return label_for(field, value)
    return str(value)
