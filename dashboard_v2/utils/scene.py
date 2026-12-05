"""Original vector illustrations for the RoadSense cockpit."""
from html import escape

from .labels import label_for

ROAD = "road_type"
JUNCTION = "junction_detail_historic"
WEATHER = "weather_conditions"
LIGHT = "light_conditions"
SPEED = "speed_limit"
SURFACE = "road_surface_conditions"

ICONS = {
    "home": '<path d="m3 11 9-8 9 8v9H3z M9 20v-6h6v6"/>',
    "cockpit": '<path d="M3 17a9 9 0 1 1 18 0 M12 15l4-5 M7 15h.01 M12 8h.01 M17 15h.01"/><circle cx="12" cy="15" r="1"/>',
    "urban": '<path d="M3 21V9h6v12m0-16h7v16m0-11h5v11M2 21h20M12 8h1m-1 4h1m-7 1h1m11 1h1"/>',
    "highway": '<path d="M4 22 8 2m12 20L16 2M12 2v4m0 4v4m0 4v4"/>',
    "sun": '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19m0-14-1.5 1.5m-11 11L5 19"/>',
    "rain": '<path d="M6 15a4 4 0 1 1 .5-8A6 6 0 0 1 18 8a3.5 3.5 0 0 1 0 7M8 16l-2 4m7-4-2 4m7-4-2 4"/>',
    "snow": '<path d="M12 2v20M3.3 7l17.4 10M3.3 17 20.7 7M9 4l3 3 3-3m-6 16 3-3 3 3"/>',
    "fog": '<path d="M5 12a4 4 0 0 1 2-7 5 5 0 0 1 9 1 3 3 0 0 1 2 6H5Zm-3 4h20M5 20h14"/>',
    "wind": '<path d="M2 8h13a2.5 2.5 0 1 0-2.5-2.5M2 12h18a2 2 0 1 1-2 2m-16 2h9a2.5 2.5 0 1 1-2.5 2.5"/>',
    "night": '<path d="M20 15A8.5 8.5 0 0 1 9 4a8.6 8.6 0 1 0 11 11ZM17 3v4m-2-2h4"/>',
    "car": '<path d="M3 18v-6l2-5h14l2 5v6H3Zm0-6h18M6 15h2m8 0h2M5 18v2m14-2v2"/>',
    "truck": '<path d="M2 5h13v13H2zM15 10h4l3 4v4h-7"/><circle cx="6" cy="18" r="2"/><circle cx="18" cy="18" r="2"/>',
    "bike": '<circle cx="5" cy="17" r="3"/><circle cx="19" cy="17" r="3"/><path d="m5 17 4-6 4 6h6l-3-9h-3M7 10h4"/>',
    "other": '<circle cx="12" cy="12" r="9"/><path d="M9 9a3 3 0 0 1 6 0c0 2-3 2-3 4m0 4h.01"/>',
}


def icon(name):
    return (
        '<svg viewBox="0 0 24 24" fill="none" stroke="#bcdec8" stroke-width="1.55" '
        'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
        f'{ICONS[name]}</svg>'
    )


def code(value):
    return str(value).split(".")[0]


def weather_icon(value):
    return {
        "1": "sun", "2": "rain", "3": "snow", "4": "wind",
        "5": "rain", "6": "snow", "7": "fog",
    }.get(code(value), "other")


def road_geometry(road, junction):
    """Use the same road geometry for the live scene and option thumbnails."""
    circular = road == "1" or junction in {"1", "2"}
    if circular:
        radius = 63 if junction == "2" else 84
        paths = [f"M-30 180H{360-radius} M{360+radius} 180H750"]
        if junction not in {"8", "9"}:
            paths.append(f"M360 -30V{180-radius}")
        if junction in {"1", "6", "7"}:
            paths.append(f"M360 {180+radius}V390")
        if junction in {"5", "7", "9"}:
            paths.append("M414 230Q470 275 585 390")
        elif junction == "8":
            paths.append(f"M360 {180+radius}V310")
        return paths, radius
    base = "M-30 180H750"
    if road in {"7", "12"}:
        base = "M-30 180H245 Q415 180 525 99 T750 48"
    elif road == "3":
        base = "M-30 156H750 M-30 204H750"
    branches = {
        "3": "M360 -30V180", "5": "M410 180Q525 180 750 318",
        "6": "M360 -30V390", "7": "M360 -30V390 M360 180L575 390",
        "8": "M360 180V295", "9": "M360 180L505 390",
    }
    return [base, *([branches[junction]] if junction in branches else [])], 0


def road_art(road, junction):
    paths, radius = road_geometry(road, junction)
    width = 39 if road == "3" and not radius else 64
    art = []
    for stroke, thickness, dash in [
        ("#8b9c91", width + 8, ""), ("#333d3d", width, ""), ("#e1d9b8", 2.3, 'stroke-dasharray="12 11"'),
    ]:
        art.extend(f'<path d="{path}" fill="none" stroke="{stroke}" stroke-width="{thickness}" {dash}/>' for path in paths)
        if radius:
            art.append(f'<circle cx="360" cy="180" r="{radius}" fill="none" stroke="{stroke}" stroke-width="{thickness}" {dash}/>')
    if road == "2" and not radius:
        art.append('<path d="M220 195h38l-10-7m10 7-10 7M500 195h38l-10-7m10 7-10 7" fill="none" stroke="#e1d9b8" stroke-width="3"/>')
    return "".join(art)


def road_thumbnail(column, value):
    road = code(value) if column == ROAD else "6"
    junction = code(value) if column == JUNCTION else "0"
    if code(value) == "Missing":
        return icon("other")
    return f'<svg viewBox="100 17 520 326" aria-hidden="true">{road_art(road, junction)}</svg>'


def vehicle(kind, x, y, angle, color, night):
    headlight = '<path d="M16 -8 72 -21V21L16 8Z" fill="#f7dfa0" opacity=".24"/>' if night else ""
    if kind == "bike":
        silhouette = '<rect x="-17" y="-3" width="34" height="6" rx="3" fill="#101918"/><rect x="-9" y="-7" width="18" height="14" rx="5"/><path d="M9-8V8" stroke="#f4ead7" stroke-width="2"/>'
    elif kind == "truck":
        silhouette = '<rect x="-25" y="-11" width="50" height="22" rx="4"/><rect x="-22" y="-8" width="30" height="16" rx="2" fill="#d6d2b4"/><path d="M17-8v16" stroke="#304643" stroke-width="4"/>'
    else:
        silhouette = '<rect x="-20" y="-10" width="40" height="20" rx="7"/><rect x="-10" y="-7" width="7" height="14" rx="2" fill="#304643"/><rect x="6" y="-7" width="6" height="14" rx="2" fill="#304643"/>'
    return f'<g transform="translate({x} {y}) rotate({angle})" fill="{color}">{headlight}{silhouette}</g>'


def scene_svg(scenario):
    road, junction, weather, light = (code(scenario[key]) for key in (ROAD, JUNCTION, WEATHER, LIGHT))
    night = light in {"4", "5", "6", "7"}
    terrain = "#172e2a" if night else "#365748"
    trees = "".join(
        f'<circle cx="{x}" cy="{y}" r="{r}" fill="#101f1b"/><circle cx="{x-4}" cy="{y-5}" r="{r-4}" fill="#659176"/>'
        for x, y, r in [(72, 106, 22), (147, 71, 15), (210, 104, 20), (590, 72, 24),
                        (649, 95, 16), (125, 278, 26), (59, 305, 18), (210, 315, 14), (660, 284, 24)]
    )
    kinds = [kind for key, kind in (("has_hgv", "truck"), ("has_motorcycle", "bike")) if scenario[key]]
    total = scenario["n_vehicles"]
    kinds = (kinds + ["car"] * total)[:total]
    positions = [(108, 194, 0), (584, 166, 180), (176, 194, 0), (650, 166, 180),
                 (242, 194, 0), (518, 166, 180), (42, 194, 0), (708, 166, 180)]
    if scenario[ROAD] != "Missing":
        if road == "3" and junction not in {"1", "2"}:
            positions = [(x, 205 if angle == 0 else 155, angle) for x, y, angle in positions]
        elif road in {"7", "12"} and junction not in {"1", "2"}:
            positions = [(108, 193, 0), (581, 62, -28), (176, 193, 0), (650, 42, -17),
                         (242, 192, 0), (515, 95, -31), (44, 194, 0), (709, 40, 0)]
        elif road == "2" and junction not in {"1", "2"}:
            positions = [(x, y, 0) for x, y, _ in positions]
    vehicles = "".join(
        vehicle(kind, *position, ["#e9cc87", "#9ecdb9", "#b2bbc9"][index % 3], night)
        for index, (kind, position) in enumerate(zip(kinds, positions))
    )
    atmosphere = ""
    if night:
        lamps = '<circle cx="215" cy="150" r="65" fill="url(#rs-lamp)"/><circle cx="520" cy="220" r="65" fill="url(#rs-lamp)"/>' if light == "4" else ""
        atmosphere += f'<rect width="720" height="360" fill="#06121d" opacity=".35"/>{lamps}'
    if weather in {"2", "5", "3", "6"}:
        pattern = '<path d="m6 3-4 10m21 13-4 10" stroke="#baebf7" stroke-width="1.3"/>' if weather in {"2", "5"} else '<circle cx="8" cy="6" r="1.4" fill="#edf5ef"/><circle cx="25" cy="29" r="1.8" fill="#edf5ef"/>'
        atmosphere += f'<defs><pattern id="rs-precip" width="37" height="43" patternUnits="userSpaceOnUse">{pattern}</pattern></defs><rect class="rs-precip" width="720" height="360" fill="url(#rs-precip)" opacity=".5"/>'
    if weather == "7":
        atmosphere += '<rect width="720" height="360" fill="#cfdfda" opacity=".35"/><path d="M0 112H720M0 236H720" stroke="#dce9e4" stroke-opacity=".22" stroke-width="40"/>'

    speed = code(scenario[SPEED])
    sign = (
        '<g transform="translate(640 278)"><circle r="38" fill="#fffaf0" stroke="#c95746" stroke-width="7"/>'
        f'<text y="1" dominant-baseline="middle" text-anchor="middle" fill="#192823" font-size="30" font-weight="800">{escape(speed)}</text>'
        '<text y="56" text-anchor="middle" fill="#fffaf0" font-size="13" font-weight="700">mph</text></g>'
        if speed.isdecimal() else ""
    )
    title = ", ".join(label_for(key, scenario[key]) for key in (ROAD, JUNCTION, SPEED, WEATHER, LIGHT))
    title += f", {total} vehicles"
    if scenario["has_motorcycle"] and scenario["has_hgv"] and total == 1:
        title += ", both vehicle flags selected"
    return f'''<svg class="rs-scene" viewBox="0 0 720 360" role="img" aria-label="{escape(title, quote=True)}">
        <defs>
          <pattern id="rs-grid" width="24" height="24" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1" fill="#bdd8c0" opacity=".16"/></pattern>
          <radialGradient id="rs-lamp"><stop stop-color="#f7dfa0" stop-opacity=".32"/><stop offset="1" stop-color="#f7dfa0" stop-opacity="0"/></radialGradient>
        </defs>
        <rect width="720" height="360" fill="{terrain}"/><rect width="720" height="360" fill="url(#rs-grid)"/>
        <g opacity=".43">{trees}</g>{road_art(road, junction)}{vehicles}{atmosphere}{sign}
        </svg>'''
