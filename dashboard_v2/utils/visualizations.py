import plotly.graph_objects as go

CREAM, SAGE, GOLD = "#f3efdb", "#a6d9bb", "#ebcd82"
PANEL, GRID = "#172c26", "#38564d"
FONT = "Segoe UI, sans-serif"


def probability_gauge(p, threshold):
    score, cut = p * 100, threshold * 100
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": "%", "valueformat": ".1f", "font": {"size": 48, "color": CREAM}},
        title={"text": "Serious / Fatal probability", "font": {"size": 15, "color": CREAM}},
        gauge={
            "axis": {"range": [0, 100], "tickvals": [0, 25, 50, 75, 100], "ticksuffix": "%"},
            "bgcolor": PANEL, "borderwidth": 0,
            "bar": {"color": GOLD if p >= threshold else SAGE, "thickness": .37},
            "steps": [{"range": [0, cut], "color": GRID}, {"range": [cut, 100], "color": "#574d33"}],
            "threshold": {"line": {"color": CREAM, "width": 4}, "thickness": .92, "value": cut},
        },
    ))
    fig.update_layout(
        height=285, margin=dict(l=32, r=32, t=60, b=18), paper_bgcolor=PANEL,
        font_family=FONT, font_color=CREAM,
    )
    return fig


def shap_chart(contributions):
    names, values = zip(*contributions)
    fig = go.Figure(go.Bar(
        x=values, y=[name.replace("_", " ").capitalize() for name in names], orientation="h",
        marker_color=[GOLD if value >= 0 else SAGE for value in values],
        hovertemplate="%{y}<br>%{x:+.3f} log-odds<extra></extra>",
    ))
    fig.update_xaxes(title="Contribution to Serious / Fatal log-odds", zerolinecolor=CREAM, gridcolor=GRID)
    fig.update_yaxes(autorange="reversed", automargin=True)
    fig.update_layout(
        height=360, margin=dict(l=12, r=22, t=14, b=48),
        paper_bgcolor=PANEL, plot_bgcolor=PANEL, font_family=FONT, font_color=CREAM,
    )
    return fig
