from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import sqlite3
import streamlit as st

ROOT = Path(__file__).parent
DB_PATH = ROOT / "data" / "nyc_infrastructure.sqlite"

LABELS = {
    "seasonal_baseline": "Last year",
    "poisson_regression": "Poisson regression",
    "hist_gradient_boosting": "Gradient boosting",
    "type_rate_baseline": "Group rate",
    "logistic_regression": "Logistic regression",
    "hist_gradient_boosting_classifier": "Gradient boosting",
}
ACTUAL = "#8ECAE6"
PREDICTED = "#EE9B00"
TEAL = "#2A9D8F"
CORAL = "#E76F51"

st.set_page_config(page_title="NYC street requests", layout="wide")
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.4rem; padding-bottom: 2rem;}
    div[data-testid="stMetric"] {
        background: rgba(255, 255, 255, 0.04);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        padding: 0.6rem 0.8rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("NYC street-maintenance requests")
st.caption("What the pipeline saved: request volume, which model won, and where next week's work is likely to land.")

if not DB_PATH.exists():
    st.error("The database is not in data/nyc_infrastructure.sqlite yet. Run pipeline.py, then reload this page.")
    st.stop()


@st.cache_data
def read_sql(sql, params=()):
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def style(figure, height=420):
    figure.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#E6EDF2",
        legend_title="",
        height=height,
        margin=dict(l=10, r=10, t=10, b=10),
    )
    figure.update_xaxes(gridcolor="rgba(255,255,255,0.08)", title="")
    figure.update_yaxes(gridcolor="rgba(255,255,255,0.08)")
    return figure


def metric_value(frame, model_name, metric_name):
    match = frame.loc[
        (frame["model_name"] == model_name) & (frame["metric_name"] == metric_name),
        "metric_value",
    ]
    return float(match.iloc[0])


districts = read_sql(
    """
    SELECT boro_cd, district_name
    FROM community_district
    ORDER BY boro_cd
    """
)
groups = read_sql(
    "SELECT DISTINCT complaint_type FROM weekly_demand ORDER BY complaint_type"
)["complaint_type"].tolist()
metrics = read_sql("SELECT model_name, metric_name, metric_value, notes FROM model_metric")
totals = read_sql(
    """
    SELECT
      SUM(CASE WHEN left_unfixed = 1 THEN 1 ELSE 0 END) AS past_due,
      SUM(CASE WHEN left_unfixed IS NOT NULL THEN 1 ELSE 0 END) AS labeled
    FROM complaint
    """
).iloc[0]
kept = int(read_sql("SELECT row_count FROM load_audit WHERE step = 'kept'").iloc[0, 0])
came_back = int(read_sql("SELECT row_count FROM load_audit WHERE step = 'came_back'").iloc[0, 0])
weeks_saved = int(read_sql("SELECT COUNT(*) FROM week_calendar").iloc[0, 0])

count_winner = metrics.loc[
    (metrics["model_name"] == "load_forecast") & (metrics["metric_name"] == "selected_model"),
    "notes",
].iloc[0]

past_due_winner = metrics.loc[
    (metrics["model_name"] == "unfixed_score") & (metrics["metric_name"] == "selected_model"),
    "notes",
].iloc[0]

one, two, three, four = st.columns(4)
one.metric("Requests kept", f"{kept:,}")
two.metric("Districts", f"{len(districts)}")
three.metric("Came back within 90 days", f"{came_back:,}")
four.metric("Labeled past due", f"{int(totals.past_due):,}")
st.caption(
    f"{weeks_saved} finished weeks. "
    f"{int(totals.past_due):,} of {int(totals.labeled):,} labeled requests went past due."
)

st.subheader("Which model won")
count_scores = metrics.loc[metrics["metric_name"] == "mae"].copy()
count_scores["model"] = count_scores["model_name"].map(LABELS)
count_scores["result"] = count_scores["model_name"].map(
    lambda name: "Winner" if name == count_winner else "Compared"
)
past_scores = metrics.loc[metrics["metric_name"] == "average_precision"].copy()
past_scores["model"] = past_scores["model_name"].map(LABELS)
past_scores["result"] = past_scores["model_name"].map(
    lambda name: "Winner" if name == past_due_winner else "Compared"
)
score_left, score_right = st.columns(2)
count_fig = px.bar(
    count_scores,
    x="model",
    y="metric_value",
    color="result",
    color_discrete_map={"Winner": TEAL, "Compared": "#5C6B73"},
)
count_fig.update_yaxes(title="MAE")
score_left.plotly_chart(style(count_fig, 340), width="stretch")
score_left.caption(
    f"Weekly counts. {LABELS[count_winner]} won with MAE {metric_value(metrics, count_winner, 'mae'):.3f}. "
    f"Last year was {metric_value(metrics, 'seasonal_baseline', 'mae'):.3f}. Lower is better."
)
past_fig = px.bar(
    past_scores,
    x="model",
    y="metric_value",
    color="result",
    color_discrete_map={"Winner": TEAL, "Compared": "#5C6B73"},
)
past_fig.update_yaxes(title="Average precision")
score_right.plotly_chart(style(past_fig, 340), width="stretch")
score_right.caption(
    f"Past-due chance. {LABELS[past_due_winner]} won with average precision "
    f"{metric_value(metrics, past_due_winner, 'average_precision'):.3f}. "
    f"The group rate was {metric_value(metrics, 'type_rate_baseline', 'average_precision'):.3f}. Higher is better."
)

st.sidebar.header("One district")
district_name = st.sidebar.selectbox("District", districts["district_name"].tolist())
complaint = st.sidebar.selectbox("Complaint group", groups, index=groups.index("Street Condition"))
boro_cd = int(districts.loc[districts["district_name"] == district_name, "boro_cd"].iloc[0])

st.subheader(f"{district_name}: {complaint}")
st.caption(
    "Actual counts cover the last 52 finished weeks. "
    "Predictions begin on the 12 test weeks and continue through the next four Mondays."
)
series = read_sql(
    """
    SELECT w.week_start,
           w.complaint_count AS actual,
           f.predicted_count AS predicted
    FROM weekly_demand w
    LEFT JOIN load_forecast f
      ON f.boro_cd = w.boro_cd
     AND f.complaint_type = w.complaint_type
     AND f.week_start = w.week_start
    WHERE w.boro_cd = ?
      AND w.complaint_type = ?
    UNION
    SELECT f.week_start, NULL, f.predicted_count
    FROM load_forecast f
    WHERE f.boro_cd = ?
      AND f.complaint_type = ?
      AND f.is_holdout = 0
    ORDER BY week_start
    """,
    (boro_cd, complaint, boro_cd, complaint),
)
shown = pd.concat(
    [series.dropna(subset=["actual"]).tail(52), series.loc[series["actual"].isna()]],
    ignore_index=True,
).drop_duplicates("week_start")
trend = go.Figure()
trend.add_trace(go.Scatter(
    x=shown["week_start"], y=shown["actual"], name="Actual", mode="lines",
    line=dict(color=ACTUAL, width=2.5),
))
trend.add_trace(go.Scatter(
    x=shown["week_start"], y=shown["predicted"], name="Predicted", mode="lines",
    line=dict(color=PREDICTED, width=2.5),
))
trend.update_yaxes(title="Requests")
st.plotly_chart(style(trend), width="stretch")

next_week = read_sql(
    """
    SELECT d.district_name, f.predicted_count, f.week_start
    FROM load_forecast f
    JOIN community_district d ON d.boro_cd = f.boro_cd
    WHERE f.complaint_type = ?
      AND f.week_start = (SELECT MIN(week_start) FROM load_forecast WHERE is_holdout = 0)
    ORDER BY f.predicted_count DESC
    """,
    (complaint,),
)
st.subheader(f"Next week: {complaint}, week of {next_week['week_start'].iloc[0]}")
st.caption("The first future week, ranked by the winning model's predicted count.")
forecast_bars = px.bar(next_week, x="district_name", y="predicted_count", color_discrete_sequence=[TEAL])
forecast_bars.update_yaxes(title="Predicted requests")
forecast_bars.update_xaxes(tickangle=-45)
st.plotly_chart(style(forecast_bars, 480), width="stretch")

st.subheader("Across the city")
citywide = read_sql(
    """
    SELECT week_start, SUM(complaint_count) AS requests
    FROM weekly_demand
    GROUP BY week_start
    ORDER BY week_start
    """
)
city_fig = px.line(citywide, x="week_start", y="requests", color_discrete_sequence=[ACTUAL])
city_fig.update_yaxes(title="Requests")
st.plotly_chart(style(city_fig), width="stretch")
st.caption("Every district and complaint group added together, for each finished week.")

by_group = read_sql(
    """
    SELECT complaint_type, SUM(complaint_count) AS requests
    FROM weekly_demand
    GROUP BY complaint_type
    ORDER BY requests DESC
    """
)
past_due_group = read_sql(
    """
    SELECT type_group,
           AVG(left_unfixed) AS past_due_share
    FROM complaint
    WHERE left_unfixed IS NOT NULL
    GROUP BY type_group
    ORDER BY past_due_share DESC
    """
)
group_left, group_right = st.columns(2)
volume = px.bar(by_group, x="complaint_type", y="requests", color_discrete_sequence=[TEAL])
volume.update_yaxes(title="Requests")
volume.update_xaxes(tickangle=-35)
group_left.plotly_chart(style(volume, 400), width="stretch")
group_left.caption("Total requests kept, by complaint group.")
late = px.bar(past_due_group, x="type_group", y="past_due_share", color_discrete_sequence=[CORAL])
late.update_yaxes(title="Past-due share", tickformat=".0%")
late.update_xaxes(tickangle=-35)
group_right.plotly_chart(style(late, 400), width="stretch")
group_right.caption("Share of labeled requests that went past the 14-day mark.")

boroughs = read_sql(
    """
    SELECT b.borough_name,
           AVG(c.hours_to_close) AS avg_hours,
           AVG(c.came_back) AS came_back_share
    FROM complaint c
    JOIN borough b ON b.borough_code = c.borough_code
    GROUP BY b.borough_code, b.borough_name
    ORDER BY b.borough_code
    """
)
pavement = read_sql(
    """
    SELECT b.borough_name, p.share_fair_or_poor, p.mean_rating
    FROM district_pavement p
    JOIN borough b ON b.borough_code = p.borough_code
    ORDER BY b.borough_code
    """
)
road_left, road_right = st.columns(2)
pavement_fig = px.bar(
    pavement, x="borough_name", y="share_fair_or_poor", color_discrete_sequence=[CORAL]
)
pavement_fig.update_yaxes(title="Fair or poor", tickformat=".0%")
road_left.plotly_chart(style(pavement_fig, 360), width="stretch")
road_left.caption("Share of rated pavement miles that are fair or poor. The rating is borough-wide.")
hours_fig = px.bar(boroughs, x="borough_name", y="avg_hours", color_discrete_sequence=[TEAL])
hours_fig.update_yaxes(title="Average hours")
road_right.plotly_chart(style(hours_fig, 360), width="stretch")
road_right.caption("Average hours from open to close, for requests that have a close time.")

came_fig = px.bar(boroughs, x="borough_name", y="came_back_share", color_discrete_sequence=["#E9C46A"])
came_fig.update_yaxes(title="Came-back share", tickformat=".0%")
st.plotly_chart(style(came_fig, 340), width="stretch")
st.caption("Share of requests that followed another close at the same cross streets within 90 days.")
