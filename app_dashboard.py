"""GradeLens: dashboard frontend for the existing Student Score Prediction project.

Keep dataset.py, model.py, train.py and the artifacts directory unchanged.
Place this file beside the original app.py and run:
    streamlit run app_dashboard.py
"""
import io
import json
import math

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from dataset import EXAMPLE, ROOT, STUDY_BANDS
from model import predict

ARTIFACTS = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS / "model.joblib"
REFERENCE_GRADE = 10  # Visual reference only; not a school policy or final grade.

st.set_page_config(page_title="GradeLens | Student Score Prediction", page_icon="🎓",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
.block-container {
    max-width: 1320px;
    padding-top: 2.2rem;
    padding-bottom: 2rem;
}
[data-testid="stSidebar"] {
    border-right: 1px solid color-mix(in srgb, currentColor 12%, transparent);
}
[data-testid="stMetric"] {
    border: 1px solid color-mix(in srgb, currentColor 13%, transparent);
    border-radius: 12px;
    padding: 1rem;
    min-height: 105px;
}
[data-testid="stMetricValue"] {font-size: 1.65rem;}
div[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 14px;
    border-color: color-mix(in srgb,currentColor 13%,transparent);
}
.stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {
    background: #087b82;
    border-color: #087b82;
    color: #ffffff;
    border-radius: 8px;
}
.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button[kind="primary"]:hover {
    background: #065e64;
    border-color: #065e64;
    color: #ffffff;
}
.gauge {
    width: min(238px,100%);
    aspect-ratio: 2/1;
    overflow: hidden;
    position: relative;
    margin: 1.25rem auto .5rem;
}
.gauge-disc {
    width: 100%;
    aspect-ratio: 1/1;
    border-radius: 50%;
    position: relative;
    background: conic-gradient(from 270deg, #087b82 0deg var(--grade-angle),
        color-mix(in srgb,currentColor 10%,transparent) var(--grade-angle) 180deg,
        transparent 180deg);
    -webkit-mask: radial-gradient(transparent 58%,black 59%);
    mask: radial-gradient(transparent 58%,black 59%);
}
.gauge-score {
    position: absolute;
    text-align: center;
    bottom: 0;
    left: 0;
    right: 0;
    font-size: 2.15rem;
    font-weight: 700;
    letter-spacing: -.06em;
    line-height: 1;
}
.gauge-score small {font-size: 1rem; font-weight: 400;letter-spacing: 0;opacity: .7;}
.gauge-scale {
    display: flex;justify-content: space-between;max-width: 238px;
    margin: 0 auto .65rem;font-size: .82rem;opacity: .7;
}
.grade-status {
    padding: .35rem .7rem;
    border-radius: 99px;
    background: color-mix(in srgb,#087b82 13%,transparent);
    text-align: center; font-size: .86rem;font-weight: 600;
    margin: .25rem auto .5rem; width: fit-content;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model(path, modified_ns):
    """The timestamp invalidates the cache when train.py replaces the model."""
    return joblib.load(path)


def run_prediction(model, records):
    """Call the existing trained model, preserving its input schema."""
    if records.empty:
        raise ValueError("Please provide at least one student record.")
    values = np.asarray(predict(model, records), dtype=float).reshape(-1)
    if len(values) != len(records) or not np.isfinite(values).all():
        raise ValueError("The model returned invalid or incomplete predictions.")
    return values


def grade_gauge(score):
    # Constrain only the visualization, never silently alter the model's output.
    angle = max(0.0, min(20.0, score)) * 9
    status = "At or above 10" if score >= REFERENCE_GRADE else "Below 10"
    if not 0 <= score <= 20:
        status = "Estimate outside the expected grade scale"
    st.markdown(
        f'<div role="img" aria-label="Estimated grade {score:.1f} out of 20">'
        f'<div class="gauge" style="--grade-angle:{angle:.2f}deg">'
        f'<div class="gauge-disc"></div>'
        f'<div class="gauge-score">{score:.1f}<small> / 20</small></div></div>'
        '<div class="gauge-scale"><span>0</span><span>20</span></div></div>'
        f'<div class="grade-status">{status}</div>',
        unsafe_allow_html=True,
    )
    if 0 <= score <= 20:
        st.caption(f"{score / 20:.1%} of the maximum score.")
    else:
        st.warning("The model returned a grade outside 0–20. Review the estimate.")


def prediction_page(model):
    st.title("Student performance")
    st.caption("Estimate a final Portuguese-language course grade after the second grading period.")
    entry_col, result_col = st.columns([1.1, 1], gap="medium")

    with entry_col:
        with st.container(border=True):
            st.subheader("Student details")
            st.caption("Enter the current academic information.")
            with st.form("score_form"):
                first, second = st.columns(2)
                first_grade = first.number_input("First period grade", 0, 20, 12)
                second_grade = second.number_input("Second period grade", 0, 20, 14)
                study_band = first.selectbox(
                    "Weekly study time", list(STUDY_BANDS), index=1,
                    format_func=STUDY_BANDS.get
                )
                failures = second.number_input("Past class failures", 0, 4, 0)
                submitted = st.form_submit_button("Predict final grade", type="primary",
                                                  use_container_width=True)
            if submitted:
                try:
                    student = pd.DataFrame(
                        [[first_grade, second_grade, study_band, failures]],
                        columns=EXAMPLE.columns
                    )
                    score = float(run_prediction(model, student)[0])
                except (ValueError, TypeError, KeyError) as error:
                    st.session_state.pop("last_prediction", None)
                    st.error(str(error))
                else:
                    st.session_state["last_prediction"] = {
                        "score": score, "g1": first_grade, "g2": second_grade,
                        "study": study_band, "failures": failures
                    }

    snapshot = st.session_state.get("last_prediction")
    with result_col:
        with st.container(border=True):
            st.subheader("Final grade estimate")
            if snapshot is None:
                st.markdown("### — / 20")
                st.info("Submit the student details to generate an estimate.")
            else:
                score = snapshot["score"]
                grade_gauge(score)
                change = score - snapshot["g2"]
                st.metric("Estimated change vs. second period", f"{change:+.1f} pts",
                          delta_color="off")
                st.caption("Based on the most recently submitted values.")

    if snapshot is not None:
        chart_col, detail_col = st.columns([1.6, 1], gap="medium")
        with chart_col:
            with st.container(border=True):
                st.subheader("Grade progression")
                st.caption("Observed grades compared with the model's final grade estimate.")
                grades = pd.DataFrame({
                    "Period": ["1. First period", "2. Second period", "3. Estimated final"],
                    "Observed grade": [snapshot["g1"], snapshot["g2"], None],
                    "Estimated grade": [None, None, snapshot["score"]],
                }).set_index("Period")
                st.bar_chart(grades, color=["#9BABB8", "#087B82"], height=250)
                st.caption("Grades are measured in points out of 20.")
        with detail_col:
            with st.container(border=True):
                st.subheader("Input summary")
                st.metric("Grade change (G1 → G2)",
                          f"{snapshot['g2'] - snapshot['g1']:+d} pts")
                st.write("**Weekly study time**")
                st.write(STUDY_BANDS.get(snapshot["study"]))
                st.write("**Past class failures**")
                st.write(snapshot["failures"])

    st.caption("This estimate is not an official grade. The 10-point threshold is a "
               "visual reference; don't use the model alone to make student decisions.")


def batch_page(model):
    st.title("Batch analysis")
    st.caption("Upload multiple students to generate predictions and examine the cohort.")
    with st.container(border=True):
        st.subheader("Student CSV")
        st.write("Use the existing four-column template. Study time bands 1–4 represent "
                 "under 2, 2–5, 5–10, and over 10 hours per week.")
        st.download_button("Download CSV template", EXAMPLE.to_csv(index=False),
                           "student_input.csv", "text/csv")
        upload = st.file_uploader("Upload student data", type=["csv"], max_upload_size=2)
        if upload is None:
            st.info("Upload a CSV to view cohort metrics, a grade distribution and prediction results.")
            return
    try:
        records = pd.read_csv(io.BytesIO(upload.getvalue()))
        values = run_prediction(model, records)
    except (ValueError, TypeError, KeyError, UnicodeError) as error:
        st.error(f"Could not process the CSV: {error}")
        return

    result = records.assign(**{"Predicted Final Grade": values.round(2)})
    count = len(result)
    above = int((values >= REFERENCE_GRADE).sum())
    a, b, c = st.columns(3)
    a.metric("Students", f"{count:,}")
    b.metric("Average estimated grade", f"{values.mean():.1f} / 20")
    c.metric("At or above 10", f"{above:,} / {count:,}",
             delta=f"{above / count:.1%} of students", delta_color="off")

    with st.container(border=True):
        st.subheader("Estimated grade distribution")
        # Explicit, non-overlapping grade intervals with counts for all students.
        labels = ["Below 0", "0–<5", "5–<10", "10–<15", "15–20", "Above 20"]
        groups = [
            int((values < 0).sum()),
            int(((values >= 0) & (values < 5)).sum()),
            int(((values >= 5) & (values < 10)).sum()),
            int(((values >= 10) & (values < 15)).sum()),
            int(((values >= 15) & (values <= 20)).sum()),
            int((values > 20).sum()),
        ]
        if groups[0] == 0 and groups[-1] == 0:
            labels, groups = labels[1:-1], groups[1:-1]
        else:
            st.warning("Some predictions are outside the expected 0–20 scale.")
        distribution = pd.DataFrame({
            "Grade interval": labels, "Students": groups
        }).set_index("Grade interval")
        st.bar_chart(distribution, color="#087B82", height=240)

    with st.container(border=True):
        st.subheader("Prediction results")
        st.dataframe(result, hide_index=True, use_container_width=True)
        st.download_button("Download predictions", result.to_csv(index=False),
                           "student_predictions.csv", "text/csv",
                           type="primary")
    st.caption("The threshold of 10 is a reference marker, not an official pass/fail determination.")


def evaluation_page():
    st.title("Model evaluation")
    st.caption("Review model performance on held-out students and compare saved baselines.")
    metrics_path = ARTIFACTS / "metrics.json"
    if not metrics_path.is_file():
        st.info("Run train.py to generate the model evaluation artifacts.")
        return
    try:
        summary = json.loads(metrics_path.read_text(encoding="utf-8"))
        model_name = str(summary["model"])
        test_rows = int(summary["test_rows"])
        actual = summary["test"]
        metric_values = [float(actual[k]) for k in ("mae", "rmse", "r2")]
        if not all(math.isfinite(x) for x in metric_values):
            raise ValueError("Evaluation metrics contain non-finite numbers.")
        comparison = pd.DataFrame({"Selected model": actual,
                                   **summary["test_baselines"]}).T
    except (OSError, ValueError, TypeError, KeyError) as error:
        st.error(f"Could not read saved metrics: {error}")
        return
    st.write(f"**{model_name}** · {test_rows:,} held-out students")
    mae_col, rmse_col, r2_col = st.columns(3)
    mae_col.metric("Mean absolute error", f"{metric_values[0]:.2f} pts")
    rmse_col.metric("Root mean squared error", f"{metric_values[1]:.2f} pts")
    r2_col.metric("R² score", f"{metric_values[2]:.3f}")

    left, right = st.columns([1, 1], gap="medium")
    with left:
        with st.container(border=True):
            st.subheader("Baseline comparison")
            st.caption("Compare error and goodness-of-fit metrics on the test set.")
            st.dataframe(comparison.round(3), use_container_width=True)
            errors = comparison.reindex(columns=["mae", "rmse"]).apply(
                pd.to_numeric, errors="coerce")
            if not errors.empty and errors.notna().any().any():
                st.bar_chart(errors.rename(columns={"mae": "MAE (pts)", "rmse": "RMSE (pts)"}),
                             color=["#087B82", "#9BABB8"], height=235)
            st.caption("Lower MAE and RMSE are better; higher R² is generally better.")
    with right:
        with st.container(border=True):
            st.subheader("Actual vs. predicted")
            chart_path = ARTIFACTS / "actual_vs_predicted.png"
            if chart_path.is_file():
                st.image(str(chart_path), use_container_width=True)
            else:
                st.info("The saved plot is not available. Run train.py to generate it.")
    st.caption("The data come from two Portuguese schools. Use results as a regression "
               "exercise for that course and setting.")


with st.sidebar:
    st.markdown("## 🎓 GradeLens")
    st.caption("Student score prediction")
    page = st.radio("Navigation", ["Prediction", "Batch analysis", "Model evaluation"],
                    label_visibility="collapsed")
    st.divider()
    st.caption("Portuguese-language course")
    st.caption("Grade scale: 0–20")
    st.caption("Model uses G1, G2, study time and past failures.")

if page == "Model evaluation":
    evaluation_page()
else:
    if not MODEL_PATH.is_file():
        st.title(page)
        st.error("Model not found. Run train.py from your project to create artifacts/model.joblib.")
        st.stop()
    model = load_model(MODEL_PATH, MODEL_PATH.stat().st_mtime_ns)
    if page == "Prediction":
        prediction_page(model)
    elif page == "Batch analysis":
        batch_page(model)
