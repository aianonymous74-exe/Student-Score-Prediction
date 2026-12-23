import io
import json

import joblib
import pandas as pd
import streamlit as st

from dataset import EXAMPLE, ROOT, STUDY_BANDS
from model import predict

ARTIFACTS = ROOT / "artifacts"
st.set_page_config(page_title="Student Score Prediction", page_icon="📘")
st.title("Student Score Prediction")
st.write("Estimate a final Portuguese-language course grade on a 0–20 scale after the second grading period.")


@st.cache_resource
def load_model():
    return joblib.load(ARTIFACTS / "model.joblib")


if not (ARTIFACTS / "model.joblib").is_file():
    st.error("Run train.py from this project to create the local model.")
    st.stop()

model = load_model()
single, batch, evaluation = st.tabs(["Single student", "CSV upload", "Model evaluation"])
with single:
    with st.form("score_form"):
        first, second = st.columns(2)
        first_grade = first.number_input("First period grade", 0, 20, 12)
        second_grade = second.number_input("Second period grade", 0, 20, 14)
        study_band = first.selectbox("Weekly study time", STUDY_BANDS, index=1,
                                     format_func=STUDY_BANDS.get)
        failures = second.number_input("Past class failures", 0, 4, 0)
        submitted = st.form_submit_button("Predict grade", type="primary")
    if submitted:
        student = pd.DataFrame([[first_grade, second_grade, study_band, failures]], columns=EXAMPLE.columns)
        st.metric("Predicted final grade", f"{predict(model, student)[0]:.1f} / 20")

with batch:
    st.caption("Use the four columns in the template. Study time bands 1–4 represent under 2, 2–5, 5–10, and over 10 hours per week.")
    st.download_button("Download CSV template", EXAMPLE.to_csv(index=False), "student_input.csv", "text/csv")
    upload = st.file_uploader("Upload student data", type=["csv"], max_upload_size=2)
    if upload is not None:
        try:
            records = pd.read_csv(io.BytesIO(upload.getvalue()))
            predictions = predict(model, records)
        except (ValueError, UnicodeError) as error:
            st.error(str(error))
        else:
            result = records.assign(**{"Predicted Final Grade": predictions.round(2)})
            st.dataframe(result, hide_index=True)
            st.download_button("Download predictions", result.to_csv(index=False),
                               "student_predictions.csv", "text/csv")

with evaluation:
    if (ARTIFACTS / "metrics.json").is_file():
        summary = json.loads((ARTIFACTS / "metrics.json").read_text(encoding="utf-8"))
        st.write(f"**{summary['model']}** · {summary['test_rows']} held-out students")
        actual = summary["test"]
        mae, rmse, r2 = st.columns(3)
        mae.metric("Mean absolute error", f"{actual['mae']:.2f} pts")
        rmse.metric("Root mean squared error", f"{actual['rmse']:.2f} pts")
        r2.metric("R²", f"{actual['r2']:.3f}")
        comparison = pd.DataFrame({"Selected model": actual, **summary["test_baselines"]}).T
        st.dataframe(comparison.round(3))
        st.image(str(ARTIFACTS / "actual_vs_predicted.png"))
        st.caption("The data come from two Portuguese schools. Use the results as a regression exercise for this course and setting.")
