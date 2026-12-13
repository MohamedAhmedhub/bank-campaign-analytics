from pathlib import Path
import pandas as pd
import streamlit as st
import joblib

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
TAB = OUT / "tables"
FIG = OUT / "figures"

st.set_page_config(page_title="Bank Campaign Analytics", page_icon="📊", layout="wide")
st.title("📊 Bank Campaign Analytics")
st.caption("A portfolio demonstration of statistical analysis and pre-call subscription prediction.")

if not (OUT / "best_model.joblib").exists():
    st.warning("Run the analysis pipeline first: `python src/pipeline.py`")
    st.stop()

metrics_path = TAB / "model_comparison.csv"
metrics = pd.read_csv(metrics_path)
summary = (OUT / "analysis_summary.txt").read_text(encoding="utf-8")

st.subheader("Executive summary")
a, b, c = st.columns(3)
a.metric("Dataset records", "41,188")
b.metric("Models compared", str(len(metrics)))
c.metric("Best model", str(metrics.iloc[0]["model"]))
with st.expander("Analysis notes"):
    st.text(summary)

st.subheader("Model performance")
st.dataframe(metrics, use_container_width=True, hide_index=True)

left, right = st.columns(2)
for col, filename, title in [
    (left, "target_balance.png", "Target balance"),
    (right, "subscription_by_month.png", "Subscription rate by month"),
]:
    path = FIG / filename
    if path.exists():
        col.image(str(path), caption=title, use_container_width=True)

left, right = st.columns(2)
for col, filename, title in [
    (left, "subscription_by_job.png", "Subscription rate by job"),
    (right, "confusion_matrix.png", "Confusion matrix"),
]:
    path = FIG / filename
    if path.exists():
        col.image(str(path), caption=title, use_container_width=True)

st.subheader("Top model drivers")
fi_path = TAB / "feature_importance.csv"
if fi_path.exists():
    st.dataframe(pd.read_csv(fi_path).head(15), use_container_width=True, hide_index=True)

st.subheader("Try a sample prediction")
model = joblib.load(OUT / "best_model.joblib")
with st.form("prediction_form"):
    age = st.slider("Age", 18, 95, 35)
    job = st.selectbox("Job", ["admin.", "blue-collar", "entrepreneur", "housemaid", "management",
                               "retired", "self-employed", "services", "student", "technician",
                               "unemployed", "unknown"])
    marital = st.selectbox("Marital status", ["married", "single", "divorced", "unknown"])
    education = st.selectbox("Education", ["basic.4y", "basic.6y", "basic.9y", "high.school",
                                           "illiterate", "professional.course", "university.degree", "unknown"])
    default = st.selectbox("Credit in default?", ["no", "yes", "unknown"])
    housing = st.selectbox("Housing loan?", ["no", "yes", "unknown"])
    loan = st.selectbox("Personal loan?", ["no", "yes", "unknown"])
    contact = st.selectbox("Contact type", ["cellular", "telephone"])
    month = st.selectbox("Contact month", ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"])
    day_of_week = st.selectbox("Day of week", ["mon", "tue", "wed", "thu", "fri"])
    campaign = st.number_input("Contacts in this campaign", min_value=1, max_value=50, value=1)
    pdays = st.number_input("Days since previous contact (-1 = never)", min_value=-1, max_value=999, value=-1)
    previous = st.number_input("Previous contacts", min_value=0, max_value=50, value=0)
    poutcome = st.selectbox("Previous campaign outcome", ["nonexistent", "failure", "success"])
    emp_var_rate = st.number_input("Employment variation rate", value=1.1)
    cons_price_idx = st.number_input("Consumer price index", value=93.9)
    cons_conf_idx = st.number_input("Consumer confidence index", value=-40.0)
    euribor3m = st.number_input("Euribor 3-month rate", value=4.0)
    nr_employed = st.number_input("Number employed", value=5191.0)
    submitted = st.form_submit_button("Estimate subscription probability")

if submitted:
    sample = pd.DataFrame([{
        "age": age, "job": job, "marital": marital, "education": education,
        "default": default, "housing": housing, "loan": loan, "contact": contact,
        "month": month, "day_of_week": day_of_week, "campaign": campaign,
        "pdays": pdays, "previous": previous, "poutcome": poutcome,
        "emp.var.rate": emp_var_rate, "cons.price.idx": cons_price_idx,
        "cons.conf.idx": cons_conf_idx, "euribor3m": euribor3m, "nr.employed": nr_employed
    }])
    probability = float(model.predict_proba(sample)[0, 1])
    st.metric("Estimated probability", f"{probability:.1%}")
    st.caption("Illustrative model output only. Not a real customer decision or a guarantee of campaign response.")

st.info("The dataset is historical and anonymized. Model scores should be validated prospectively before any operational use.")
