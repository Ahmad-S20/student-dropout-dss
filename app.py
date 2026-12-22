"""
Decision-support app for advisors.
Run:  streamlit run app.py        (after 08_final_test_robustness.py has saved the model)
"""
import random

import joblib
import pandas as pd
import streamlit as st

from src.config import MODELS_DIR, COST_FN

st.set_page_config(page_title="Student Dropout Early Warning", layout="wide")


@st.cache_resource
def load():
    return joblib.load(MODELS_DIR / "final_model.joblib")


try:
    B = load()
except FileNotFoundError:
    st.error("No trained model found. Run `python run_all.py` first.")
    st.stop()

st.title("Student Dropout Early Warning")
st.caption(f"For academic advisors, at the end of the 1st semester. Model: **{B['model_name']}** · "
           f"decision threshold **{B['threshold']:.2f}** (chosen so that a missed dropout costs "
           f"{COST_FN}× an unnecessary meeting).")

# ---- choose a starting student -------------------------------------------------------
if "current" not in st.session_state:
    st.session_state.current = dict(B["defaults"])


def clear_inputs():
    for k in list(st.session_state.keys()):
        if k.startswith("in_"):
            del st.session_state[k]


if st.button("Load a random example student"):
    i = random.randrange(len(B["examples"]))
    st.session_state.current = dict(B["examples"][i])
    st.session_state.true_label = B["example_labels"][i]
    clear_inputs()
if st.button("Reset to typical student"):
    st.session_state.current = dict(B["defaults"])
    st.session_state.pop("true_label", None)
    clear_inputs()

KEY = ["Curricular units 1st sem (approved)", "Curricular units 1st sem (enrolled)",
       "Curricular units 1st sem (grade)", "Curricular units 1st sem (evaluations)",
       "Tuition fees up to date", "Debtor", "Scholarship holder", "Age at enrollment", "Admission grade"]
KEY = [k for k in KEY if k in B["features"]]
OTHER = [f for f in B["features"] if f not in KEY]


def widget(col):
    v = st.session_state.current[col]
    key = f"in_{col}"
    if col in B["categories"]:
        opts = B["categories"][col]
        return st.selectbox(col + " (code)", opts, index=opts.index(int(v)) if int(v) in opts else 0, key=key)
    if col in B["binary"]:
        return int(st.selectbox(col, [0, 1], index=int(v), format_func=lambda x: "yes (1)" if x else "no (0)", key=key))
    lo, hi = B["ranges"][col]
    is_int = float(lo).is_integer() and float(hi).is_integer() and float(v).is_integer()
    if is_int:
        return st.number_input(col, int(lo), int(hi * 2), int(v), step=1, key=key)
    return st.number_input(col, float(lo), float(hi * 2), float(v), key=key)


def check_inputs(x):
    """Warn about combinations that are impossible or very unusual for a real student."""
    msgs = []
    ap = x.get("Curricular units 1st sem (approved)")
    en = x.get("Curricular units 1st sem (enrolled)")
    gr = x.get("Curricular units 1st sem (grade)")
    if ap is not None and en is not None and ap > en:
        msgs.append(f"Approved units ({ap}) are more than enrolled units ({en}).")
    if ap is not None and gr is not None:
        if ap == 0 and gr > 0:
            msgs.append("The grade is above 0, but no unit was approved.")
        if ap > 0 and gr == 0:
            msgs.append("Units were approved, but the grade is 0.")
    if gr is not None and gr > 20:
        msgs.append("Grades in this dataset use a 0–20 scale.")
    return msgs

def explain(x):
    """Which inputs pushed this student's risk up or down, compared with the typical student?
    For a linear model: contribution = weight x (student value - typical value), after preprocessing.
    Positive = raises the risk, negative = lowers it (units: log-odds)."""
    pipe = B["model"]
    clf = pipe.named_steps["model"]
    if not hasattr(clf, "coef_"):
        return None                                  # only linear models can be explained this way
    prep = pipe.named_steps["prep"]
    typical = pd.DataFrame([B["defaults"]])[B["features"]]
    diff = prep.transform(x)[0] - prep.transform(typical)[0]
    contrib = clf.coef_[0] * diff
    names = [n.split("__", 1)[1] for n in prep.get_feature_names_out()]

    def original(n):                                 # "Course_9119" -> "Course"
        for f in B["features"]:
            if n == f or n.startswith(f + "_"):
                return f
        return n

    s = pd.Series(contrib, index=[original(n) for n in names]).groupby(level=0).sum()
    s = s[s.abs() > 1e-6]
    return s.reindex(s.abs().sort_values(ascending=False).index).head(5)


with st.form("student_form"):
    st.subheader("Most important inputs")
    cols = st.columns(3)
    inputs = {}
    for i, f in enumerate(KEY):
        with cols[i % 3]:
            inputs[f] = widget(f)
    with st.expander("Other inputs (pre-filled with typical values)"):
        cols = st.columns(3)
        for i, f in enumerate(OTHER):
            with cols[i % 3]:
                inputs[f] = widget(f)
    submitted = st.form_submit_button("Predict")

if submitted:
    for msg in check_inputs(inputs):
        st.warning(f"Please double-check: {msg}")
    x = pd.DataFrame([inputs])[B["features"]]
    score = float(B["model"].predict_proba(x)[0, 1])
    at_risk = score >= B["threshold"]
    st.divider()
    a, b = st.columns(2)
    with a:
        if at_risk:
            st.error("### ⚠️ AT RISK of dropout\nRecommend: schedule an advisor meeting.")
        else:
            st.success("### ✅ Not flagged\nNo action needed now.")
        if "true_label" in st.session_state:
            st.caption(f"(Real outcome of this example student: {'Dropout' if st.session_state.true_label else 'Graduate'})")
    with b:
        st.metric("Risk score", f"{score:.2f}", help="Model score between 0 and 1, NOT a calibrated probability.")
        st.progress(min(max(score, 0.0), 1.0))
        st.caption(f"Flag if score ≥ {B['threshold']:.2f}")
        
    reasons = explain(x)
    if reasons is not None and len(reasons):
        st.subheader("Why this score?")
        st.caption("The 5 inputs that changed the risk most, compared with a typical student.")
        st.dataframe(pd.DataFrame({
            "Input": reasons.index,
            "Effect": ["↑ raises risk" if v > 0 else "↓ lowers risk" for v in reasons.values],
            "Strength": reasons.abs().round(2).values,
        }), hide_index=True)

with st.expander("Limitations - read before using"):
    m = B["test_metrics"]
    st.markdown(f"""
- On {int(m['TP'] + m['FP'] + m['FN'] + m['TN'])} unseen test students: recall **{m['recall']:.2f}**, precision **{m['precision']:.2f}**, ROC-AUC **{m['roc_auc']:.2f}**.
  It still misses some dropouts and flags some students who would graduate.
- The **risk score is a ranking score, not a reliable probability** (see the calibration plot in the report).
- Trained on one Portuguese institution (2008–2019). Other universities, courses or years may behave differently.
- Students still "Enrolled" were excluded from training, so their outcome pattern is not represented.
- Decision support only: an advisor makes the final decision; never use it to penalise a student.
""")
