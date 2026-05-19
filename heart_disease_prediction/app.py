# CardioSentinel CDSS - Heart Disease Risk Prediction System
import streamlit as st
import numpy as np
import pandas as pd
import sys
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import (
    APP_NAME, APP_VERSION, RISK_THRESHOLDS, RISK_COLORS, FEATURE_ORDER,
    PCA_COMPONENTS, TRIAGE_LABELS, FDA_COMPLIANCE_NOTE,
)
from logger import load_audit_log, log_prediction
from src.report_generator import generate_clinical_pdf
from src.ui_components import *
from data import load_heart_data, clean_data, preprocess_data, get_simple_questions, verify_dataset, get_feature_descriptions
from models import (
    train_models, evaluate_models, cross_validate_models, 
    plot_roc_curves_cv, plot_confusion_matrix_cv, explain_prediction
)
import matplotlib.pyplot as plt
from datetime import datetime
import plotly.graph_objects as go
import plotly.express as px
from streamlit_option_menu import option_menu

st.set_page_config(
    page_title=APP_NAME,
    layout="wide",
    initial_sidebar_state="expanded"
)

BG        = "#0d1117"
SURFACE   = "#161b22"
BORDER    = "#21262d"
TEAL      = "#2dd4bf"
TEAL_DIM  = "#0d9488"
PURPLE    = "#a78bfa"
ROSE      = RISK_COLORS["High"]
AMBER     = RISK_COLORS["Moderate"]
EMERALD   = RISK_COLORS["Low"]
TEXT_1    = "#f0f6fc"
TEXT_2    = "#8b949e"
TEXT_3    = "#484f58"

_css = (Path(__file__).parent / "assets" / "style.css").read_text(encoding="utf-8")
st.markdown(f"<style>{_css}</style>", unsafe_allow_html=True)

MODEL_CACHE_PATH = Path("models/pipeline_cache.joblib")

if "patient_history" not in st.session_state:
    st.session_state.patient_history = []
if "run_validation" not in st.session_state:
    st.session_state.run_validation = False


def render_login_screen():
    st.markdown("<br><br>", unsafe_allow_html=True)
    left, center, right = st.columns([1, 1.25, 1])
    with center:
        st.markdown(
            f"<div style='background:{SURFACE}; border:1px solid {BORDER}; border-radius:14px; "
            f"padding:2rem 2.25rem; box-shadow:0 0 24px rgba(45,212,191,0.08);'>"
            f"<div style='text-align:center; margin-bottom:1.5rem;'>"
            f"<p style='font-size:1.65rem; font-weight:800; color:{TEAL}; margin:0;'>"
            f" {APP_NAME}</p>"
            f"<p style='font-size:0.85rem; color:{TEXT_2}; margin:0.45rem 0 0;'>"
            f"Clinical Decision Support System  Restricted Access</p>"
            f"</div>",
            unsafe_allow_html=True,
        )
        with st.form("login_form"):
            clinician_name = st.text_input("Clinician Name", placeholder="Dr. Sarah Chen")
            clinician_dept = st.selectbox(
                "Department",
                ["Cardiology", "Emergency Medicine", "Internal Medicine", "ICU", "General Practice"],
            )
            employee_id = st.text_input(
                "Employee ID",
                type="password",
                placeholder="Enter your hospital ID",
            )
            begin_session = st.form_submit_button("Begin Clinical Session", use_container_width=True)

        st.markdown("</div>", unsafe_allow_html=True)

        if begin_session:
            if not clinician_name.strip() or len(employee_id.strip()) < 4:
                st.error("Enter a clinician name and a valid employee ID with at least 4 characters.")
            else:
                st.session_state["clinician_authenticated"] = True
                st.session_state["clinician_name"] = clinician_name.strip()
                st.session_state["clinician_dept"] = clinician_dept
                st.session_state["session_id"] = str(uuid.uuid4())
                st.session_state["session_start"] = datetime.now()
                with st.spinner(" Initializing CardioSentinel AI Engine..."):
                    progress = st.progress(0, text="Loading clinical dataset...")
                    get_data()
                    progress.progress(40, text="Loading trained models...")
                    get_trained_pipeline()
                    progress.progress(100, text="System ready.")
                    time.sleep(0.4)
                    progress.empty()
                st.success(
                    " CardioSentinel CDSS Ready  Welcome, "
                    + st.session_state["clinician_name"]
                )
                time.sleep(0.8)
                st.rerun()


@st.cache_data(show_spinner=False)
def get_data():
    df = load_heart_data()
    df = clean_data(df)
    verify_dataset(df)
    return df

@st.cache_resource(show_spinner=False)
def get_trained_pipeline():
    import joblib

    # If cached model exists on disk, load it instantly
    if MODEL_CACHE_PATH.exists():
        cached = joblib.load(MODEL_CACHE_PATH)
        return (
            cached["best_model"], cached["best_name"],
            cached["scaler"], cached["pca"],
            cached["models"], cached["results"],
            cached["X_test"], cached["y_test"],
        )

    # Otherwise train and save to disk for next time
    df = get_data()
    X_train, X_test, y_train, y_test, scaler, pca = preprocess_data(df)
    models  = train_models(X_train, y_train)
    results = evaluate_models(models, X_test, y_test)
    best_name  = max(results, key=lambda n: results[n]["f1"])
    best_model = models[best_name]
    MODEL_CACHE_PATH.parent.mkdir(exist_ok=True)
    joblib.dump({
        "best_model": best_model, "best_name": best_name,
        "scaler": scaler, "pca": pca, "models": models,
        "results": results, "X_test": X_test, "y_test": y_test,
    }, MODEL_CACHE_PATH)
    return best_model, best_name, scaler, pca, models, results, X_test, y_test


if not st.session_state.get("clinician_authenticated"):
    render_login_screen()
    st.stop()

PLOTLY_LAYOUT = dict(
    paper_bgcolor=SURFACE, plot_bgcolor=SURFACE,
    font=dict(color=TEXT_1, family="Inter"),
    margin=dict(l=10, r=10, t=30, b=10),
)

with st.sidebar:
    st.markdown(
        f"<div style='text-align:center; padding:1rem 0 0.5rem;'>"
        f"<p style='font-size:1.2rem; font-weight:800; color:{TEAL}; margin:0; letter-spacing:-0.02em;'>{APP_NAME}</p>"
        f"<p style='font-size:0.75rem; color:{TEXT_2}; margin:4px 0 0;'>UCI Heart Disease Dataset</p>"
        f"</div>",
        unsafe_allow_html=True
    )
    st.markdown("<hr class='divider'>", unsafe_allow_html=True)

    selected = option_menu(
        menu_title=None,
        options=["Patient Assessment", "Clinical Dashboard", "Model Validation", "About"],
        icons=["heart-pulse", "graph-up", "bar-chart-line", "info-circle"],
        default_index=0,
        styles={
            "container":         {"padding": "0", "background-color": "transparent"},
            "icon":              {"color": TEXT_2, "font-size": "14px"},
            "nav-link":          {"color": TEXT_2, "font-size": "13.5px",
                                  "text-align": "left", "margin": "2px 0",
                                  "border-radius": "8px",
                                  "background-color": "transparent"},
            "nav-link-selected": {"background-color": f"rgba(45,212,191,0.12)",
                                  "color": TEAL, "font-weight": "600"},
        }
    )

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
    session_start = st.session_state.get("session_start", datetime.now())
    session_minutes = int((datetime.now() - session_start).total_seconds() // 60)
    session_id = st.session_state.get("session_id", "")
    st.markdown(
        f"<div style='background:rgba(52,211,153,0.08); border:1px solid rgba(52,211,153,0.25); "
        f"border-radius:10px; padding:0.9rem 1rem; margin-bottom:1rem;'>"
        f"<p style='color:{EMERALD}; font-size:0.72rem; font-weight:800; letter-spacing:0.06em; margin:0 0 0.5rem;'>"
        f" LIVE SESSION</p>"
        f"<p style='color:{TEXT_1}; font-weight:700; font-size:0.9rem; margin:0;'>"
        f"{st.session_state.get('clinician_name', '')}</p>"
        f"<p style='color:{TEXT_2}; font-size:0.78rem; margin:0.2rem 0;'>"
        f"{st.session_state.get('clinician_dept', '')}</p>"
        f"<p style='color:{TEXT_3}; font-size:0.72rem; margin:0.35rem 0 0;'>"
        f"Session: {session_id[:8]}</p>"
        f"<p style='color:{TEXT_3}; font-size:0.72rem; margin:0.15rem 0 0;'>"
        f"Duration: {session_minutes} min</p>"
        f"</div>",
        unsafe_allow_html=True
    )
    st.markdown(
        render_system_status_row(fda_note=FDA_COMPLIANCE_NOTE),
        unsafe_allow_html=True,
    )
    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
    st.markdown(
        f"<p style='text-align:center; color:{TEXT_3}; font-size:0.7rem; margin:0;'>TODAY</p>"
        f"<p style='text-align:center; color:{TEXT_1}; font-weight:600; font-size:0.85rem; margin:2px 0 0;'>"
        f"{datetime.now().strftime('%B %d, %Y')}</p>",
        unsafe_allow_html=True
    )
    st.markdown(
        f"<p style='text-align:center; color:{TEXT_3}; font-size:0.7rem; margin:1rem 0 0;'>"
        f"{APP_NAME} v{APP_VERSION}</p>",
        unsafe_allow_html=True
    )

def metric_bar(label, value_pct, color=None):
    st.markdown(render_metric_bar(label, value_pct, color), unsafe_allow_html=True)


def validate_clinical_inputs(user_input):
    warnings = []
    checks = [
        ("trestbps", "Blood pressure", "mmHg", 50, 300),
        ("chol", "Cholesterol", "mg/dl", 50, 650),
        ("thalach", "Max heart rate", "bpm", 40, 220),
        ("age", "Age", "years", 18, 110),
        ("oldpeak", "ST depression", "mm", 0, 10),
    ]
    for feature, label, unit, low, high in checks:
        value = float(user_input.get(feature, 0))
        if value < low or value > high:
            warnings.append(f"{label} value {value:g} {unit} is outside typical physiological bounds.")

    for message in warnings:
        st.toast(message)

    return (
        float(user_input.get("oldpeak", 0)) > 4
        and int(user_input.get("exang", 0)) == 1
        and float(user_input.get("ca", 0)) > 1
    )


def get_pdf_recommendations(model, model_name, X_sample_scaled, feature_order, user_input):
    from src.report_generator import build_pdf_clinical_advice
    
    feature_descriptions = get_feature_descriptions()
    explanation = explain_prediction(
        model=model,
        model_name=model_name,
        X_sample=X_sample_scaled,
        feature_names=feature_order,
        feature_descriptions=feature_descriptions,
        user_values=user_input,
    )
    pdf_rows = []
    
    for feature in explanation.get("top_features", [])[:6]:
        direction = feature.get("direction", "influences")
        if direction == "increases":
            direction_text = "Increases risk"
        elif direction == "decreases":
            direction_text = "Decreases risk"
        else:
            direction_text = "Influences risk"
        
        feature_name = feature.get("feature", "Clinical factor")
        patient_value = feature.get("value", "N/A")
        
        # Get clinical advice from the standalone function
        advice_text = build_pdf_clinical_advice(feature_name, patient_value, direction_text)
        
        pdf_rows.append({
            "feature": feature_name,
            "value": patient_value,
            "direction": direction_text,
            "advice": advice_text,
        })

    return pdf_rows[:6]

def render_explanation(model, model_name, X_sample_scaled, original_feature_names, user_input):
    """
    Render the 'Key Factors Influencing Prediction' section.
    FIXED: Arrow now based on coefficient sign for logistic regression.
    """
    if model_name == 'SVM':
        st.markdown(
            f"<div style='background:rgba(167,139,250,0.1); border:1px solid {PURPLE}; border-radius:8px; padding:1rem; margin:1rem 0;'>"
            f"<p style='color:{PURPLE}; margin:0;'> Feature-level explanation is not available for SVM models.</p>"
            f"</div>",
            unsafe_allow_html=True
        )
        return
    
    # Get feature descriptions
    feature_descriptions = get_feature_descriptions()
    
    # Get explanation from model
    explanation = explain_prediction(
        model=model,
        model_name=model_name,
        X_sample=X_sample_scaled,
        feature_names=original_feature_names,
        feature_descriptions=feature_descriptions,
        user_values=user_input
    )
    
    if not explanation or not explanation.get('top_features'):
        st.info("Explanation not available for this model.")
        return
    
    st.markdown(
        f"<p style='font-size:1.1rem; font-weight:700; color:{TEAL}; margin-top:1.5rem; margin-bottom:0.5rem;'>"
        f" Key Factors Influencing This Prediction</p>",
        unsafe_allow_html=True
    )
    
    st.markdown(
        f"<p style='color:{TEXT_2}; font-size:0.85rem; margin-bottom:1rem;'>"
        f"How this patient's values influenced the {model_name} decision</p>",
        unsafe_allow_html=True
    )
    
    # Create columns for top features
    cols = st.columns(2)
    for i, feature in enumerate(explanation['top_features'][:4]):
        with cols[i % 2]:
            # FIXED: Determine arrow based on coefficient for logistic regression
            if model_name == 'Logistic Regression' and 'coefficient' in feature:
                # Use coefficient sign for logistic regression (more reliable)
                if feature['coefficient'] > 0:
                    arrow = ""
                    color = ROSE
                    impact_text = "increases risk"
                else:
                    arrow = ""
                    color = EMERALD
                    impact_text = "decreases risk"
            else:
                # For other models, use direction from explanation
                if feature.get('direction') == 'increases':
                    arrow = ""
                    color = ROSE
                    impact_text = "increases risk"
                else:
                    arrow = ""
                    color = EMERALD
                    impact_text = "decreases risk"
            
            # Get the value
            value = feature.get('value', 'N/A')
            if isinstance(value, float):
                value_display = f"{value:.1f}"
            else:
                value_display = str(value)
            
            # Add coefficient info for logistic regression
            coeff_info = ""
            if model_name == 'Logistic Regression' and 'coefficient' in feature:
                coeff_info = f"<p style='margin:0; font-size:0.65rem; color:{TEXT_3};'>coef: {feature['coefficient']:.3f}</p>"
            
            st.markdown(
                f"<div style='background:{SURFACE}; border-left:3px solid {color}; "
                f"padding:0.8rem; margin-bottom:0.8rem; border-radius:0 8px 8px 0;'>"
                f"<p style='margin:0; font-size:0.75rem; color:{TEXT_2}; text-transform:uppercase;'>{feature['feature']}</p>"
                f"<p style='margin:0; font-size:0.9rem; font-weight:500; color:{TEXT_1};'>{feature['description']}</p>"
                f"<p style='margin:0; font-size:1.3rem; font-weight:700; color:{TEXT_1};'>"
                f"{value_display} {arrow}</p>"
                f"<p style='margin:0; font-size:0.8rem; color:{color};'>{impact_text}</p>"
                f"{coeff_info}"
                f"</div>",
                unsafe_allow_html=True
            )
    
    # Show recommendations if available
    if explanation.get('recommendations'):
        st.markdown(
            f"<p style='font-size:1rem; font-weight:600; color:{TEXT_1}; margin-top:1rem; margin-bottom:0.5rem;'>"
            f" Personalized Recommendations</p>",
            unsafe_allow_html=True
        )
        for rec in explanation['recommendations'][:3]:
            st.info(rec)

# =============================================================================
# PAGE: PATIENT ASSESSMENT
# =============================================================================
if selected == "Patient Assessment":

    st.markdown(
        "<div class='page-banner'>"
        f"<h1>Patient <span class='banner-accent'>Assessment</span></h1>"
        "<p>Enter clinical data to receive an AI-powered cardiovascular risk evaluation</p>"
        "</div>",
        unsafe_allow_html=True
    )

    with st.expander("Simulate EHR Patient Fetch", expanded=st.session_state.get("ehr_prefill") is not None):
        df_raw = get_data()
        preview_df = df_raw.head(20).copy()
        preview_df.insert(
            0,
            "Patient #",
            [f"Patient #{i+1}" for i in range(len(preview_df))],
        )

        # Enhanced options with more clinical data for better patient identification
        options = [
            f"Patient #{i+1}  Age: {int(row['age'])}, "
            f"{'Male' if row['sex'] == 1 else 'Female'} | "
            f"Chol: {int(row['chol'])} | "
            f"BP: {int(row['trestbps'])} | "
            f"CP: {['Typical Angina', 'Atypical Angina', 'Non-anginal', 'Asymptomatic'][int(row['cp'])-1] if int(row['cp']) in [1,2,3,4] else 'Unknown'}"
            for i, row in preview_df.iterrows()
        ]

        selected_ehr = st.selectbox(
            "Select Patient Record from EHR",
            options=options,
            key="ehr_selector",
        )

        if st.button("Fetch Patient Data", key="ehr_fetch_btn"):
            idx = options.index(selected_ehr)
            row = df_raw.iloc[idx]
            feature_order = df_raw.columns[:-1].tolist()
            st.session_state["ehr_prefill"] = {
                feat: float(row[feat]) for feat in feature_order
            }
            st.toast(
                f"EHR data loaded for {selected_ehr.split('-')[0].strip()}",
            )
            st.rerun()

    # Patient info row
    c1, c2, c3 = st.columns(3)
    with c1:
        patient_id = st.text_input(
            "Patient ID",
            value=f"PT-{datetime.now().strftime('%Y%m%d')}-"
                  f"{len(st.session_state.patient_history)+1:03d}"
        )
    with c2:
        patient_name = st.text_input("Patient Name", placeholder="Enter full name")
    with c3:
        visit_date = st.date_input("Visit Date", datetime.now())

    st.markdown(
        f"<p style='color:{TEXT_2}; font-size:0.85rem; margin:0.5rem 0 1rem;'>"
        "Complete each clinical tab below, then click Run Assessment.</p>",
        unsafe_allow_html=True
    )

    questions  = get_simple_questions()
    categories = ["Demographics", "Symptoms", "Vitals", "Lab Results", "ECG", "Exercise", "Imaging"]
    user_input = {}

    tabs = st.tabs(categories)
    for tab, category in zip(tabs, categories):
        with tab:
            cat_qs = [q for q in questions if q["category"] == category]
            if cat_qs:
                cols = st.columns(2)
                for idx, q in enumerate(cat_qs):
                    with cols[idx % 2]:
                        st.markdown(
                            f"<p style='color:{TEXT_2}; font-size:0.82rem; font-weight:500; "
                            f"margin-bottom:3px; margin-top:0.6rem;'>{q['question']}</p>",
                            unsafe_allow_html=True
                        )
                        if q["type"] == "number":
                            prefill = st.session_state.get("ehr_prefill", {})
                            val = st.number_input(
                                " ", label_visibility="collapsed",
                                min_value=float(q["min"]), max_value=float(q["max"]),
                                value=float(prefill.get(q["feature"], q["default"])),
                                step=float(q.get("step", 1.0)),
                                key=f"{category}_{q['feature']}"
                            )
                        else:
                            opts = q["options"]
                            prefill_val = st.session_state.get("ehr_prefill", {}).get(
                                q["feature"], None
                            )
                            
                            # Try to find the matching option key for the prefilled value
                            default_idx = 0
                            if prefill_val is not None:
                                try:
                                    default_key = next(
                                        (
                                            k for k, v in opts.items()
                                            if abs(float(v) - float(prefill_val)) < 0.01
                                        ),
                                        None,
                                    )
                                    if default_key:
                                        default_idx = list(opts.keys()).index(default_key)
                                except (ValueError, IndexError):
                                    default_idx = 0
                            
                            sel = st.selectbox(
                                " ", label_visibility="collapsed",
                                options=list(opts.keys()),
                                index=default_idx,
                                key=f"selectbox_{category}_{q['feature']}"
                            )
                            val = opts[sel]
                        user_input[q["feature"]] = val
            else:
                st.markdown(f"<p style='color:{TEXT_3};'>No fields for {category}.</p>",
                            unsafe_allow_html=True)

    st.markdown("<hr class='divider'>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        run_btn = st.button("Run Risk Assessment", use_container_width=True)

    if run_btn:
        critical_input_warning = validate_clinical_inputs(user_input)
        with st.spinner("Running analysis..."):
            best_model, best_name, scaler, pca, all_models, _, _, _ = get_trained_pipeline()
            df = get_data()
            feature_order = FEATURE_ORDER
            X_list   = [user_input.get(f, df[f].median()) for f in feature_order]
            X        = np.array(X_list).reshape(1, -1)
            X_scaled = scaler.transform(X)
            X_pca    = pca.transform(X_scaled)
            prob     = best_model.predict_proba(X_pca)[0, 1]
            pred     = best_model.predict(X_pca)[0]

        if prob < RISK_THRESHOLDS["low"]:
            risk_level, risk_class, accent = "Low",      "risk-low",      EMERALD
        elif prob < RISK_THRESHOLDS["high"]:
            risk_level, risk_class, accent = "Moderate", "risk-moderate", AMBER
        else:
            risk_level, risk_class, accent = "High",     "risk-high",     ROSE

        if critical_input_warning:
            st.error(
                "Critical clinical combination detected: ST depression above 4, "
                "exercise-induced angina, and more than one blocked vessel. "
                "Immediate cardiology consultation is warranted regardless of model output."
            )

        triage_status = TRIAGE_LABELS.get(risk_level, "ROUTINE")
        shap_recommendations = get_pdf_recommendations(
            best_model, best_name, X_scaled, feature_order, user_input
        )
        st.session_state["shap_recommendations"] = shap_recommendations
        st.session_state["last_assessment"] = {
            "patient_id": patient_id,
            "patient_name": patient_name,
            "risk_score": prob,
            "risk_level": risk_level,
            "triage_status": triage_status,
            "model_used": best_name,
            "visit_date": visit_date,
            "shap_recommendations": shap_recommendations,
        }

        st.markdown(
            f"<p style='text-align:center; color:{TEXT_2}; font-size:0.8rem; "
            f"margin:1.5rem 0 0.5rem;'>Model used: "
            f"<span class='badge badge-teal'>{best_name}</span></p>",
            unsafe_allow_html=True
        )

        # Animated gauge
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=round(prob * 100, 1),
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": "Risk Score", "font": {"size": 14, "color": TEXT_2}},
            number={"suffix": "%", "font": {"color": accent, "size": 36}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": TEXT_3,
                         "tickfont": {"color": TEXT_2, "size": 10}},
                "bar": {"color": accent, "thickness": 0.25},
                "bgcolor": BORDER,
                "borderwidth": 0,
                "steps": [
                    {"range": [0,  30],  "color": "rgba(52,211,153,0.08)"},
                    {"range": [30, 60],  "color": "rgba(251,191,36,0.08)"},
                    {"range": [60, 100], "color": "rgba(251,113,133,0.08)"},
                ],
                "threshold": {
                    "line": {"color": accent, "width": 3},
                    "thickness": 0.8,
                    "value": prob * 100
                }
            }
        ))
        fig.update_layout(
            height=260,
            paper_bgcolor=SURFACE,
            plot_bgcolor=SURFACE,
            font={"color": TEXT_1, "family": "Inter"},
            margin=dict(l=20, r=20, t=40, b=10)
        )
        st.plotly_chart(fig, use_container_width=True)

        # 3-card results row
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown(
                f"<div class='risk-box {risk_class}'>"
                f"<span class='rb-label'>Risk Level</span>"
                f"<span class='rb-value'>{risk_level}</span>"
                f"</div>", unsafe_allow_html=True
            )
        with c2:
            st.markdown(
                render_stat_box("Probability", f"{prob*100:.1f}%", accent),
                unsafe_allow_html=True,
            )
        with c3:
            pred_label = "Disease Detected" if pred == 1 else "No Disease"
            pred_color = ROSE if pred == 1 else EMERALD
            st.markdown(
                render_stat_box("Prediction", pred_label, pred_color),
                unsafe_allow_html=True,
            )

        log_prediction(
            session_id=st.session_state.get("session_id", "unknown"),
            clinician_name=st.session_state.get("clinician_name", "unknown"),
            patient_id=patient_id,
            risk_score=round(prob, 4),
            risk_level=risk_level,
            model_used=best_name,
            model_version=APP_VERSION,
        )

        render_explanation(
            model=best_model,
            model_name=best_name,
            X_sample_scaled=X_scaled,
            original_feature_names=feature_order,
            user_input=user_input
        )

        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            f"<p style='font-size:0.9rem; font-weight:600; color:{TEXT_1}; margin-bottom:0.5rem;'>"
            "Clinical Recommendations</p>",
            unsafe_allow_html=True
        )
        if risk_level == "Low":
            st.success(
                "**Follow-up:** Routine annual check-up  \n"
                "**Lifestyle:** Maintain healthy diet and regular exercise  \n"
                "**Monitoring:** Regular blood pressure checks  \n"
                "**Prevention:** Continue current healthy habits"
            )
        elif risk_level == "Moderate":
            st.warning(
                "**Follow-up:** Schedule cardiology consult within 3 months  \n"
                "**Testing:** Consider stress test and echocardiogram  \n"
                "**Lifestyle:** Implement dietary modifications  \n"
                "**Monitoring:** Monthly blood pressure tracking"
            )
        else:
            st.error(
                "**Immediate:** Cardiology consultation required  \n"
                "**Testing:** Urgent diagnostic workup recommended  \n"
                "**Monitoring:** Close follow-up within 1 week  \n"
                "**Intervention:** Consider preventive medication"
            )

        if patient_name:
            st.session_state.patient_history.append({
                "date":         datetime.now().strftime("%Y-%m-%d %H:%M"),
                "patient_id":   patient_id,
                "patient_name": patient_name,
                "risk_score":   round(prob, 3),
                "risk_level":   risk_level,
                "prediction":   "Disease" if pred == 1 else "No Disease",
                "model_used":   best_name,
            })

    if st.session_state.get("last_assessment"):
        assessment = st.session_state["last_assessment"]
        patient_id_for_report = assessment["patient_id"]
        st.markdown("<div class='card-accent'>", unsafe_allow_html=True)
        st.markdown(
            f"<p style='font-weight:700; color:{TEAL}; margin-bottom:0.75rem;'>"
            f"Professional Verification Required {render_triage_badge(assessment['triage_status'])}</p>",
            unsafe_allow_html=True,
        )
        physician_notes = st.text_area(
            "Physician Notes and Observations",
            placeholder=(
                "Document clinical context, exam findings, rationale for triage, "
                "or follow-up instructions."
            ),
            key=f"physician_notes_{patient_id_for_report}",
        )
        authorization_label = (
            f"I, {st.session_state.get('clinician_name', 'the assessing clinician')}, "
            "have reviewed the AI findings and authorize this triage classification."
        )
        report_authorized = st.checkbox(
            authorization_label,
            key=f"report_authorized_{patient_id_for_report}",
        )
        st.markdown(
            f"<p style='color:{TEXT_2}; font-size:0.78rem; margin-top:0.4rem;'>"
            f"This interaction is logged under {FDA_COMPLIANCE_NOTE}. "
            f"Session ID: {st.session_state.get('session_id', 'unknown')}</p>",
            unsafe_allow_html=True,
        )
        generate_report = st.button(
            "Generate Clinical Report",
            use_container_width=True,
            key=f"generate_report_{patient_id_for_report}",
        )
        st.markdown("</div>", unsafe_allow_html=True)

        if generate_report:
            if not report_authorized:
                st.warning("Authorization is required before generating the clinical report.")
            else:
                pdf_buffer = generate_clinical_pdf(
                    patient_id=assessment["patient_id"],
                    patient_name=assessment["patient_name"],
                    risk_score=assessment["risk_score"],
                    risk_level=assessment["risk_level"],
                    triage_status=assessment["triage_status"],
                    model_used=assessment["model_used"],
                    clinician_name=st.session_state.get("clinician_name", "unknown"),
                    clinician_dept=st.session_state.get("clinician_dept", "unknown"),
                    session_id=st.session_state.get("session_id", "unknown"),
                    physician_notes=physician_notes,
                    shap_recommendations=assessment.get("shap_recommendations", []),
                    visit_date=assessment["visit_date"],
                )
                st.session_state["clinical_pdf"] = pdf_buffer.getvalue()
                st.session_state["clinical_pdf_name"] = (
                    f"CardioSentinel_{assessment['patient_id']}_{datetime.now().strftime('%Y%m%d')}.pdf"
                )
                st.success("Clinical report generated successfully.")

        if st.session_state.get("clinical_pdf"):
            st.download_button(
                "Download Clinical Report (PDF)",
                data=st.session_state["clinical_pdf"],
                file_name=st.session_state.get(
                    "clinical_pdf_name",
                    f"CardioSentinel_{patient_id_for_report}_{datetime.now().strftime('%Y%m%d')}.pdf",
                ),
                mime="application/pdf",
                use_container_width=True,
            )

# =============================================================================
# PAGE: CLINICAL DASHBOARD
# =============================================================================
elif selected == "Clinical Dashboard":

    st.markdown(
        "<div class='page-banner'>"
        f"<h1>Clinical <span class='banner-accent'>Dashboard</span></h1>"
        "<p>Session analytics and patient assessment history</p>"
        "</div>",
        unsafe_allow_html=True
    )

    dashboard_tabs = st.tabs(["Session Overview", "Audit Log"])
    with dashboard_tabs[0]:
        st.markdown(
            "<div class='card'>"
            "<p style='font-weight:600; color:#f0f6fc; margin-bottom:1rem;'>"
            "<span class='live-dot'></span>Live Triage Queue</p>",
            unsafe_allow_html=True
        )

        if st.session_state.patient_history:
            queue_data = []
            for i, p in enumerate(reversed(st.session_state.patient_history), 1):
                triage = TRIAGE_LABELS.get(p["risk_level"], "ROUTINE")
                queue_data.append({
                    "Queue #": i,
                    "Patient ID": p["patient_id"],
                    "Name": p.get("patient_name", ""),
                    "Risk Score (%)": f"{p['risk_score']*100:.1f}%",
                    "Priority": p["risk_level"],
                    "Triage Status": triage,
                    "Time": p["date"].split(" ")[1] if " " in p["date"] else p["date"],
                })
            df_queue = pd.DataFrame(queue_data)

            def color_triage(val):
                if val == "URGENT":
                    return "background-color:rgba(251,113,133,0.12);color:#fb7185;font-weight:700"
                if val == "STABLE":
                    return "background-color:rgba(251,191,36,0.12);color:#fbbf24;font-weight:700"
                if val == "ROUTINE":
                    return "background-color:rgba(52,211,153,0.12);color:#34d399;font-weight:700"
                return ""

            st.dataframe(
                df_queue.style.applymap(color_triage, subset=["Triage Status", "Priority"]),
                use_container_width=True, hide_index=True
            )
        else:
            st.markdown(
                "<p style='color:#8b949e;'>No patients in queue. "
                "Run a Patient Assessment to populate the triage queue.</p>",
                unsafe_allow_html=True
            )
        st.markdown("</div>", unsafe_allow_html=True)

        history       = st.session_state.patient_history
        total         = len(history)
        high_risk     = sum(1 for p in history if p["risk_level"] == "High")
        moderate_risk = sum(1 for p in history if p["risk_level"] == "Moderate")
        low_risk      = sum(1 for p in history if p["risk_level"] == "Low")

        # Top KPI row
        k1, k2, k3, k4 = st.columns(4)
        for col, label, value, color in [
            (k1, "Total Assessed", total,         TEXT_1),
            (k2, "High Risk",      high_risk,     ROSE),
            (k3, "Moderate Risk",  moderate_risk, AMBER),
            (k4, "Low Risk",       low_risk,      EMERALD),
        ]:
            with col:
                st.markdown(render_stat_box(label, value, color), unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)

        with c1:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown(
                f"<p style='font-weight:600; color:{TEXT_1}; margin-bottom:1rem;'>Risk Breakdown</p>",
                unsafe_allow_html=True
            )
            if total > 0:
                for label, count, bar_cls, txt_color in [
                    ("Low Risk",      low_risk,      "pbar-low",  EMERALD),
                    ("Moderate Risk", moderate_risk, "pbar-mod",  AMBER),
                    ("High Risk",     high_risk,     "pbar-high", ROSE),
                ]:
                    pct = count / total * 100
                    st.markdown(
                        f"<div style='display:flex; justify-content:space-between; "
                        f"color:{txt_color}; font-size:0.82rem; margin-top:0.8rem;'>"
                        f"<span>{label}</span><span>{count} ({pct:.1f}%)</span></div>"
                        f"<div class='pbar-bg'><div class='{bar_cls}' style='width:{pct}%;'></div></div>",
                        unsafe_allow_html=True
                    )
            else:
                st.markdown(
                    f"<p style='color:{TEXT_2}; font-size:0.9rem;'>No assessments yet.</p>",
                    unsafe_allow_html=True
                )
            st.markdown("</div>", unsafe_allow_html=True)

        with c2:
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            st.markdown(
                f"<p style='font-weight:600; color:{TEXT_1}; margin-bottom:0.5rem;'>Distribution Chart</p>",
                unsafe_allow_html=True
            )
            if total > 0:
                fig = px.pie(
                    names=["Low Risk", "Moderate Risk", "High Risk"],
                    values=[low_risk, moderate_risk, high_risk],
                    color_discrete_sequence=[EMERALD, AMBER, ROSE],
                    hole=0.5
                )
                fig.update_traces(textfont_color=TEXT_1)
                fig.update_layout(
                    **PLOTLY_LAYOUT,
                    showlegend=True,
                    legend=dict(
                        orientation="h", yanchor="bottom", y=-0.1,
                        xanchor="center", x=0.5,
                        font=dict(color=TEXT_1)
                    ),
                    height=260
                )
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.markdown(
                    f"<p style='color:{TEXT_2}; font-size:0.9rem;'>No data yet.</p>",
                    unsafe_allow_html=True
                )
            st.markdown("</div>", unsafe_allow_html=True)

        # History table
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown(
            f"<p style='font-weight:600; color:{TEXT_1}; margin-bottom:1rem;'>Assessment History</p>",
            unsafe_allow_html=True
        )
        if history:
            df_hist = pd.DataFrame(history)
            def _color_risk(val):
                if val == "High":     return f"background-color:rgba(251,113,133,0.12); color:{ROSE}"
                if val == "Moderate": return f"background-color:rgba(251,191,36,0.12);  color:{AMBER}"
                if val == "Low":      return f"background-color:rgba(52,211,153,0.12);  color:{EMERALD}"
                return ""
            st.dataframe(
                df_hist.style.applymap(_color_risk, subset=["risk_level"]),
                use_container_width=True, hide_index=True
            )
        else:
            st.markdown(
                f"<p style='color:{TEXT_2}; font-size:0.9rem;'>No records yet. Run a Patient Assessment first.</p>",
                unsafe_allow_html=True
            )
        st.markdown("</div>", unsafe_allow_html=True)

    # =============================================================================

    with dashboard_tabs[1]:
        audit_df = load_audit_log()
        st.markdown(
            "<div class='card'>"
            "<p style='font-weight:600;color:#f0f6fc;'>FDA 21 CFR Part 11"
            "  Prediction Audit Trail</p>",
            unsafe_allow_html=True
        )
        if not audit_df.empty:
            display_cols = [
                "timestamp", "clinician_name", "patient_id", "risk_score",
                "triage_label", "model_used", "session_id",
            ]
            st.dataframe(
                audit_df[[col for col in display_cols if col in audit_df.columns]],
                use_container_width=True,
                hide_index=True,
            )
            st.download_button(
                label=" Export Audit Log (CSV)",
                data=audit_df.to_csv(index=False).encode("utf-8"),
                file_name=f"cardiosentinel_audit_{datetime.now().strftime('%Y%m%d')}.csv",
                mime="text/csv"
            )
        else:
            st.info("No audit records yet. Predictions are logged here automatically.")
        st.markdown("</div>", unsafe_allow_html=True)

# PAGE: MODEL VALIDATION (with Cross-Validation)
# =============================================================================
elif selected == "Model Validation":

    st.markdown(
        "<div class='page-banner'>"
        f"<h1>Model <span class='banner-accent'>Validation</span></h1>"
        "<p>Stratified 5-Fold Cross-Validation results</p>"
        "</div>",
        unsafe_allow_html=True
    )

    st.info(
        "Model validation runs 5-fold cross-validation across "
        "4 classifiers. This takes ~15 seconds. Click below to load."
    )

    if st.button("Run Model Validation", use_container_width=True):
        st.session_state["run_validation"] = True

    if st.session_state.get("run_validation", False):
        with st.spinner("Running 5-fold cross-validation..."):
            # Get data without preprocessing
            df = get_data()
            X = df.iloc[:, :-1].values
            y = df.iloc[:, -1].values
            
            # Run cross-validation - Unpack the tuple correctly
            cv_results_tuple, _ = cross_validate_models(X, y, n_splits=5)
            cv_results = cv_results_tuple  # Now it's a dictionary

        # Find best model by F1 score from CV
        best_by_f1 = max(cv_results.keys(), key=lambda m: cv_results[m]['f1_mean'])
        best_cv = cv_results[best_by_f1]
        
        st.markdown(
            f"<p style='color:{TEXT_2}; font-size:0.85rem; margin-bottom:1.25rem;'>"
            f" Best model by F1 Score: <span class='badge badge-teal'>{best_by_f1}</span> "
            f"({best_cv['f1_mean']*100:.1f}%  {best_cv['f1_std']*100:.2f}%)"
            f"</p>",
            unsafe_allow_html=True
        )

        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown(
            f"<p style='font-weight:600; color:{TEXT_1}; margin-bottom:0.75rem;'>"
            f"5-Fold Cross-Validation Results (mean  std)</p>",
            unsafe_allow_html=True
        )
        
        # Create DataFrame for CV results
        cv_df = pd.DataFrame({
            model: {
                "Accuracy":  f"{cv_results[model]['accuracy_mean']*100:.1f}%  {cv_results[model]['accuracy_std']*100:.2f}%",
                "Precision": f"{cv_results[model]['precision_mean']*100:.1f}%  {cv_results[model]['precision_std']*100:.2f}%",
                "Recall":    f"{cv_results[model]['recall_mean']*100:.1f}%  {cv_results[model]['recall_std']*100:.2f}%",
                "F1-Score":  f"{cv_results[model]['f1_mean']*100:.1f}%  {cv_results[model]['f1_std']*100:.2f}%",
                "AUC-ROC":   f"{cv_results[model]['roc_auc_mean']*100:.1f}%  {cv_results[model]['roc_auc_std']*100:.2f}%",
            } for model in cv_results
        }).T.rename_axis("Model")
        
        st.dataframe(cv_df, use_container_width=True)
        st.markdown(
            f"<p style='color:{TEXT_3}; font-size:0.78rem; margin-top:0.5rem;'>"
            "Cross-validation provides more reliable performance estimates by testing on 5 different data splits.</p>",
            unsafe_allow_html=True
        )
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown(
            f"<p style='font-weight:600; color:{TEXT_1}; margin-bottom:0.5rem;'>"
            f"Cross-Validated F1-Score Comparison</p>",
            unsafe_allow_html=True
        )
        
        # Prepare data for bar chart
        models_list = list(cv_results.keys())
        
        # Create bar chart
        fig = go.Figure()
        colors_bar = [TEAL, PURPLE, AMBER, ROSE]
        
        for i, model in enumerate(models_list):
            fig.add_trace(go.Bar(
                name=model,
                x=[model],
                y=[cv_results[model]['f1_mean']],
                error_y=dict(
                    type='data',
                    array=[cv_results[model]['f1_std']],
                    visible=True,
                    color=TEXT_2
                ),
                marker_color=colors_bar[i % 4],
                text=[f"{cv_results[model]['f1_mean']*100:.1f}%"],
                textposition='outside',
            ))
        
        fig.update_layout(
            **PLOTLY_LAYOUT,
            title="F1-Score with 5-Fold Cross-Validation",
            xaxis=dict(title="Model", color=TEXT_2, gridcolor=BORDER),
            yaxis=dict(title="F1-Score", range=[0, 1], color=TEXT_2, gridcolor=BORDER),
            showlegend=False,
            height=400,
            barmode='group',
        )
        st.plotly_chart(fig, use_container_width=True)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown(
            f"<p style='font-weight:600; color:{TEXT_1}; margin-bottom:0.5rem;'>ROC Curves - 5-Fold Cross-Validation</p>",
            unsafe_allow_html=True
        )
        
        # Plot ROC curves from CV results
        fig = plot_roc_curves_cv(cv_results)
        st.pyplot(fig)
        plt.close()
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown(
            f"<p style='font-weight:600; color:{TEXT_1}; margin-bottom:0.75rem;'>Average Confusion Matrices (5 Folds)</p>",
            unsafe_allow_html=True
        )
        cols = st.columns(2)
        for idx, name in enumerate(cv_results.keys()):
            with cols[idx % 2]:
                fig = plot_confusion_matrix_cv(cv_results, name)
                st.pyplot(fig)
                plt.close()
        st.markdown("</div>", unsafe_allow_html=True)

    # =============================================================================
# PAGE: ABOUT
# =============================================================================
else:

    st.markdown(
        "<div class='page-banner'>"
        f"<h1>About <span class='banner-accent'>{APP_NAME}</span></h1>"
        "<p>Cardiovascular risk assessment using the UCI Cleveland Heart Disease Dataset</p>"
        "</div>",
        unsafe_allow_html=True
    )

    # Get CV results for About page
    with st.spinner("Loading model performance..."):
        df = get_data()
        X = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values
        cv_results_tuple, _ = cross_validate_models(X, y, n_splits=5)
        cv_results = cv_results_tuple  # Unpack tuple
        
        # Find best models
        best_by_f1 = max(cv_results.keys(), key=lambda m: cv_results[m]['f1_mean'])
        best_f1 = cv_results[best_by_f1]

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown(
            f"<p style='font-weight:700; color:{TEXT_1}; font-size:0.95rem; margin-bottom:0.5rem;'>Mission</p>",
            unsafe_allow_html=True
        )
        st.markdown(
            f"<p style='color:{TEXT_2}; font-size:0.88rem; line-height:1.7;'>"
            "To provide accurate, accessible heart disease risk assessment using advanced machine learning "
            "on authentic medical data, supporting healthcare professionals in clinical decision-making."
            "</p>",
            unsafe_allow_html=True
        )
        st.markdown("<hr class='divider'>", unsafe_allow_html=True)

        st.markdown(
            f"<p style='font-weight:700; color:{TEXT_1}; font-size:0.95rem; margin-bottom:0.6rem;'>Features</p>",
            unsafe_allow_html=True
        )
        for item in [
            "AI-powered risk assessment with real-time predictions",
            "Prediction explanation showing key factors influencing each decision",
            "Personalized recommendations based on your specific risk factors",
            "Comprehensive clinical dashboard with analytics",
            "Multi-model comparison with cross-validation",
            "Patient history tracking within session",
        ]:
            st.markdown(
                f"<p style='color:{TEXT_2}; font-size:0.86rem; margin:0.3rem 0; padding-left:0.5rem; "
                f"border-left:2px solid {TEAL_DIM};'>{item}</p>",
                unsafe_allow_html=True
            )
        st.markdown("<hr class='divider'>", unsafe_allow_html=True)

        st.markdown(
            f"<p style='font-weight:700; color:{TEXT_1}; font-size:0.95rem; margin-bottom:0.6rem;'>Technology Stack</p>",
            unsafe_allow_html=True
        )
        for key, val in {
            "Dataset":   "Cleveland Heart Disease (UCI Repository ID: 45)",
            "Samples":   "303 patient records, 13 clinical features",
            "Features":  "age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal",
            "Models":    "Random Forest, SVM, Logistic Regression, Decision Tree",
            "Validation": "Stratified 5-Fold Cross-Validation",
            "Explainability": "Coefficient analysis & feature importance mapping",
            "Framework": "Streamlit, Python, Scikit-learn",
        }.items():
            st.markdown(
                f"<p style='font-size:0.86rem; margin:0.35rem 0;'>"
                f"<span style='color:{TEAL}; font-weight:600;'>{key}:</span> "
                f"<span style='color:{TEXT_2};'>{val}</span></p>",
                unsafe_allow_html=True
            )
        st.markdown("</div>", unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown(
            f"<p style='font-weight:700; color:{TEXT_1}; font-size:0.95rem; margin-bottom:0.4rem;'>Model Performance</p>"
            f"<p style='color:{TEXT_2}; font-size:0.82rem; margin-bottom:0.8rem;'>"
            "Stratified 5-Fold Cross-Validation results</p>",
            unsafe_allow_html=True
        )
        
        # Show best model info
        st.markdown(
            f"<p style='color:{TEXT_1}; font-size:0.9rem; margin-bottom:0.5rem;'>"
            f" <span class='badge badge-teal'>{best_by_f1}</span> Best by F1-Score: "
            f"<strong>{best_f1['f1_mean']*100:.1f}%</strong>  {best_f1['f1_std']*100:.2f}%</p>",
            unsafe_allow_html=True
        )
        
        # Show metrics for best model
        st.markdown(f"<p style='font-weight:600; color:{TEXT_1}; margin:0.5rem 0 0.2rem;'>Best Model Details ({best_by_f1})</p>", unsafe_allow_html=True)
        
        metric_bar("Accuracy", round(best_f1['accuracy_mean'] * 100))
        metric_bar("Precision", round(best_f1['precision_mean'] * 100))
        metric_bar("Recall", round(best_f1['recall_mean'] * 100))
        metric_bar("F1-Score", round(best_f1['f1_mean'] * 100))
        metric_bar("AUC-ROC", round(best_f1['roc_auc_mean'] * 100))

        st.markdown(
            f"<p style='color:{TEXT_3}; font-size:0.78rem; margin-top:0.6rem;'>"
            f"Values are averages across 5 folds.</p>",
            unsafe_allow_html=True
        )
        st.markdown("<hr class='divider'>", unsafe_allow_html=True)

        # Confusion matrix explainer
        st.markdown(
            f"<p style='font-weight:700; color:{TEXT_1}; font-size:0.95rem; margin-bottom:0.6rem;'>Reading the Confusion Matrix</p>",
            unsafe_allow_html=True
        )
        st.markdown(
            "<div class='cm-pre'>"
            "Example  Average across 5 folds\n\n"
            "            PREDICTED\n"
            "          No        Yes\n"
            "Actual  No  [ TN ]   [ FP ]   (healthy)\n"
            "        Yes [ FN ]   [ TP ]   (sick)\n\n"
            "TN: Correctly identified healthy\n"
            "FP: False alarms\n"
            "FN: Missed diagnoses  (most dangerous)\n"
            "TP: Correctly detected disease\n\n"
            "Recall    = TP / (TP + FN)   minimise missed patients\n"
            "Precision = TP / (TP + FP)   avoid false alarms\n"
            "F1-Score  = 2 * (Prec * Rec) / (Prec + Rec)"
            "</div>",
            unsafe_allow_html=True
        )
        st.markdown("<hr class='divider'>", unsafe_allow_html=True)

        st.markdown(
            f"<p style='font-weight:700; color:{TEXT_1}; font-size:0.95rem; margin-bottom:0.6rem;'>Dataset Information</p>",
            unsafe_allow_html=True
        )
        for fact in [
            ("Source", "UCI ML Repository (ID: 45)  Cleveland Clinic Foundation"),
            ("Records", "303 patient records"),
            ("Features", "13 clinical attributes"),
            ("Task", "Binary classification: disease present or absent"),
            ("Validation", "5-Fold Cross-Validation"),
            ("Preprocessing", f"Median imputation, StandardScaler, PCA ({PCA_COMPONENTS} components)"),
        ]:
            st.markdown(
                f"<p style='font-size:0.86rem; margin:0.3rem 0;'>"
                f"<span style='color:{TEAL}; font-weight:600;'>{fact[0]}:</span> "
                f"<span style='color:{TEXT_2};'>{fact[1]}</span></p>",
                unsafe_allow_html=True
            )
        st.markdown("</div>", unsafe_allow_html=True)

        st.warning(
            "**Medical Disclaimer:** This tool is for educational and screening purposes only. "
            "Always consult qualified healthcare professionals. Predictions are based on statistical "
            "patterns in 303 historical records and do not replace clinical judgment."
        )
        st.markdown(
            f"<p style='text-align:center; color:{TEXT_2}; margin-top:1rem; font-size:0.85rem;'>"
            f"Developed by <strong style='color:{TEXT_1};'>Ramya</strong></p>"
            f"<p style='text-align:center; color:{TEXT_3}; font-size:0.75rem;'>"
            f"2024 {APP_NAME}  All rights reserved</p>",
            unsafe_allow_html=True
        )

