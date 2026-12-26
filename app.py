import streamlit as st
import pandas as pd
import joblib
import warnings
from pathlib import Path
from sklearn.exceptions import InconsistentVersionWarning

warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

MODEL_DIR = Path(__file__).resolve().parent / "models"

model = joblib.load(MODEL_DIR / "KNN_heart.pkl")
scaler = joblib.load(MODEL_DIR / "scaler.pkl")
expected_columns = joblib.load(MODEL_DIR / "columns.pkl")

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon=":heart:",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --primary: #2583B8;
        --teal: #20A39E;
        --navy: #183153;
        --text: #334155;
        --muted: #66788A;
        --border: #DCE7EF;
        --surface: #FFFFFF;
        --background: #F4F8FC;
    }

    .stApp {
        background: var(--background);
        color: var(--text);
    }

    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid var(--border);
    }

    [data-testid="stSidebar"] > div {
        padding-top: 2rem;
    }

    .block-container {
        max-width: 1180px;
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        overflow-x: hidden;
    }

    h1, h2, h3, p {
        color: var(--navy);
    }

    .header-card {
        background: #FFFFFF;
        border: 1px solid var(--border);
        border-radius: 16px;
        padding: 20px 26px;
        margin-bottom: 16px;
        box-shadow: 0 8px 24px rgba(31, 90, 120, 0.07);
    }

    .header-card h1 {
        margin: 0 0 6px 0;
        font-size: 2.25rem;
        font-weight: 750;
        letter-spacing: -0.02em;
    }

    .header-card .subtitle {
        color: var(--primary);
        font-size: 1.05rem;
        font-weight: 700;
        margin-bottom: 8px;
    }

    .header-card .description {
        color: var(--muted);
        margin: 0;
        max-width: 760px;
        line-height: 1.45;
    }

    .section-title {
        display: flex;
        align-items: center;
        gap: 8px;
        color: var(--navy);
        font-size: 1rem;
        font-weight: 750;
        margin: 0;
        padding: 0 0 8px 0;
        border-bottom: 1px solid #EDF3F6;
        white-space: nowrap;
    }

    .section-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: var(--teal);
        box-shadow: 0 0 0 4px #e6f5f3;
    }

    div[data-testid="stSlider"] label,
    div[data-testid="stSelectbox"] label,
    div[data-testid="stNumberInput"] label {
        font-weight: 650;
        color: var(--text);
        font-size: 0.86rem;
        margin-bottom: 2px;
        padding-bottom: 0;
        line-height: 1.25;
    }

    /* Equal-height input cards */
    [data-testid="stHorizontalBlock"] {
        align-items: stretch;
    }

    [data-testid="stHorizontalBlock"] > [data-testid="column"] {
        min-width: 0;
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        width: 100%;
        height: 100%;
        min-height: 310px;
        box-sizing: border-box;
        background: #FFFFFF;
        border: 1px solid var(--border) !important;
        border-radius: 14px;
        box-shadow: 0 5px 18px rgba(31, 90, 120, 0.055);
        padding: 14px 16px 16px 16px;
        transition: border-color 0.16s ease, box-shadow 0.16s ease;
    }

    [data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: #BCD3E0 !important;
        box-shadow: 0 8px 20px rgba(31, 90, 120, 0.08);
    }

    [data-testid="stVerticalBlockBorderWrapper"] [data-testid="stVerticalBlock"] {
        gap: 0.55rem;
    }

    [data-testid="stForm"] {
        border: 0;
        padding: 0;
    }

    /* Target rendered BaseWeb select and input components */
    div[data-testid="stSelectbox"],
    div[data-testid="stNumberInput"] {
        width: 100%;
    }

    div[data-testid="stSelectbox"] [data-baseweb="select"],
    div[data-testid="stSelectbox"] [data-baseweb="select"] > div,
    div[data-testid="stSelectbox"] [data-baseweb="select"] [role="combobox"],
    div[data-testid="stNumberInput"] [data-baseweb="input"],
    div[data-testid="stNumberInput"] [data-baseweb="base-input"],
    div[data-testid="stNumberInput"] [data-baseweb="base-input"] > div,
    div[data-testid="stNumberInput"] [data-testid="stNumberInputContainer"] {
        background: #FFFFFF !important;
        background-color: #FFFFFF !important;
        color: var(--navy) !important;
    }

    div[data-testid="stSelectbox"] [data-baseweb="select"] > div,
    div[data-testid="stNumberInput"] [data-testid="stNumberInputContainer"] {
        min-height: 42px;
        border: 1px solid var(--border) !important;
        border-radius: 9px !important;
        box-shadow: none;
    }

    div[data-testid="stSelectbox"] [data-baseweb="select"] > div:hover,
    div[data-testid="stNumberInput"] [data-testid="stNumberInputContainer"]:hover {
        border-color: #9EBFD1 !important;
    }

    div[data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within,
    div[data-testid="stNumberInput"] [data-testid="stNumberInputContainer"]:focus-within {
        border-color: var(--teal) !important;
        box-shadow: 0 0 0 2px rgba(32, 163, 158, 0.10) !important;
    }

    div[data-testid="stSelectbox"] [data-baseweb="select"] input,
    div[data-testid="stSelectbox"] [data-baseweb="select"] span,
    div[data-testid="stNumberInput"] input {
        color: var(--navy) !important;
        background: #FFFFFF !important;
        background-color: #FFFFFF !important;
        -webkit-text-fill-color: var(--navy) !important;
        caret-color: var(--navy);
    }

    div[data-testid="stSelectbox"] [data-baseweb="select"] svg,
    div[data-testid="stNumberInput"] svg {
        fill: var(--navy) !important;
        color: var(--navy) !important;
    }

    div[data-testid="stNumberInput"] button {
        background: #F2F7FA !important;
        color: var(--navy) !important;
        border: 0 !important;
    }

    [data-baseweb="menu"],
    [role="listbox"],
    [role="option"] {
        background: #FFFFFF !important;
        color: var(--navy) !important;
    }

    [role="option"][aria-selected="true"] {
        background: #EAF4F8 !important;
    }

    /* Slider alignment */
    div[data-testid="stSlider"] {
        padding-top: 1px;
    }

    div[data-testid="stSlider"] [role="slider"] {
        background-color: var(--primary) !important;
        border-color: var(--primary) !important;
    }

    .stButton {
        display: flex;
        justify-content: center;
        margin-top: 10px;
    }

    .stButton > button {
        min-width: 260px;
        height: 52px;
        border: 0;
        border-radius: 12px;
        background: linear-gradient(135deg, var(--primary) 0%, var(--teal) 100%);
        color: #FFFFFF;
        font-weight: 750;
        letter-spacing: 0.01em;
        box-shadow: 0 8px 18px rgba(22, 119, 168, 0.22);
        transition: transform 0.16s ease, box-shadow 0.16s ease;
    }

    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 10px 22px rgba(37, 131, 184, 0.24);
        color: #FFFFFF;
    }

    .result-card {
        border-radius: 16px;
        padding: 22px 24px;
        margin-top: 22px;
    }

    .result-card.warning {
        background: #fff5f3;
        border: 1px solid #f2b9ae;
        border-left: 5px solid #c94f3d;
    }

    .result-card.positive {
        background: #effaf6;
        border: 1px solid #addbca;
        border-left: 5px solid #238c74;
    }

    .result-card h3 {
        margin: 0 0 6px 0;
        font-size: 1.22rem;
    }

    .result-card p {
        margin: 0;
        color: #526777;
        line-height: 1.55;
    }

    .sidebar-brand {
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 1.05rem;
        font-weight: 800;
        color: var(--navy);
        margin-bottom: 14px;
    }

    .brand-mark {
        width: 38px;
        height: 38px;
        border-radius: 10px;
        display: grid;
        place-items: center;
        background: #e5f3f7;
        color: var(--primary);
        font-size: 1.15rem;
    }

    .sidebar-card {
        background: #f7fafb;
        border: 1px solid var(--border);
        border-radius: 12px;
        padding: 12px 13px;
        margin-bottom: 10px;
    }

    .sidebar-card .label {
        color: var(--muted);
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        margin-bottom: 4px;
    }

    .sidebar-card .value {
        color: var(--navy);
        font-weight: 750;
        font-size: 0.95rem;
    }

    .sidebar-note {
        color: var(--muted);
        font-size: 0.82rem;
        line-height: 1.45;
        margin: 10px 0 0 0;
    }

    @media (max-width: 900px) {
        .block-container {
            padding-left: 1rem;
            padding-right: 1rem;
        }

        .header-card {
            padding: 18px 20px;
        }

        .header-card h1 {
            font-size: 1.75rem;
        }

        .block-container [data-testid="stHorizontalBlock"] {
            flex-direction: column;
        }

        .block-container [data-testid="stHorizontalBlock"] > [data-testid="column"] {
            width: 100% !important;
            flex: 1 1 100% !important;
            min-width: 100% !important;
        }

        [data-testid="stVerticalBlockBorderWrapper"] {
            margin-bottom: 10px;
            min-height: 0;
            height: auto;
        }

        .stButton > button {
            width: 100%;
            min-width: 0;
        }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="brand-mark">♥</div>
            <span>Clinical Dashboard</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <div class="sidebar-card">
            <div class="label">Model</div>
            <div class="value">K-Nearest Neighbors</div>
        </div>
        <div class="sidebar-card">
            <div class="label">Configuration</div>
            <div class="value">5 Neighbors</div>
        </div>
        <div class="sidebar-card">
            <div class="label">Input Features</div>
            <div class="value">15 Encoded Features</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="sidebar-note"><strong>How it works</strong><br>'
        "The model compares the entered clinical measurements with scaled patient data "
        "and predicts heart disease risk using KNN classification.</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="sidebar-note"><strong>Medical disclaimer</strong><br>'
        "For educational use only. This tool does not replace professional medical evaluation "
        "or diagnosis.</p>",
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="header-card">
        <h1>Heart Disease Prediction</h1>
        <div class="subtitle">Machine Learning Powered Health Risk Assessment</div>
        <p class="description">
            Enter the patient’s clinical details below to generate a heart disease risk assessment
            using a trained K-Nearest Neighbors model.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.form("patient_form"):
    personal_col, heart_col, clinical_col = st.columns(3, gap="medium")

    with personal_col:
        with st.container(border=True):
            st.markdown(
                '<div class="section-title">'
                '<span class="section-dot"></span>Personal Information</div>',
                unsafe_allow_html=True,
            )
            age = st.slider("Age", 18, 100, 40)
            sex = st.selectbox("Sex", ["M", "F"])

    with heart_col:
        with st.container(border=True):
            st.markdown(
                '<div class="section-title">'
                '<span class="section-dot"></span>Heart Health</div>',
                unsafe_allow_html=True,
            )
            chest_pain = st.selectbox(
                "Chest Pain Type",
                ["ATA", "NAP", "TA", "ASY"],
            )
            resting_bp = st.number_input(
                "Resting Blood Pressure (mm Hg)",
                min_value=80,
                max_value=200,
                value=120,
            )
            cholesterol = st.number_input(
                "Cholesterol (mg/dl)",
                min_value=100,
                max_value=600,
                value=200,
            )

    with clinical_col:
        with st.container(border=True):
            st.markdown(
                '<div class="section-title">'
                '<span class="section-dot"></span>Clinical Measurements</div>',
                unsafe_allow_html=True,
            )
            fasting_bs = st.selectbox(
                "Fasting Blood Sugar > 120 mg/dl",
                [0, 1],
            )
            resting_ecg = st.selectbox(
                "Resting ECG",
                ["Normal", "ST", "LVH"],
            )
            max_hr = st.slider("Maximum Heart Rate", 60, 220, 150)

    submitted = st.form_submit_button(
        "Predict Heart Disease",
        use_container_width=False,
        type="primary",
    )

if submitted:
    raw_input = {
        "Age": age,
        "RestingBP": resting_bp,
        "Cholesterol": cholesterol,
        "FastingBS": fasting_bs,
        "MaxHR": max_hr,
        "Sex_" + sex: 1,
        "ChestPainType_" + chest_pain: 1,
        "RestingECG_" + resting_ecg: 1,
    }

    input_df = pd.DataFrame([raw_input])
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]
    scaled_input = scaler.transform(input_df)
    prediction = int(model.predict(scaled_input)[0])

    if prediction == 1:
        st.markdown(
            """
            <div class="result-card warning">
                <h3>⚠ High Risk of Heart Disease</h3>
                <p>
                    The KNN machine learning model classified these inputs in the high-risk category.
                    Please seek professional medical evaluation for an accurate diagnosis.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="result-card positive">
                <h3>✓ Low Risk of Heart Disease</h3>
                <p>
                    The KNN machine learning model classified these inputs in the low-risk category.
                    Continue regular health monitoring and consult a healthcare professional when needed.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )