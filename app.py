
import streamlit as st
import pandas as pd
import numpy as np
import time

from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# PAGE CONFIG
st.set_page_config(
    page_title="Apple Quality Prediction",
    page_icon="🍎",
    layout="wide"
)

# CSS
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #e8f5e9, #f1f8e9);
}

.title {
    text-align:center;
    color:#166534;
    font-size:40px;
    font-weight:800;
}

.subtitle {
    text-align:center;
    color:#64748b;
    font-size:17px;
}

div[data-testid="stForm"] {
    background:white;
    padding:25px;
    border-radius:18px;
    box-shadow:0 5px 20px rgba(0,0,0,0.08);
}

div[data-testid="stFormSubmitButton"] button {
    background:linear-gradient(90deg,#15803d,#22c55e);
    color:white;
    border-radius:12px;
    font-size:18px;
    font-weight:bold;
    height:50px;
}

.result {
    background:white;
    padding:30px;
    border-radius:20px;
    text-align:center;
    box-shadow:0 5px 20px rgba(0,0,0,0.08);
    animation:appear 1s ease;
}

@keyframes appear {
    from {opacity:0; transform:translateY(25px);}
    to {opacity:1; transform:translateY(0);}
}
</style>
""", unsafe_allow_html=True)

# HEADER
st.markdown(
    '<div class="title">🍎 Apple Quality Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Smart AI Based Apple Quality Detection System</div>',
    unsafe_allow_html=True
)

st.write("")

# SIDEBAR
with st.sidebar:
    st.title("🍏 Apple AI")
    st.write("Machine Learning Project")
    uploaded_file = st.file_uploader(
        "Upload Apple Quality Dataset",
        type=["csv"]
    )

# FEATURES - ONLY FOUR
FEATURES = [
    "Weight",
    "Crunchiness",
    "Sweetness",
    "Juiciness"
]

# LOAD DATA
try:
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_csv("apple_quality.csv")

    df.columns = df.columns.str.strip()

    df = df.drop(
        columns=["A_id", "Id", "ID"],
        errors="ignore"
    )

    required = FEATURES + ["Quality"]

    missing = [c for c in required if c not in df.columns]

    if missing:
        st.error(f"Missing columns: {missing}")
        st.stop()

    df = df[required].copy()

    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["Quality"])

    if df.empty:
        st.error("Dataset is empty!")
        st.stop()

except FileNotFoundError:
    st.error("Please upload apple_quality.csv from the sidebar.")
    st.stop()

except Exception as e:
    st.error(f"Dataset Error: {e}")
    st.stop()

# TRAIN MODEL
@st.cache_resource
def train_model(data):
    X = data[FEATURES]
    y = data["Quality"].astype(str).str.strip().str.lower()

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced"
        ))
    ])

    model.fit(X, y)
    return model

try:
    model = train_model(df)
except Exception as e:
    st.error(f"Training Error: {e}")
    st.stop()

# DASHBOARD
st.divider()

c1, c2, c3 = st.columns(3)

c1.metric("Total Samples", len(df))
c2.metric("Input Features", "4")
c3.metric("Algorithm", "Random Forest")

st.divider()

# INPUT FORM
st.subheader("🔍 Enter Apple Details")

with st.form("apple_form"):

    col1, col2 = st.columns(2)

    with col1:
        weight = st.number_input(
            "⚖️ Weight",
            value=-1.45,
            step=0.01,
            format="%.2f"
        )

        sweetness = st.number_input(
            "🍯 Sweetness",
            value=2.30,
            step=0.01,
            format="%.2f"
        )

    with col2:
        crunchiness = st.number_input(
            "🥬 Crunchiness",
            value=0.50,
            step=0.01,
            format="%.2f"
        )

        juiciness = st.number_input(
            "💧 Juiciness",
            value=1.20,
            step=0.01,
            format="%.2f"
        )

    st.write("")

    predict = st.form_submit_button(
        "🍎 Predict Apple Quality",
        use_container_width=True
    )

# PREDICTION
if predict:

    input_data = pd.DataFrame([[
        weight,
        crunchiness,
        sweetness,
        juiciness
    ]], columns=FEATURES)

    st.divider()

    progress = st.progress(0)
    status = st.empty()

    try:
        status.info("🔍 Analyzing Apple Features...")
        progress.progress(25)
        time.sleep(0.5)

        status.info("🤖 Running Machine Learning Model...")
        progress.progress(60)
        time.sleep(0.5)

        status.info("⚙️ Generating Prediction...")
        progress.progress(85)

        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]

        confidence = np.max(probabilities) * 100

        progress.progress(100)
        time.sleep(0.4)

        progress.empty()
        status.empty()

        # RESULT
        if prediction == "good":

            st.balloons()

            st.markdown(f"""
            <div class="result">
                <h1>🍏</h1>
                <h1 style="color:#15803d;">GOOD QUALITY</h1>
                <h3>Apple is predicted as Good Quality!</h3>
                <h2 style="color:#15803d;">
                    {confidence:.2f}% Confidence
                </h2>
                <p>AI Prediction Completed Successfully</p>
            </div>
            """, unsafe_allow_html=True)

        else:

            st.markdown(f"""
            <div class="result">
                <h1>🍎</h1>
                <h1 style="color:#dc2626;">BAD QUALITY</h1>
                <h3>Apple is predicted as Bad Quality!</h3>
                <h2 style="color:#dc2626;">
                    {confidence:.2f}% Confidence
                </h2>
                <p>AI Prediction Completed Successfully</p>
            </div>
            """, unsafe_allow_html=True)

        # PROBABILITY
        st.subheader("📊 Prediction Analysis")

        result_df = pd.DataFrame({
            "Quality": model.classes_,
            "Probability (%)": probabilities * 100
        })

        st.bar_chart(
            result_df.set_index("Quality")
        )

    except Exception as e:
        progress.empty()
        status.empty()
        st.error(f"Prediction Error: {e}")

# FOOTER
st.divider()

st.markdown("""
<div style="text-align:center;color:#64748b;padding:15px;">
🍎 Apple Quality Prediction System<br>
Developed using Python | Streamlit | Machine Learning
</div>
""", unsafe_allow_html=True)
