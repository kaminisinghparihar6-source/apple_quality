.hero p {color: #53665a; margin: 8px 0 0 0; font-size: 1.05rem;}
.section-card {
    background: rgba(255,255,255,.88); padding: 22px;
    border-radius: 18px; border: 1px solid #e6efe7;
    box-shadow: 0 5px 18px rgba(50,80,60,.07);
}
div[data-testid="stMetric"] {
    background: white; padding: 15px; border-radius: 15px;
    border: 1px solid #e7efe8; box-shadow: 0 4px 14px rgba(50,80,60,.06);
}
.stButton > button {
    background: linear-gradient(90deg, #3b9b63, #78bd75);
    color: white; border: 0; border-radius: 12px; padding: .65rem 1.2rem;
    font-weight: 700; transition: .25s;
}
.stButton > button:hover {transform: translateY(-2px); box-shadow: 0 6px 16px #9bc9a5;}
div[data-testid="stProgress"] > div > div {background-color: #55a86b;}
footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return joblib.load("apple_quality.pkl")

try:
    model = load_model()
except Exception as e:
    st.error("Model load nahi ho raha. apple_quality.pkl ko app.py ke saath same folder mein rakhein.")
    st.exception(e)
    st.stop()

# ---------------- HEADER ----------------
st.markdown("""
<div class="hero">
    <h1>🍎 Apple Quality Predictor</h1>
    <p>Enter four apple features and predict whether the apple quality is Good or Bad.</p>
</div>
""", unsafe_allow_html=True)

st.write("")
c1, c2, c3 = st.columns(3)
c1.metric("Model", "Logistic Regression")
c2.metric("Input Features", "4")
c3.metric("Output Classes", "Good / Bad")

st.write("")
st.markdown("### 🌿 Enter Apple Details")
st.caption("Please enter values for all four features used while training your model.")

# Keep the exact same four features and order as the uploaded training notebook.
with st.form("apple_prediction_form"):
    left, right = st.columns(2)
    with left:
        weight = st.number_input("⚖️ Weight", value=-1.50, step=0.01, format="%.2f")
        sweetness = st.number_input("🍯 Sweetness", value=2.30, step=0.01, format="%.2f")
    with right:
        crunchiness = st.number_input("🥨 Crunchiness", value=0.50, step=0.01, format="%.2f")
        juiciness = st.number_input("💧 Juiciness", value=1.20, step=0.01, format="%.2f")

    submitted = st.form_submit_button("✨ Predict Apple Quality", use_container_width=True)

if submitted:
    input_data = pd.DataFrame([{
        "Weight": weight,
        "Sweetness": sweetness,
        "Crunchiness": crunchiness,
        "Juiciness": juiciness
    }])

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]
    class_probabilities = dict(zip(model.classes_, probabilities))
    confidence = float(max(probabilities)) * 100

    st.write("")
    st.markdown("### 🎯 Prediction Result")
    result_col, confidence_col = st.columns([1, 1])

    with result_col:
        if prediction == "good":
            st.success("🍏 Good Quality Apple")
            st.markdown("The model predicts that this apple has **Good Quality**.")
        else:
            st.warning("🍎 Bad Quality Apple")
            st.markdown("The model predicts that this apple has **Bad Quality**.")

    with confidence_col:
        st.metric("Model confidence", f"{confidence:.2f}%")
        st.progress(int(round(confidence)))

    st.markdown("#### Class probability")
    good_prob = float(class_probabilities.get("good", 0)) * 100
    bad_prob = float(class_probabilities.get("bad", 0)) * 100
    p1, p2 = st.columns(2)
    p1.metric("Good Quality", f"{good_prob:.2f}%")
    p2.metric("Bad Quality", f"{bad_prob:.2f}%")

    with st.expander("View entered feature values"):
        st.dataframe(input_data, use_container_width=True, hide_index=True)

st.write("")
st.markdown("---")
st.caption("Note: This is an educational machine-learning prediction. Results depend on the model and the values entered.")

