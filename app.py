import streamlit as st
col1, col2 = st.columns(2)
with col1:
    with col1:
        weight = st.number_input("Weight", value=-1.50, step=0.01, format="%.2f")
        sweetness = st.number_input("Sweetness", value=2.30, step=0.01, format="%.2f")

    with col2:
        crunchiness = st.number_input("Crunchiness", value=0.50, step=0.01, format="%.2f")
        juiciness = st.number_input("Juiciness", value=1.20, step=0.01, format="%.2f")

    predict_button = st.form_submit_button("🍎 Predict Apple Quality", use_container_width=True)

if predict_button:
    input_data = pd.DataFrame([{
        "Weight": weight,
        "Sweetness": sweetness,
        "Crunchiness": crunchiness,
        "Juiciness": juiciness
    }])

    try:
        prediction = model.predict(input_data)[0]
        probabilities = model.predict_proba(input_data)[0]
        class_probabilities = dict(zip(model.classes_, probabilities))

        st.divider()
        st.header("Prediction Result")

        if prediction == "good":
            st.success("🍏 Good Quality Apple")
        else:
            st.warning("🍎 Bad Quality Apple")

        good_probability = float(class_probabilities.get("good", 0)) * 100
        bad_probability = float(class_probabilities.get("bad", 0)) * 100
        confidence = max(good_probability, bad_probability)

        metric1, metric2, metric3 = st.columns(3)
        metric1.metric("Good Quality Probability", f"{good_probability:.2f}%")
        metric2.metric("Bad Quality Probability", f"{bad_probability:.2f}%")
        metric3.metric("Prediction Confidence", f"{confidence:.2f}%")

        st.subheader("Entered Feature Values")
        st.dataframe(input_data, use_container_width=True, hide_index=True)

    except Exception as error:
        st.error("Prediction mein error aaya. Please input values aur model file check karein.")
        st.code(str(error))

st.divider()
st.caption("Educational machine-learning project | Model: Logistic Regression | Features: 4")


