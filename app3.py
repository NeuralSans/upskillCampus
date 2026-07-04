import streamlit as st
import pickle

# ---------------- Page Configuration ----------------
st.set_page_config(
    page_title="Crop Production Prediction",
    page_icon="🌾",
    layout="centered"
)

# ---------------- Load Model ----------------
with open("crop_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("label_encoder.pkl", "rb") as f:
    le = pickle.load(f)

# ---------------- Title ----------------
st.title("🌾 Crop Production Prediction System")
st.markdown(
    "Predict the expected crop production using a Machine Learning model."
)

st.divider()

# ---------------- Inputs ----------------
crop = st.selectbox(
    "🌱 Select Crop",
    sorted(le.classes_)
)

col1, col2 = st.columns(2)

with col1:
    area = st.number_input(
        "📏 Area",
        min_value=0.0,
        value=100.0,
        step=1.0
    )

with col2:
    yield_value = st.number_input(
        "🌾 Yield",
        min_value=0.0,
        value=50.0,
        step=0.1
    )

st.divider()

# ---------------- Prediction ----------------
if st.button("🔍 Predict Production", use_container_width=True):

    crop_encoded = le.transform([crop])[0]

    prediction = model.predict(
        [[crop_encoded, area, yield_value]]
    )

    st.success("Prediction Successful")

    st.metric(
        label="🌾 Predicted Production",
        value=f"{prediction[0]:,.2f}"
    )

st.divider()

st.caption("Developed using Streamlit | Random Forest Regressor")