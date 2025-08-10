import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib

st.set_page_config(page_title="Mohs Hardness Prediction", layout="centered")

st.title("🔬 Mohs Hardness Prediction App")
st.markdown("Predict hardness using your trained ML model and view analysis visualizations.")

st.subheader("📊 Model Insights")
tabs = st.tabs([
    "📈 Hardness Distribution", 
    "🧮 Correlation Matrix", 
    "📉 Actual vs Predicted", 
    "🎯 Feature Importance"
])

image_files = [
    "hardness_distribution.png",
    "correlation_matrix.png",
    "actual_vs_predicted.png",
    "feature_importance.png"
]

for tab, img in zip(tabs, image_files):
    with tab:
        st.image(img, use_column_width=True)

@st.cache_resource
def load_model():
    model = joblib.load("model.pkl")
    features = model.feature_names_in_
    return model, features

model, feature_cols = load_model()

st.subheader("📥 Upload Test CSV")
uploaded_file = st.file_uploader("Upload a CSV file to predict Mohs Hardness", type=["csv"])

if uploaded_file:
    try:
        test_data = pd.read_csv(uploaded_file)

        if set(feature_cols).issubset(test_data.columns):
            test_input = test_data[feature_cols]
            predictions = model.predict(test_input)
            test_data["Predicted Hardness"] = predictions

            st.success("✅ Predictions completed!")
            st.dataframe(test_data.head())

            csv = test_data.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📤 Download Predictions as CSV",
                data=csv,
                file_name="predicted_hardness.csv",
                mime="text/csv"
            )
        else:
            missing = set(feature_cols) - set(test_data.columns)
            st.error(f"❌ Missing required columns: {', '.join(missing)}")

    except Exception as e:
        st.error(f"⚠️ Error reading file: {e}")
