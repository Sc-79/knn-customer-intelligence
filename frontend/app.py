from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import yaml
from src.data_loader import load_and_split_data

# Page Config
st.set_page_config(
    page_title="KNN Customer Intelligence",
    page_icon="🤖",
    layout="wide",
)

# Custom CSS for a cute, clean look
st.markdown(
    """
    <style>
    .main {
        background-color: #f8f9fa;
    }
    .stButton>button {
        border-radius: 12px;
        font-weight: 600;
        background-color: #6c63ff;
        color: white;
        border: none;
        padding: 0.5rem 1.5rem;
    }
    .stButton>button:hover {
        background-color: #574fd6;
        color: white;
    }
    .prediction-card {
        padding: 1.5rem;
        border-radius: 16px;
        text-align: center;
        box-shadow: 0 4px 12px rgba(0,0,0,0.08);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_PATH = Path("models/knn_pipeline.joblib")


@st.cache_resource
def load_model_and_columns():
    if not MODEL_PATH.exists():
        return None, None
    model = joblib.load(MODEL_PATH)
    config = yaml.safe_load(Path("configs/config.yaml").read_text())
    X_train, _, _, _, _ = load_and_split_data(config)
    return model, list(X_train.columns)


# Header
st.title("🤖 KNN Customer Intelligence")
st.caption("Predict customer churn risk using K-Nearest Neighbors with real-time probability scoring ✨")
st.divider()

model, feature_columns = load_model_and_columns()

if model is None:
    st.error("Model not found! Please run `python -m src.train` in your terminal first.")
    st.stop()

# Sidebar Inputs
st.sidebar.header("Customer Profile")
st.sidebar.write("Adjust the sliders and dropdowns to simulate a customer.")

senior_citizen = st.sidebar.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
tenure = st.sidebar.slider("Tenure (Months)", min_value=0, max_value=72, value=12)
monthly_charges = st.sidebar.slider("Monthly Charges ($)", min_value=18.0, max_value=120.0, value=70.0, step=0.5)
total_charges = st.sidebar.number_input("Total Charges ($)", min_value=0.0, max_value=10000.0, value=float(tenure * monthly_charges))

contract = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
internet_service = st.sidebar.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
payment_method = st.sidebar.selectbox(
    "Payment Method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
)
tech_support = st.sidebar.selectbox("Tech Support", ["No", "Yes", "No internet service"])

# Build Input Vector matching trained columns
def build_input_row():
    row = {col: 0 for col in feature_columns}
    if "SeniorCitizen" in row:
        row["SeniorCitizen"] = senior_citizen
    if "tenure" in row:
        row["tenure"] = tenure
    if "MonthlyCharges" in row:
        row["MonthlyCharges"] = monthly_charges
    if "TotalCharges" in row:
        row["TotalCharges"] = total_charges

    # One-hot mappings (matching pandas get_dummies drop_first=True)
    if f"Contract_{contract}" in row:
        row[f"Contract_{contract}"] = 1
    if f"InternetService_{internet_service}" in row:
        row[f"InternetService_{internet_service}"] = 1
    if f"PaymentMethod_{payment_method}" in row:
        row[f"PaymentMethod_{payment_method}"] = 1
    if f"TechSupport_{tech_support}" in row:
        row[f"TechSupport_{tech_support}"] = 1

    return pd.DataFrame([row])


# Main Dashboard Layout
col1, col2 = st.columns([1.2, 1])

with col1:
    st.subheader("Selected Profile Summary")
    summary_df = pd.DataFrame(
        {
            "Attribute": ["Tenure", "Monthly Charges", "Total Charges", "Contract", "Internet", "Tech Support"],
            "Value": [f"{tenure} months", f"${monthly_charges:.2f}", f"${total_charges:.2f}", contract, internet_service, tech_support],
        }
    )
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    predict_clicked = st.button("Predict Churn Risk", use_container_width=True)

with col2:
    st.subheader("Prediction Result")
    if predict_clicked:
        input_df = build_input_row()
        pred = int(model.predict(input_df)[0])
        prob = float(model.predict_proba(input_df)[0][1])

        if pred == 1:
            st.markdown(
                f"""
                <div class="prediction-card" style="background-color: #ffe5e5; border: 2px solid #ff6b6b;">
                    <h2 style="color: #d63031; margin: 0;">High Churn Risk ⚠️</h2>
                    <p style="font-size: 1.2rem; color: #2d3436; margin-top: 0.5rem;">
                        Churn Probability: <b>{prob * 100:.1f}%</b>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(prob)
            st.info("Tip: Consider offering a loyalty discount or a 1-year contract upgrade.")
        else:
            st.markdown(
                f"""
                <div class="prediction-card" style="background-color: #e3fcef; border: 2px solid #00b894;">
                    <h2 style="color: #00b894; margin: 0;">Likely to Stay ✅</h2>
                    <p style="font-size: 1.2rem; color: #2d3436; margin-top: 0.5rem;">
                        Churn Probability: <b>{prob * 100:.1f}%</b>
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(prob)
            st.success("Great! This customer profile looks stable and satisfied.")
    else:
        st.info("Adjust the sidebar controls and click **Predict Churn Risk** to see the result.")