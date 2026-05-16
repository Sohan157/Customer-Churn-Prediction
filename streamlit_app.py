import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)

# ---------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------

st.markdown("""
<style>

.main {
    background-color: #f5f7fa;
}

h1 {
    color: #1f2937;
}

.stMetric {
    background-color: white;
    padding: 15px;
    border-radius: 12px;
    box-shadow: 0px 2px 10px rgba(0,0,0,0.05);
}

.block-container {
    padding-top: 2rem;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# LOAD MODEL
# ---------------------------------------------------

model = joblib.load("models/churn_model.pkl")

# ---------------------------------------------------
# HEADER
# ---------------------------------------------------

st.title("📊 Customer Churn Prediction Dashboard")

st.markdown("""
Predict whether a customer is likely to leave the company using Machine Learning.
""")

st.markdown("---")

# ---------------------------------------------------
# SIDEBAR INPUTS
# ---------------------------------------------------

st.sidebar.title("⚙️ Customer Details")

tenure = st.sidebar.slider(
    "Tenure Months",
    1,
    72,
    12
)

usage_hours = st.sidebar.slider(
    "Monthly Usage Hours",
    1,
    300,
    100
)

support_tickets = st.sidebar.slider(
    "Support Tickets",
    0,
    10,
    2
)

monthly_bill = st.sidebar.slider(
    "Monthly Bill",
    200,
    3000,
    1200
)

login_count = st.sidebar.slider(
    "Login Count",
    1,
    100,
    40
)

payment_delay = st.sidebar.slider(
    "Payment Delay Days",
    0,
    30,
    5
)

predict_button = st.sidebar.button("🚀 Predict Churn")

# ---------------------------------------------------
# MAIN LAYOUT
# ---------------------------------------------------

left_col, right_col = st.columns([1, 1])

# ---------------------------------------------------
# PREDICTION SECTION
# ---------------------------------------------------

with left_col:

    st.subheader("📈 Prediction Results")

    if predict_button:

        customer_data = pd.DataFrame([{
            "tenure_months": tenure,
            "monthly_usage_hours": usage_hours,
            "support_tickets": support_tickets,
            "monthly_bill": monthly_bill,
            "login_count": login_count,
            "payment_delay_days": payment_delay
        }])

        prediction = model.predict(customer_data)[0]

        probability = model.predict_proba(customer_data)[0][1]

        st.metric(
            "Churn Probability",
            f"{round(probability * 100, 2)}%"
        )

        # Risk category
        if probability >= 0.7:

            st.error("🔴 HIGH RISK CUSTOMER")

            risk = "High"

            recommendation = """
            • Offer discount or cashback  
            • Priority support assistance  
            • Retention phone call  
            • Personalized offers  
            """

        elif probability >= 0.4:

            st.warning("🟠 MEDIUM RISK CUSTOMER")

            risk = "Medium"

            recommendation = """
            • Send promotional offers  
            • Email engagement campaigns  
            • Loyalty rewards  
            """

        else:

            st.success("🟢 LOW RISK CUSTOMER")

            risk = "Low"

            recommendation = """
            • Customer is stable  
            • Continue regular engagement  
            """

        st.subheader("📌 Risk Category")

        st.info(f"{risk} Risk")

        st.subheader("💡 Suggested Actions")

        st.markdown(recommendation)

    else:

        st.info("Enter customer details and click Predict Churn.")

# ---------------------------------------------------
# FEATURE IMPORTANCE
# ---------------------------------------------------

with right_col:

    st.subheader("📊 Feature Importance")

    features = [
        "Tenure",
        "Usage Hours",
        "Support Tickets",
        "Monthly Bill",
        "Login Count",
        "Payment Delay"
    ]

    importance = model.feature_importances_

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.barh(features, importance)

    ax.set_xlabel("Importance Score")

    ax.set_title("Top Features Affecting Churn")

    st.pyplot(fig)

# ---------------------------------------------------
# FOOTER
# ---------------------------------------------------

st.markdown("---")

st.caption("Built with Streamlit and Machine Learning")