import joblib
import pandas as pd

model = joblib.load("models/churn_model.pkl")

sample_customer = pd.DataFrame([
    {
        "tenure_months": 2,
        "monthly_usage_hours": 20,
        "support_tickets": 8,
        "monthly_bill": 2500,
        "login_count": 5,
        "payment_delay_days": 20
    }
])

prediction = model.predict(sample_customer)[0]
probability = model.predict_proba(sample_customer)[0][1]

print("Prediction:", prediction)
print("Churn Probability:", round(probability * 100, 2), "%")

if prediction == 1:
    print("Customer is likely to leave")
else:
    print("Customer is likely to stay")
