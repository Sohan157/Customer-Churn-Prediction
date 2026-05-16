import pandas as pd
import numpy as np
from faker import Faker
import os

fake = Faker()
np.random.seed(42)

rows = 2000
data = []

for i in range(rows):
    tenure = np.random.randint(1, 72)
    usage_hours = np.random.randint(1, 300)
    support_tickets = np.random.randint(0, 10)
    monthly_bill = np.random.randint(200, 3000)
    login_count = np.random.randint(1, 100)
    payment_delay = np.random.randint(0, 30)

    churn = 0

    if usage_hours < 50:
        churn += 1

    if support_tickets > 5:
        churn += 1

    if payment_delay > 15:
        churn += 1

    if tenure < 6:
        churn += 1

    churn = 1 if churn >= 2 else 0

    data.append({
        "customer_id": f"CUST_{i+1}",
        "tenure_months": tenure,
        "monthly_usage_hours": usage_hours,
        "support_tickets": support_tickets,
        "monthly_bill": monthly_bill,
        "login_count": login_count,
        "payment_delay_days": payment_delay,
        "churn": churn
    })

df = pd.DataFrame(data)

os.makedirs("data", exist_ok=True)
csv_path = "data/churn_data.csv"
df.to_csv(csv_path, index=False)

print("Dataset generated successfully")
