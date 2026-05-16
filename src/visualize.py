import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import joblib

from train_model import train_model

model, columns, cm = train_model()

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues'
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.savefig("outputs/confusion_matrix.png")

print("Confusion matrix saved")

importances = model.feature_importances_

importance_df = pd.DataFrame({
    'Feature': columns,
    'Importance': importances
})

importance_df = importance_df.sort_values(
    by='Importance',
    ascending=False
)

plt.figure(figsize=(10, 6))

sns.barplot(
    x='Importance',
    y='Feature',
    data=importance_df
)

plt.title("Feature Importance")

plt.savefig("outputs/feature_importance.png")

print("Feature importance chart saved")