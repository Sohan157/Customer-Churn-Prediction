import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from preprocess import load_data, preprocess_data

def train_model():

    df = load_data("data/churn_data.csv")

    X, y = preprocess_data(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("Accuracy:", accuracy)

    report = classification_report(y_test, predictions)

    print(report)

    os.makedirs("models", exist_ok=True)

    joblib.dump(model, "models/churn_model.pkl")

    print("Model saved successfully")

    os.makedirs("outputs", exist_ok=True)

    with open("outputs/classification_report.txt", "w") as f:
        f.write(report)

    cm = confusion_matrix(y_test, predictions)

    return model, X.columns, cm

if __name__ == "__main__":
    train_model()