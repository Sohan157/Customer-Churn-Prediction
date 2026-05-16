import pandas as pd

def load_data(path):
    df = pd.read_csv(path)
    return df

def preprocess_data(df):
    X = df.drop(columns=["customer_id", "churn"])
    y = df["churn"]
    return X, y
