
import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def preprocess_data(data_path, save_path="models"):
    data = pd.read_csv(data_path)

    X = data.iloc[:, :-1]
    y = data.iloc[:, -1]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.2,
        random_state=42
    )

    os.makedirs(save_path, exist_ok=True)

    joblib.dump(
        scaler,
        os.path.join(save_path, "scaler.pkl")
    )

    return X_train, X_test, y_train, y_test
