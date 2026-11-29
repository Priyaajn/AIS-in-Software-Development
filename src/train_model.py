
import os
import joblib

from src.data_preprocessing import preprocess_data
from src.ais_algorithm import ArtificialImmuneSystem


def train_model():
    X_train, X_test, y_train, y_test = preprocess_data(
        "data/dataset.csv"
    )

    ais = ArtificialImmuneSystem()
    ais.fit(X_train, y_train)

    os.makedirs("models", exist_ok=True)

    joblib.dump(ais, "models/ais_model.pkl")

    print("Model training completed successfully!")
    print("AIS model saved: models/ais_model.pkl")
    print("Scaler saved: models/scaler.pkl")


if __name__ == "__main__":
    train_model()
