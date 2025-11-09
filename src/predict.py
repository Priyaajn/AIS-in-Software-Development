import os
import joblib
import numpy as np

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models')

def load_model_and_scaler():
    model_path = os.path.join(MODELS_DIR, 'ais_model.pkl')
    scaler_path = os.path.join(MODELS_DIR, 'scaler.pkl')
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        raise FileNotFoundError("Model or scaler not found. Please run training first.")
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler

def predict_sample(sample):
    """
    sample: list or 1D-array of numeric features (unscaled)
    Returns: prediction label or exception
    """
    model, scaler = load_model_and_scaler()
    x = np.array(sample).reshape(1, -1)
    x_scaled = scaler.transform(x)
    preds = model.predict(x_scaled)
    # if model has int labels (0/1) return that, else pass through
    return int(preds[0])

if __name__ == "__main__":
    # quick local test (only if dataset has 5 features)
    sample = [0.0, 0.1, -0.2, 0.3, 0.0]
    label = predict_sample(sample)
    print("Predicted label (1=malware,0=benign):", label)
