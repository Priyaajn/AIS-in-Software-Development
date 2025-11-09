# ais_predict.py
import pickle
import numpy as np

# -------------------------------
# 1. Load Model and Scaler
# -------------------------------
with open("ais_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# -------------------------------
# 2. Example New Input (replace with your values)
# -------------------------------
# Example: 11 input features (as per dataset)
new_data = np.array([[1500, 1100, 65, 2300, 0.6, 1, 0, 1, 1, 0, 1]])

# Scale input
new_data_scaled = scaler.transform(new_data)

# -------------------------------
# 3. Predict
# -------------------------------
prediction = model.predict(new_data_scaled) 
print("Predicted Malware Type:", prediction[0])
