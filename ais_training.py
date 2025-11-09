# ais_training.py
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# -------------------------------
# 1. Load Dataset
# -------------------------------
# Make sure you have 'malware_dataset.csv' in the same folder
data = pd.read_csv("malware_dataset.csv")

# Assuming last column is 'label'
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# -------------------------------
# 2. Split Dataset
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -------------------------------
# 3. Scale Data
# -------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -------------------------------
# 4. Train Model
# -------------------------------
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train_scaled, y_train)

# -------------------------------
# 5. Evaluate Model
# -------------------------------
y_pred = model.predict(X_test_scaled)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# -------------------------------
# 6. Save Model and Scaler
# -------------------------------
with open("ais_model.pkl", "wb") as f:
    pickle.dump(model, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("\n✅ Model and Scaler saved successfully as 'ais_model.pkl' and 'scaler.pkl'")
