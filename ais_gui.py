import tkinter as tk
from tkinter import messagebox
import pickle
import numpy as np

# Load model and scaler
with open("ais_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

# Define feature names
features = [
    "File_Size_KB", "Num_APICalls", "CPU_Usage", "Memory_Usage",
    "Network_Activity", "Permission_Count", "System_Calls",
    "Encryption_Level", "Port_Access", "Registry_Changes", "File_Modifications"
]

# Create GUI
root = tk.Tk()
root.title("AIS Malware Detection System")
root.geometry("420x520")
root.config(bg="#E3F2FD")

tk.Label(root, text="🔒 AIS Malware Detection System", font=("Arial", 16, "bold"), bg="#E3F2FD").pack(pady=10)

entries = {}

# Input fields
for f in features:
    frame = tk.Frame(root, bg="#E3F2FD")
    frame.pack(pady=4)
    tk.Label(frame, text=f"{f}:", width=20, anchor="w", bg="#E3F2FD").pack(side="left")
    entry = tk.Entry(frame, width=20)
    entry.pack(side="right")
    entries[f] = entry

def predict():
    try:
        vals = [float(entries[f].get()) for f in features]
        X = np.array(vals).reshape(1, -1)
        X_scaled = scaler.transform(X)
        pred = model.predict(X_scaled)[0]
        result = "⚠️ Malware Detected (Type 1)" if pred == 1 else "✅ Safe File (Type 0)"
        messagebox.showinfo("Prediction Result", result)
    except ValueError:
        messagebox.showerror("Error", "Please enter valid numeric values!")

tk.Button(root, text="Predict", command=predict, font=("Arial", 12, "bold"), bg="#1976D2", fg="white", width=15).pack(pady=20)

root.mainloop()
