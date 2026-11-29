# 🧠 AIS Malware Detection System

This project implements an **Artificial Immune System (AIS)** based malware detection framework using the **Negative Selection Algorithm (NSA)**.

## 📂 Project Structure
- `data/` → contains training and test datasets  
- `src/` → preprocessing, AIS algorithm, training, and prediction logic  
- `models/` → trained model and scaler files  
- `app/` → Flask web application  
- `results/` → confusion matrix and performance report  
- `utils/` → helper and visualization utilities  

## ⚙️ How to Run
```bash
python -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
python data/generate_sample_dataset.py
python src/train_model.py
python src/evaluate_model.py
python app/app.py
```  
Project Link: https://ais-in-softwaredevelopment.onrender.com
