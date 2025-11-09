from flask import Flask, render_template, request, redirect, url_for, flash
import os
import numpy as np
import pandas as pd
import joblib

from src.predict import load_model_and_scaler  # re-use loading function

app = Flask(__name__)
app.secret_key = "change_this_secret_for_prod"

BASE_DIR = os.path.dirname(os.path.dirname(__file__))
MODELS_DIR = os.path.join(BASE_DIR, 'models')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Accept uploaded CSV with first row = features OR individual form inputs f0..fn
    file = request.files.get('file')
    try:
        model, scaler = load_model_and_scaler()
    except Exception as e:
        flash("Model not found. Please train model first: run src/train_model.py", "error")
        return redirect(url_for('index'))

    if file and file.filename != "":
        # Read CSV and take the first row of numeric features
        df = pd.read_csv(file)
        if df.shape[1] < 1:
            flash("Uploaded CSV looks empty or not in expected format.", "error")
            return redirect(url_for('index'))
        row = df.iloc[0].values
        # Ensure row is numeric
        try:
            row = row.astype(float)
        except:
            flash("Uploaded CSV has non-numeric values.", "error")
            return redirect(url_for('index'))
    else:
        # read form fields f0, f1, f2, ... until missing
        features = []
        i = 0
        while True:
            key = f'f{i}'
            if key in request.form and request.form[key].strip() != "":
                try:
                    features.append(float(request.form[key].strip()))
                except ValueError:
                    flash(f"Please enter numeric value for feature {i}.", "error")
                    return redirect(url_for('index'))
                i += 1
            else:
                break
        if len(features) == 0:
            flash("Please upload a CSV or fill at least one feature field.", "error")
            return redirect(url_for('index'))
        row = np.array(features)

    # scale & predict
    try:
        row_scaled = scaler.transform(row.reshape(1, -1))
    except Exception as e:
        flash("Feature count mismatch (model expects different number of features).", "error")
        return redirect(url_for('index'))

    pred = model.predict(row_scaled)[0]
    label = 'Malware' if int(pred) == 1 else 'Benign'
    return render_template('result.html', label=label, raw=row.tolist())

@app.route('/health')
def health():
    return {"status": "ok"}

if __name__ == '__main__':
    # Use 0.0.0.0 if you want to access from other machines on LAN
    app.run(debug=True)
