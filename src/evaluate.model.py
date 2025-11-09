 import joblib
 from sklearn.metrics import accuracy_score, precision_score, recall_score,
 confusion_matrix, classification_report
 import pandas as pd
 import seaborn as sns
 import matplotlib.pyplot as plt
 def evaluate():
 model = joblib.load('models/ais_model.pkl')
 scaler = joblib.load('models/scaler.pkl')
 data = pd.read_csv('data/dataset.csv')
 X = scaler.transform(data.iloc[:, :-1])
 y = data.iloc[:,-1]
 preds = model.predict(X)
 3
acc = accuracy_score(y, preds)
 prec = precision_score(y, preds, average='macro')
 rec = recall_score(y, preds, average='macro')
 print(f"Accuracy: {acc:.2f}\nPrecision: {prec:.2f}\nRecall: {rec:.2f}")
 cm = confusion_matrix(y, preds)
 sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
 plt.title('Confusion Matrix')
 plt.savefig('results/confusion_matrix.png')
 with open('results/report.txt', 'w') as f:
 f.write(classification_report(y, preds))
 if __name__ == "__main__":
 evaluate()