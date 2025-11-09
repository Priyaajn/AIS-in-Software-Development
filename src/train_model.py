 from src.data_preprocessing import preprocess_data
 from src.ais_algorithm import ArtificialImmuneSystem
 import joblib
 import os
 def train_model():
 X_train, X_test, y_train, y_test = preprocess_data('data/dataset.csv')
 ais = ArtificialImmuneSystem()
 ais.fit(X_train, y_train)
 if not os.path.exists('models'):
 os.makedirs('models')
 joblib.dump(ais, 'models/ais_model.pkl')
 print("Model training completed and saved successfully!")
 if __name__ == "__main__":
 train_model()