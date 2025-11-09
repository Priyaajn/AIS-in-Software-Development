# Run training then evaluation. This is convenience wrapper.
from src.train_model import train_model
from src.evaluate_model import evaluate

if __name__ == "__main__":
    print("Training model...")
    train_model()
    print("Evaluating model...")
    evaluate()
    print("All done. To run the web app: python app/app.py")
