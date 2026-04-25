import joblib
import os

MODEL_DIR = "models"

def save_model(model, filename="active_model.pkl"):
    """
    Serializes and saves the trained model to the models directory.
    """
    os.makedirs(MODEL_DIR, exist_ok=True)
    filepath = os.path.join(MODEL_DIR, filename)
    joblib.dump(model, filepath)
    print(f"Model successfully saved to {filepath}")
    return filepath

def load_model(filename="active_model.pkl"):
    """
    Loads the serialized model from disk for inference.
    """
    filepath = os.path.join(MODEL_DIR, filename)
    if os.path.exists(filepath):
        print(f"Loading model from {filepath}")
        return joblib.load(filepath)
    else:
        raise FileNotFoundError(f"No active model found at {filepath}")
