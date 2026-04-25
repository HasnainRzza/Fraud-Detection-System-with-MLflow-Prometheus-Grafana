from src.ingestion.ingest import load_env
import os

def save_data(train, test):
    load_env()
    
    train_path = os.getenv("processed_train")
    test_path = os.getenv("processed_test")

    if train_path is None or test_path is None:
        raise ValueError("Missing environment variable for save paths.")

    train.to_csv(os.path.join(train_path, 'processed_train.csv'), index=False)
    test.to_csv(os.path.join(test_path, 'processed_test.csv'), index=False)

    print("Data saved successfully ")