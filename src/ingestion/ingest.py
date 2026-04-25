import os
from dotenv import load_dotenv
import pandas as pd
import numpy as np
import gc


def load_env():
    """
    Load .env from project root (outside src folder)
    """
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(current_dir, "../../"))
    env_path = os.path.join(project_root, ".env")

    load_dotenv(env_path)
    
    # Dynamically inject absolute paths securing executions from any directory/computer
    path_keys = ["train_identity", "test_identity", "train_transaction", "test_transaction", "processed_train", "processed_test"]
    for key in path_keys:
        val = os.getenv(key)
        if val and not os.path.isabs(val):
            os.environ[key] = os.path.join(project_root, val)

def reduce_mem(df):
    for col in df.columns:
        if df[col].dtype != object:
            c_min, c_max = df[col].min(), df[col].max()

            if np.issubdtype(df[col].dtype, np.integer):
                for t in [np.int8, np.int16, np.int32]:
                    if c_min >= np.iinfo(t).min and c_max <= np.iinfo(t).max:
                        df[col] = df[col].astype(t)
                        break
            else:
                df[col] = df[col].astype(np.float32)
    return df



def ingest_data(file_path):
    try:
        data = pd.read_csv(file_path)
        print(f"Loaded: {file_path} | Shape: {data.shape}")
        return data
    except Exception as e:
        print(f" Error ingesting {file_path}: {e}")
        return None


def start():

    load_env()

    train_identity = os.getenv("train_identity")
    test_identity = os.getenv("test_identity")
    train_transaction = os.getenv("train_transaction")
    test_transaction = os.getenv("test_transaction")

    paths = {
        "train_identity": train_identity,
        "test_identity": test_identity,
        "train_transaction": train_transaction,
        "test_transaction": test_transaction
    }

    # Better validation
    for name, path in paths.items():
        if path is None:
            raise ValueError(f"Missing env variable for {name}")
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found: {path}")

    # Load datasets
    train_id_df = ingest_data(train_identity)
    test_id_df = ingest_data(test_identity)
    train_trans_df = ingest_data(train_transaction)
    test_trans_df = ingest_data(test_transaction)

    # Safety check before merge
    if any(df is None for df in [train_id_df, test_id_df, train_trans_df, test_trans_df]):
        raise ValueError("One or more datasets failed to load.")

    # Merge
    train_df = pd.merge(train_trans_df, train_id_df, on="TransactionID", how="left")
    test_df = pd.merge(test_trans_df, test_id_df, on="TransactionID", how="left")

    del train_id_df, test_id_df, train_trans_df, test_trans_df
    gc.collect()

    train_df = reduce_mem(train_df)
    test_df = reduce_mem(test_df)

    print(f"Final Train Shape: {train_df.shape} | Final Test Shape: {test_df.shape}")
    
    return train_df, test_df