import os
from src.ingestion.ingest import load_env
from src.monitoring.prometheus_metrics import MISSING_VALUE_TREND

def processed_data_exists():
    load_env()
    train_path = os.getenv("processed_train")
    test_path = os.getenv("processed_test")

    if train_path is None or test_path is None:
        raise ValueError("Processed paths not defined in .env")

    return os.path.exists(train_path) and os.path.exists(test_path)

import pandas as pd
import logging

def validate_data(df, reference_df, max_missing_ratio=0.5):
    """
    Validates that the incoming dataframe matches the reference dataframe schema
    and does not contain excessive missing values.
    """
    logging.info("Validating new dataset structure and schema constraints.")
    
    # 1. Structural Schema Checking
    missing_cols = set(reference_df.columns) - set(df.columns)
    if missing_cols:
        raise ValueError(f"Data Validation Failed: Missing required columns {missing_cols}")
        
    # 2. Continuous Data Type Stability Checking
    numeric_cols = reference_df.select_dtypes(include=['number']).columns
    for col in numeric_cols:
        if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
            raise TypeError(f"Data Validation Failed: Column '{col}' expected numeric format but got {df[col].dtype}.")
            
    # 3. Missing Value Explosion Checking
    missing_ratio = (df.isnull().sum().sum()) / (df.shape[0] * df.shape[1])
    try:
        MISSING_VALUE_TREND.set(missing_ratio)
    except Exception as e:
        pass

    null_ratios = df.isnull().mean()
    failing_nulls = null_ratios[null_ratios > max_missing_ratio]
    if not failing_nulls.empty:
        raise ValueError(f"Data Validation Failed: Columns exceeded max missing ratio ({max_missing_ratio}): {list(failing_nulls.index)}")
        
    logging.info("Data Validation Passed successfully.")
    return True