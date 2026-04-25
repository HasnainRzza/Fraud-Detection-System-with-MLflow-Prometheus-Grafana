import pandas as pd
from scipy.stats import ks_2samp
from src.monitoring.prometheus_metrics import FEATURE_DRIFT_RATIO

def detect_drift(reference_data, current_data, threshold=0.05, feature_drift_ratio=0.2):
    """
    Detects numerical feature drift using the Kolmogorov-Smirnov test.
    
    Args:
        reference_data (pd.DataFrame): The golden baseline data used for training.
        current_data (pd.DataFrame): The incoming batch of data to check.
        threshold (float): The p-value threshold for considering a feature drifted.
        feature_drift_ratio (float): The proportion of features that must drift to return True.
        
    Returns:
        bool: True if dataset drift is detected, False otherwise.
        dict: A report dictionary of drifted features.
    """
    numeric_cols = reference_data.select_dtypes(include=['number']).columns
    common_cols = [col for col in numeric_cols if col in current_data.columns]
    
    drifted_features = []
    drift_report = {}
    
    for col in common_cols:
        # KS-test
        stat, p_value = ks_2samp(reference_data[col].dropna(), current_data[col].dropna())
        
        drifted = bool(p_value < threshold)
        
        drift_report[col] = {
            'p_value': p_value,
            'stat': stat,
            'drifted': drifted
        }
        
        if drifted:
            drifted_features.append(col)
            
    total_features = len(common_cols)
    if total_features == 0:
        return False, drift_report
        
    drift_ratio = len(drifted_features) / total_features
    # Update Prometheus Metric
    try:
        FEATURE_DRIFT_RATIO.set(drift_ratio)
    except Exception as e:
        pass
        
    dataset_drifted = drift_ratio >= feature_drift_ratio
    
    return dataset_drifted, drift_report
