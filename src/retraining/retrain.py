import pandas as pd
from src.monitoring.data_drift import detect_drift
from src.monitoring.alerts import send_drift_alert
from src.evaluation.evaluate import evaluate
from src.train.train import start_training
from src.validation.validate import validate_data
from src.deployment.deploy import save_model
import mlflow

def check_and_retrain(reference_data_path, current_data_path, strategy='cw', model='lgmb', threshold=0.05, feature_drift_ratio=0.2):
    """
    Checks for data drift between a reference dataset and current incoming dataset, 
    and triggers model retraining if drift is significant.
    """
    print(f"Loading reference data from {reference_data_path}...")
    ref_data = pd.read_csv(reference_data_path)
    
    print(f"Loading current data from {current_data_path}...")
    curr_data = pd.read_csv(current_data_path)
    
    print("Validating incoming dataset schema...")
    try:
        validate_data(curr_data, ref_data)
    except Exception as e:
        print(f"Validation Error: {e}")
        return False
        
    print("Checking for data drift...")
    is_drifted, drift_report = detect_drift(ref_data, curr_data, threshold, feature_drift_ratio)
    
    send_drift_alert(is_drifted, drift_report)
    
    if is_drifted:
        print("Initiating retraining pipeline...")
        mlflow.set_tracking_uri("http://127.0.0.1:5000")
        mlflow.set_experiment("fraud_detection_retraining")
        
        with mlflow.start_run(run_name="retraining_on_drift"):
            mlflow.log_param("trigger", "data_drift")
            mlflow.log_param("strategy", strategy)
            mlflow.log_param("model", model)
            
            if strategy == 'cw' and model == 'cel':
                trained_model, trained_model_cel, X_val, y_val = start_training(strategy, model)
                evaluate(strategy, trained_model, X_val, y_val)
                evaluate(strategy, trained_model_cel, X_val, y_val)
                save_model(trained_model_cel)
            else:
                trained_model, X_val, y_val = start_training(strategy, model)
                evaluate(strategy, trained_model, X_val, y_val)
                save_model(trained_model)
                
        print("Retraining completed successfully.")
        return True
        
    else:
        print("Retraining skipped as data distributions are stable.")
        return False
