import argparse
from src.retraining.retrain import check_and_retrain

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Data Drift Detection and Conditional Retraining")
    parser.add_argument("--reference-data", type=str, default="data/preprocessed/processed_train.csv", help="Path to reference dataset (baseline).")
    parser.add_argument("--current-data", type=str, required=True, help="Path to current dataset to check for drift.")
    parser.add_argument("--threshold", type=float, default=0.05, help="P-value threshold for KS test.")
    parser.add_argument("--ratio", type=float, default=0.2, help="Ratio of drifted features to trigger retraining.")
    parser.add_argument("--strategy", type=str, default="cw", help="Strategy for retraining.")
    parser.add_argument("--model", type=str, default="lgmb", help="Model name to retrain.")
    
    args = parser.parse_args()
    
    print(f"=== Starting Drift Check & Retraining Workflow ===")
    
    check_and_retrain(
        reference_data_path=args.reference_data,
        current_data_path=args.current_data,
        strategy=args.strategy,
        model=args.model,
        threshold=args.threshold,
        feature_drift_ratio=args.ratio
    )
