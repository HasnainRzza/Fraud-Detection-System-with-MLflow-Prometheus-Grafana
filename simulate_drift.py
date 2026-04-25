import pandas as pd
import numpy as np

# Load a small slice of test data to avoid memory issues
base_df = pd.read_csv("data/preprocessed/processed_test.csv", nrows=5000)

numeric_cols = base_df.select_dtypes(include=['number']).columns

# Induce drift by shifting the mean by a significant margin on 30% of features
np.random.seed(42)
cols_to_drift = np.random.choice(numeric_cols, size=int(len(numeric_cols) * 0.3), replace=False)

for col in cols_to_drift:
    mean_val = base_df[col].mean()
    std_val = base_df[col].std()
    
    # Push the distribution way off
    base_df[col] += np.random.normal(loc=mean_val * 2, scale=std_val * 2, size=len(base_df))

base_df.to_csv("data/preprocessed/simulated_drifted_data.csv", index=False)

print(f"Simulated drifted dataset created with {len(cols_to_drift)} features manipulated.")
print("Run the following command to test:")
print("python run_drift_check.py --reference-data data/preprocessed/processed_test.csv --current-data data/preprocessed/simulated_drifted_data.csv --threshold 0.05 --ratio 0.2")
