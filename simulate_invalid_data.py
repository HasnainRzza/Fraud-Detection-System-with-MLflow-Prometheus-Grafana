import pandas as pd

# Load a tiny slice 
base_df = pd.read_csv("data/preprocessed/processed_test.csv", nrows=100)

# Drop a critical column to break structural schema
if 'card1' in base_df.columns:
    base_df.drop(columns=['card1'], inplace=True)

# Corrupt a numeric column to an object type to break type checking
if 'TransactionAmt' in base_df.columns:
    base_df['TransactionAmt'] = "broken_string_data"

base_df.to_csv("data/preprocessed/invalid_simulated_data.csv", index=False)

print("Simulated completely invalid data generated.")
print("Run the following command to test validation pipeline:")
print("python run_drift_check.py --reference-data data/preprocessed/processed_test.csv --current-data data/preprocessed/invalid_simulated_data.csv")
