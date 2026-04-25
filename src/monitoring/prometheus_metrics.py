from prometheus_client import Gauge, Histogram

# ==========================================
# B. Model-Level Metrics
# ==========================================
FRAUD_RECALL = Gauge("model_fraud_recall", "Current fraud recall rate", ["strategy", "model"])
FALSE_POSITIVE_RATE = Gauge("model_false_positive_rate", "Current false positive rate", ["strategy", "model"])
FRAUD_PRECISION = Gauge("model_fraud_precision", "Current precision of the model", ["strategy", "model"])

# Confidence histogram to track prediction distributions
PREDICTION_CONFIDENCE = Histogram(
    "model_prediction_confidence", 
    "Distribution of prediction probabilities", 
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
)

# ==========================================
# C. Data-Level Metrics
# ==========================================
FEATURE_DRIFT_RATIO = Gauge("data_feature_drift_ratio", "Percentage of features experiencing statistical drift")
MISSING_VALUE_TREND = Gauge("data_missing_value_ratio", "Percentage of missing values across recent batches")
