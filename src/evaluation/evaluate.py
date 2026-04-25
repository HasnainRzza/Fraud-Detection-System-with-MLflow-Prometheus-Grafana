# from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

# def evaluate(name, model, X_val, y_val):
#     pred = model.predict(X_val)
#     prob = model.predict_proba(X_val)[:,1]

#     print("\n", name)
#     print("Precision:", precision_score(y_val, pred))
#     print("Recall:", recall_score(y_val, pred))
#     print("F1:", f1_score(y_val, pred))
#     print("AUC:", roc_auc_score(y_val, prob))
#     print("Confusion Matrix:\n", confusion_matrix(y_val, pred))

from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
import mlflow
from src.monitoring.prometheus_metrics import FRAUD_RECALL, FRAUD_PRECISION, FALSE_POSITIVE_RATE

def evaluate(name, model, X_val, y_val):

    pred = model.predict(X_val)
    prob = model.predict_proba(X_val)[:, 1]

    precision = precision_score(y_val, pred)
    recall = recall_score(y_val, pred)
    f1 = f1_score(y_val, pred)
    auc = roc_auc_score(y_val, prob)
    cm = confusion_matrix(y_val, pred)

    print("\n", name)
    print("Precision:", precision)
    print("Recall:", recall)
    print("F1:", f1)
    print("AUC:", auc)
    print("Confusion Matrix:\n", cm)

    # ================================
    # MLflow Logging
    # ================================
    try:
        mlflow.log_metric(f"{name}_precision", precision)
        mlflow.log_metric(f"{name}_recall", recall)
        mlflow.log_metric(f"{name}_f1", f1)
        mlflow.log_metric(f"{name}_auc", auc)

        # optional: confusion matrix breakdown
        mlflow.log_metric(f"{name}_tn", cm[0][0])
        mlflow.log_metric(f"{name}_fp", cm[0][1])
        mlflow.log_metric(f"{name}_fn", cm[1][0])
        mlflow.log_metric(f"{name}_tp", cm[1][1])

    except Exception as e:
        print("MLflow logging skipped:", e)
        
    # ================================
    # Prometheus Telemetry Export
    # ================================
    try:
        FRAUD_PRECISION.labels(strategy=name, model='active').set(precision)
        FRAUD_RECALL.labels(strategy=name, model='active').set(recall)
        
        if cm[0][0] + cm[0][1] > 0:
            fpr = cm[0][1] / (cm[0][0] + cm[0][1])
            FALSE_POSITIVE_RATE.labels(strategy=name, model='active').set(fpr)
    except Exception as e:
        print("Prometheus metric update failed:", e)