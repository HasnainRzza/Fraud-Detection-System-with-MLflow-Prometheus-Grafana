from sklearn.model_selection import train_test_split
from src.imbalance.class_weights import compute_class_weight
from src.imbalance.smote import apply_smote
from src.imbalance.undersampling import apply_undersampling

def split_data(train, strategy):
    X = train.drop(['isFraud', 'TransactionID'], axis=1)
    y = train['isFraud']

    X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)

    if strategy == 'cw':
        weights = compute_class_weight(y_train)
        return X_train, X_val, y_train, y_val, weights
    elif strategy == 'sm':
        X_train, y_train = apply_smote(X_train, y_train)
        return X_train, X_val, y_train, y_val
    elif strategy == 'us':
        X_train, y_train = apply_undersampling(X_train, y_train)
        return X_train, X_val, y_train, y_val
    else:   
        raise ValueError("Invalid strategy. Choose from 'cw', 'sm', or 'us'.")

