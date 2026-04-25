from imblearn.over_sampling import SMOTE

def apply_smote(X_train, y_train, random_state=42):
    # convert everything to numeric (safe fix)
    X_train = X_train.copy()

    for col in X_train.columns:
        if X_train[col].dtype == "object":
            X_train[col] = X_train[col].astype("category").cat.codes

    sm = SMOTE(random_state=42)
    X_sm, y_sm = sm.fit_resample(X_train, y_train)

    return X_sm, y_sm