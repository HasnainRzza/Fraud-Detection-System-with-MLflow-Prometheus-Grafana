from imblearn.under_sampling import RandomUnderSampler

def apply_undersampling(X_train, y_train, random_state=42):
    us = RandomUnderSampler(random_state=random_state)
    X_us, y_us = us.fit_resample(X_train, y_train)
    return X_us, y_us