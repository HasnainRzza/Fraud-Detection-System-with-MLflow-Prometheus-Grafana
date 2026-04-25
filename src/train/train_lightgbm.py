from lightgbm import LGBMClassifier


import pandas as pd

def make_numeric(data):
    
    # ------------------------
    # CASE 1: DataFrame
    # ------------------------
    if isinstance(data, pd.DataFrame):
        data = data.copy()
        for col in data.columns:
            if data[col].dtype == 'object':
                data[col] = data[col].astype('category').cat.codes
        return data

    # ------------------------
    # CASE 2: Series (y_train)
    # ------------------------
    elif isinstance(data, pd.Series):
        return data.astype('category').cat.codes

    else:
        raise ValueError("Input must be DataFrame or Series")

def train_lightgbm_sm(X_sm, y_sm, weights=None):
    lgb_sm = LGBMClassifier()
    return lgb_sm.fit(X_sm, y_sm)

def train_lightgbm_us(X_us, y_us, weights=None):
    lgb_us = LGBMClassifier()
    return lgb_us.fit(X_us, y_us)

def train_lightgbm_cw(X_train, y_train, weights):
    lgb_cw = LGBMClassifier()
    return lgb_cw.fit(X_train, y_train)
