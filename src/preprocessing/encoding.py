from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
import pandas as pd
import numpy as np

def encode(train, test, freq_cols, target_col, te_cols):

    train = train.copy()
    test = test.copy()

    # ================================
    # 1. FREQUENCY ENCODING
    # ================================
    for col in freq_cols:
        freq = pd.concat([train[col], test[col]]).value_counts()

        train[col + '_fq'] = train[col].map(freq).fillna(0)
        test[col + '_fq'] = test[col].map(freq).fillna(0)

    # ================================
    # 2. TARGET ENCODING (SAFE FIX)
    # ================================
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    for col in te_cols:

        train[col + '_te'] = np.nan

        for tr_idx, val_idx in kf.split(train):

            mean_map = train.iloc[tr_idx].groupby(col)[target_col].mean()

            train.loc[train.index[val_idx], col + '_te'] = \
                train.loc[train.index[val_idx], col].map(mean_map)

        global_mean = train[target_col].mean()
        train[col + '_te'] = train[col + '_te'].fillna(global_mean)

        # test mapping
        full_map = train.groupby(col)[target_col].mean()

        test[col + '_te'] = test[col].map(full_map)
        test[col + '_te'] = test[col + '_te'].fillna(global_mean)

    # ================================
    # 3. LABEL ENCODING
    # ================================
    for col in train.columns:

        if train[col].dtype == 'object' and col in test.columns:

            le = LabelEncoder()

            all_vals = pd.concat([train[col], test[col]]).astype(str)
            le.fit(all_vals)

            train[col] = le.transform(train[col].astype(str))
            test[col] = le.transform(test[col].astype(str))

    return train, test