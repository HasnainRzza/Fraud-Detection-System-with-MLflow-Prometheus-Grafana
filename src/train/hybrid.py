from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectFromModel

def train_hybrid(X_train, y_train, X_val):
    
    # -------------------------
    # 1. Base RF for feature selection
    # -------------------------
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)

    selector = SelectFromModel(rf, prefit=True)

    X_train_sel = selector.transform(X_train)
    X_val_sel = selector.transform(X_val)

    # -------------------------
    # 2. Final RF on selected features
    # -------------------------
    rf_final = RandomForestClassifier(n_estimators=200, random_state=42)
    rf_final.fit(X_train_sel, y_train)

    # -------------------------
    # 3. Return EVERYTHING important
    # -------------------------
    return rf_final, selector, X_val_sel