from lightgbm import LGBMClassifier

def train_cost_sensitive_lgbm(X_train, y_train, X_val, y_val, scale_pos_weight=10, evaluate_fn=None):
    
    # ----------------------------
    # 1. Normal model
    # ----------------------------
    lgb_normal = LGBMClassifier(random_state=42)
    lgb_normal.fit(X_train, y_train)

    # ----------------------------
    # 2. Cost-sensitive model
    # (higher penalty for FN → scale_pos_weight)
    # ----------------------------
    lgb_cost = LGBMClassifier(
        scale_pos_weight=scale_pos_weight,
        random_state=42
    )
    lgb_cost.fit(X_train, y_train)


    return lgb_normal, lgb_cost