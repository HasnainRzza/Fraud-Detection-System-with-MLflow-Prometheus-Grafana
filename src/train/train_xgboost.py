
def train_xgb_cw(X_train, y_train, weights):
    from xgboost import XGBClassifier
    xgb_cw = XGBClassifier(scale_pos_weight=weights, eval_metric='auc')
    return xgb_cw.fit(X_train, y_train)