def compute_class_weight(y_train):
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()

    scale_pos_weight = neg / pos
    return scale_pos_weight