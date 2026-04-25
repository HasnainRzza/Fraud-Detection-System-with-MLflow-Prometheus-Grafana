# from src.imbalance.strategy import split_data
# from src.train.train_lightgbm import train_lightgbm_sm, train_lightgbm_us, train_lightgbm_cw, make_numeric
# from src.train.train_xgboost import train_xgb_cw
# from src.train.hybrid import train_hybrid
# from src.train.cost_sensitive import train_cost_sensitive_lgbm

# import os
# import pandas as pd
# from src.ingestion.ingest import load_env

# def start_training(strategy, model):
#             load_env()
#             print("Processed data already exists. Skipping pipeline.")
#             train_path = os.getenv("processed_train")
#             train_path = os.path.join(train_path, 'processed_train.csv')
#             train_df = pd.read_csv(train_path)

#             if strategy == 'cw':
#                 X_train, X_val, y_train, y_val, weights = split_data(train_df, strategy=strategy)
#                 X_train = make_numeric(X_train)
#                 y_train = make_numeric(y_train)
#                 X_val = make_numeric(X_val)
#                 y_val = make_numeric(y_val)
#                 if model == 'lgmb':
#                     return train_lightgbm_cw(X_train, y_train, weights), X_val, y_val
                
#                 elif model == 'xbg':
#                     return train_xgb_cw(X_train, y_train, weights), X_val, y_val
#                 elif model == 'cel':
#                     l_normal, l_cel = train_cost_sensitive_lgbm(
#                     X_train, y_train,
#                     X_val, y_val,
#                     scale_pos_weight=10)
#                     return l_normal, l_cel, X_val, y_val
#                 elif model == 'hrf':
#                      return train_hybrid(X_train, y_train, X_val), X_val, y_val
#                 return None
            
#             elif strategy == 'sm':
#                 X_train, X_val, y_train, y_val = split_data(train_df, strategy=strategy)
#                 X_train = make_numeric(X_train)
#                 y_train = make_numeric(y_train)
#                 X_val = make_numeric(X_val)
#                 y_val = make_numeric(y_val)
#                 if model == 'lgmb':
#                     X_val=  make_numeric(X_val)
#                     y_val = make_numeric(y_val)
#                     return train_lightgbm_sm(X_train, y_train), X_val, y_val
#                 elif model == 'xbg':
#                     return None  
#                 elif model == 'cel':
#                      pass
#                 elif model == 'hrf':
#                     return train_hybrid(X_train, y_train, X_val), X_val, y_val
#                 return None
#             elif strategy == 'us':  
#                 X_train, X_val, y_train, y_val = split_data(train_df, strategy=strategy)
#                 X_train = make_numeric(X_train)
#                 y_train = make_numeric(y_train)
#                 X_val = make_numeric(X_val)
#                 y_val = make_numeric(y_val)
#                 if model == 'lgmb':
#                     return train_lightgbm_cw(X_train, y_train), X_val, y_val
#                 elif model == 'xbg':
#                     return None  
#                 elif model == 'cel':
#                      return None
#                 elif model == 'hrf':
#                     return train_hybrid(X_train, y_train, X_val), X_val, y_val
#                 return None
#             print(f"Data loaded and split using strategy: {strategy}")

from src.imbalance.strategy import split_data
from src.train.train_lightgbm import train_lightgbm_sm, train_lightgbm_us, train_lightgbm_cw, make_numeric
from src.train.train_xgboost import train_xgb_cw
from src.train.hybrid import train_hybrid
from src.train.cost_sensitive import train_cost_sensitive_lgbm

import os
import pandas as pd
from src.ingestion.ingest import load_env

import mlflow


def start_training(strategy, model):

    with mlflow.start_run(nested=True):

        load_env()

        print("Processed data already exists. Skipping pipeline.")

        train_path = os.getenv("processed_train")
        train_path = os.path.join(train_path, 'processed_train.csv')
        train_df = pd.read_csv(train_path)

        # ================================
        # MLflow Logging (dataset level)
        # ================================
        mlflow.log_param("strategy", strategy)
        mlflow.log_param("model", model)
        mlflow.log_param("dataset_rows", len(train_df))

        mlflow.set_tag("training_stage", "start_training")

        if strategy == 'cw':

            mlflow.set_tag("strategy_type", "class_weight")

            X_train, X_val, y_train, y_val, weights = split_data(train_df, strategy=strategy)

            mlflow.log_param("train_size", len(X_train))
            mlflow.log_param("val_size", len(X_val))

            X_train = make_numeric(X_train)
            y_train = make_numeric(y_train)
            X_val = make_numeric(X_val)
            y_val = make_numeric(y_val)

            if model in ['lgmb', 'lgbm']:
                mlflow.set_tag("model_type", "lightgbm_cw")
                return train_lightgbm_cw(X_train, y_train, weights), X_val, y_val

            elif model in ['xbg', 'xgb']:
                mlflow.set_tag("model_type", "xgboost_cw")
                return train_xgb_cw(X_train, y_train, weights), X_val, y_val

            elif model == 'cel':
                mlflow.set_tag("model_type", "cost_sensitive_lgbm")

                l_normal, l_cel = train_cost_sensitive_lgbm(
                    X_train, y_train,
                    X_val, y_val,
                    scale_pos_weight=10
                )

                return l_normal, l_cel, X_val, y_val

            elif model == 'hrf':
                mlflow.set_tag("model_type", "hybrid_rf")
                return train_hybrid(X_train, y_train, X_val), X_val, y_val

            return None

        elif strategy == 'sm':

            mlflow.set_tag("strategy_type", "smote")

            X_train, X_val, y_train, y_val = split_data(train_df, strategy=strategy)

            mlflow.log_param("train_size", len(X_train))
            mlflow.log_param("val_size", len(X_val))

            X_train = make_numeric(X_train)
            y_train = make_numeric(y_train)
            X_val = make_numeric(X_val)
            y_val = make_numeric(y_val)

            if model in ['lgmb', 'lgbm']:
                mlflow.set_tag("model_type", "lightgbm_sm")
                return train_lightgbm_sm(X_train, y_train), X_val, y_val

            elif model in ['xbg', 'xgb']:
                mlflow.set_tag("model_type", "xgboost_sm_not_implemented")
                return None

            elif model == 'cel':
                mlflow.set_tag("model_type", "not_supported")
                return None

            elif model == 'hrf':
                mlflow.set_tag("model_type", "hybrid_rf")
                return train_hybrid(X_train, y_train, X_val), X_val, y_val

            return None

        elif strategy == 'us':

            mlflow.set_tag("strategy_type", "undersampling")

            X_train, X_val, y_train, y_val = split_data(train_df, strategy=strategy)

            mlflow.log_param("train_size", len(X_train))
            mlflow.log_param("val_size", len(X_val))

            X_train = make_numeric(X_train)
            y_train = make_numeric(y_train)
            X_val = make_numeric(X_val)
            y_val = make_numeric(y_val)

            if model in ['lgmb', 'lgbm']:
                mlflow.set_tag("model_type", "lightgbm_us")
                return train_lightgbm_cw(X_train, y_train), X_val, y_val

            elif model in ['xbg', 'xgb']:
                mlflow.set_tag("model_type", "xgboost_us_not_implemented")
                return None

            elif model == 'cel':
                mlflow.set_tag("model_type", "not_supported")
                return None

            elif model == 'hrf':
                mlflow.set_tag("model_type", "hybrid_rf")
                return train_hybrid(X_train, y_train, X_val), X_val, y_val

            return None

        print(f"Data loaded and split using strategy: {strategy}")