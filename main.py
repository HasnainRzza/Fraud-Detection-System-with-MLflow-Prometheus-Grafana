from src.ingestion.ingest import start, reduce_mem, load_env
from src.preprocessing.missing import handle_missing_values
from src.preprocessing.encoding import encode
from src.feature_engineering.features import feature_engineering
from src.preprocessing.save import save_data
from src.validation.validate import processed_data_exists
from src.train.train import start_training
from src.evaluation.evaluate import evaluate
import warnings

import mlflow

warnings.filterwarnings("ignore")
warnings.simplefilter(action='ignore', category=[FutureWarning, UserWarning, RuntimeWarning, DeprecationWarning])

if __name__ == "__main__":

    strategy = ['cw', 'sm', 'us'][1]
    model = ['lgmb', 'xbg', 'cel', 'hrf'][3]

    # ================================
    # MLflow Setup (UPDATED)
    # ================================
    mlflow.set_tracking_uri("http://127.0.0.1:5000")
    mlflow.set_experiment("fraud_detection_pipeline-v1")

    with mlflow.start_run():

        mlflow.log_param("strategy", strategy)
        mlflow.log_param("model", model)

        if processed_data_exists():
            mlflow.set_tag("data_status", "processed_data_exists")

            if strategy == 'cw' and model == 'cel':
                mlflow.set_tag("training_mode", "dual_model_cost_sensitive")

                trained_model, trained_model_cel, X_val, y_val = start_training(strategy, model)

                print('this is for normal model')
                evaluate(strategy, trained_model, X_val, y_val)

                print('this is for cost sensitive model')
                evaluate(strategy, trained_model_cel, X_val, y_val)

            else:
                trained_model, X_val, y_val = start_training(strategy, model)
                evaluate(strategy, trained_model, X_val, y_val)

        else:

            mlflow.set_tag("data_status", "raw_pipeline_execution")

            train, test = start()
            mlflow.set_tag("stage_ingestion", "completed")

            train, test = handle_missing_values(train, test)
            mlflow.set_tag("stage_missing_values", "completed")

            train, test = feature_engineering(train, test)
            train = reduce_mem(train)
            test = reduce_mem(test)
            mlflow.set_tag("stage_feature_engineering", "completed")

            train, test = encode(
                train,
                test,
                freq_cols=['card1', 'card2', 'addr1'],
                target_col='isFraud',
                te_cols=['card1']
            )

            train = reduce_mem(train)
            test = reduce_mem(test)
            mlflow.set_tag("stage_encoding", "completed")

            save_data(train, test)
            mlflow.set_tag("stage_save_data", "completed")

            if strategy == 'cw' and model == 'cel':

                trained_model, trained_model_cel, X_val, y_val = start_training(strategy, model)

                evaluate(strategy, trained_model, X_val, y_val)
                evaluate(strategy, trained_model_cel, X_val, y_val)

            else:
                trained_model, X_val, y_val = start_training(strategy, model)
                evaluate(strategy, trained_model, X_val, y_val)