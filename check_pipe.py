from src.ingestion.ingest import start, reduce_mem, load_env
from src.preprocessing.missing import handle_missing_values
from src.preprocessing.encoding import encode
from src.feature_engineering.features import feature_engineering
from src.preprocessing.save import save_data
from src.validation.validate import processed_data_exists
from src.train.train import start_training
from src.evaluation.evaluate import evaluate
import warnings

warnings.filterwarnings("ignore")
warnings.simplefilter(action='ignore', category=[FutureWarning, UserWarning, RuntimeWarning, DeprecationWarning])


if __name__ == "__main__":
        strategy = ['cw', 'sm', 'us'][0]  # Choose strategy as needed
        model = ['lgmb', 'xbg', 'cel', 'hrf'][1]  # Choose model as needed
        if processed_data_exists():
            if strategy == 'cw' and model == 'cel':
                trained_model, trained_model_cel, X_val, y_val = start_training(strategy, model)
                print('this is for normal model')
                evaluate(strategy, trained_model, X_val, y_val)
                print('this is for cost sensitive model')
                evaluate(strategy, trained_model_cel, X_val, y_val)
            trained_model, X_val, y_val = start_training(strategy, model)
            evaluate(strategy,trained_model,X_val, y_val)
        else:
            # ================================
            # Step 1: Ingest data
            # ================================
            train, test = start()

            
            # ================================
            # Step 2: Missing values
            # ================================
            train, test = handle_missing_values(train, test)
            print("Missing values handled.")

       

            # ================================
            # Step 3: Feature engineering
            # ================================
            train, test = feature_engineering(train, test)

            train = reduce_mem(train)
            test = reduce_mem(test)

            print("Feature engineering completed.")

           

            # ================================
            # Step 4: Encoding
            # ================================
            train, test = encode(
                train,
                test,
                freq_cols=['card1', 'card2', 'addr1'],
                target_col='isFraud',
                te_cols=['card1']
            )

            train = reduce_mem(train)
            test = reduce_mem(test)

            print("Encoding completed.")

          

            # ================================
            # Step 5: Save data
            # ================================
            save_data(train, test)


            

            print("Pipeline completed successfully")

            if strategy == 'cw' and model == 'cel':
                trained_model, trained_model_cel, X_val, y_val = start_training(strategy, model)
                print('this is for normal model')
                evaluate(strategy, trained_model, X_val, y_val)
                print('this is for cost sensitive model')
                evaluate(strategy, trained_model_cel, X_val, y_val)
            trained_model, X_val, y_val = start_training(strategy, model)
            evaluate(strategy,trained_model,X_val, y_val)