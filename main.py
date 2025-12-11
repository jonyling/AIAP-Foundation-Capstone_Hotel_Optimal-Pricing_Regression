# main.py
import yaml
import pandas as pd
from src.data_preparation import DataPreparation
from src.model_training import ModelTraining

def main():
    with open("./src/config.yaml", "r") as f:
        config = yaml.safe_load(f)

    df = pd.read_csv(config['file_path'])
    print(f"Loaded dataset: {df.shape[0]:,} rows, {df.shape[1]} columns")

    # Data prep
    prep = DataPreparation(config, df)
    df_clean = prep.clean_and_engineer() # type: ignore
    prep.create_preprocessor() # type: ignore
    X_train, X_val, X_test, y_train, y_val, y_test = prep.split_data() # type: ignore

    # Training
    trainer = ModelTraining(config, prep.preprocessor) # type: ignore
    results = trainer.train_all_models(X_train, y_train, X_val, y_val) # type: ignore

    print("\nValidation R² Scores:")
    for name, r2 in results.items():
        print(f"  {name:25}: {r2:.6f}")

    # Final honest evaluation
    trainer.df_clean = df_clean  # type: ignore # pass for global mean
    trainer.final_evaluation(X_test, y_test) # type: ignore

if __name__ == "__main__":
    main()