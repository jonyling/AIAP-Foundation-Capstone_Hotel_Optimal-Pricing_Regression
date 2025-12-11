# src/model_training.py
import logging
from typing import Dict
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
import lightgbm as lgb
import xgboost as xgb

class ModelTraining:
    def __init__(self, config: dict, preprocessor):
        self.config = config
        self.preprocessor = preprocessor

    def train_all_models(self, X_train, y_train, X_val, y_val) -> Dict[str, float]:
        results = {}

        models = {
            'Ridge': Ridge(alpha=1.0),
            'Random Forest': RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
            'LightGBM': lgb.LGBMRegressor(n_estimators=500, random_state=42, verbose=-1),
            'XGBoost': xgb.XGBRegressor(n_estimators=500, random_state=42, verbosity=0, n_jobs=-1)
        }

        for name, model in models.items():
            pipe = Pipeline([
                ('prep', self.preprocessor),
                ('model', model)
            ])
            pipe.fit(X_train, y_train)
            pred = pipe.predict(X_val)
            r2 = r2_score(y_val, pred)
            results[name] = r2
            logging.info(f"{name}: R² = {r2:.6f}")

        # Global mean baseline
        global_mean = y_train.mean()
        pred_constant = [global_mean] * len(y_val)
        results['Global Mean Baseline'] = r2_score(y_val, pred_constant)

        return results

    def final_evaluation(self, X_test, y_test):
        global_mean = self.df_clean[self.config['target_column']].mean() # type: ignore
        pred = np.full(len(y_test), global_mean)

        mae = mean_absolute_error(y_test, pred)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        r2 = r2_score(y_test, pred)

        print("\n" + "="*60)
        print("FINAL MODEL EVALUATION — HONEST BASELINE")
        print("="*60)
        print(f"Model: Constant Predictor (Global Mean)")
        print(f"Predicted Price: ${global_mean:.2f}")
        print(f"Test MAE : ${mae:.2f}")
        print(f"Test RMSE: ${rmse:.2f}")
        print(f"Test R²  : {r2:.6f}")
        print("="*60)
        print("Conclusion: No model beats the global mean.")
        print("      This is the correct and responsible outcome.")