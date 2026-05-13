"""Model training utilities for the capstone hybrid pricing model."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor, CatBoostError, Pool
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.data_preparation import PreparedData


@dataclass
class EvaluationResult:
    model: str
    mae: float
    mse: float
    rmse: float
    r2: float
    mape: float
    revpar_mape: float | None = None


class ModelTraining:
    """Train the notebook baselines plus the final CatBoost/quantile hybrid."""

    def __init__(self, config: dict[str, Any], data: PreparedData):
        self.config = config
        self.data = data
        self.random_state = config["random_state"]
        self.use_gpu = bool(config.get("use_gpu", False))
        self.cat_model: CatBoostRegressor | None = None
        self.quantile_models: dict[float, Pipeline] = {}

    def train_baselines(self) -> list[EvaluationResult]:
        models = {
            "Linear Regression": LinearRegression(),
            "Ridge": Ridge(alpha=1.0),
            "Lasso": Lasso(alpha=0.1, max_iter=10_000),
            "Random Forest": RandomForestRegressor(
                n_estimators=100,
                random_state=self.random_state,
                n_jobs=-1,
            ),
            "LightGBM": self._lightgbm_regressor(),
            "XGBoost": self._xgboost_regressor(),
        }

        results: list[EvaluationResult] = []
        for name, estimator in models.items():
            pipeline = Pipeline(
                [
                    ("preprocessor", self._sklearn_preprocessor(ordinal=True)),
                    ("regressor", estimator),
                ]
            )
            try:
                pipeline.fit(self.data.X_train, self.data.y_train)
            except Exception:
                if name not in {"LightGBM", "XGBoost"} or not self.use_gpu:
                    raise
                pipeline = self._retry_cpu_pipeline(name, estimator, ordinal=True)
                pipeline.fit(self.data.X_train, self.data.y_train)

            predictions = pipeline.predict(self.data.X_val)
            results.append(self.evaluate(name, self.data.y_val, predictions, self.data.X_val))

        return results

    def train_catboost(self) -> tuple[CatBoostRegressor, EvaluationResult, np.ndarray]:
        X_train = self._catboost_frame(self.data.X_train)
        X_val = self._catboost_frame(self.data.X_val)
        cat_indices = [X_train.columns.get_loc(col) for col in self.data.categorical_features]

        params = dict(self.config["catboost_params"])
        params.update(
            random_seed=self.random_state,
            loss_function="RMSE",
            verbose=self.config.get("catboost_verbose", 100),
            allow_writing_files=False,
        )
        if self.use_gpu:
            params.update(task_type="GPU", devices=str(self.config.get("gpu_device", 0)))

        model = CatBoostRegressor(**params)
        try:
            model.fit(
                Pool(X_train, self.data.y_train, cat_features=cat_indices),
                eval_set=Pool(X_val, self.data.y_val, cat_features=cat_indices),
                early_stopping_rounds=self.config.get("early_stopping_rounds", 50),
            )
        except CatBoostError:
            if not self.use_gpu:
                raise
            params.pop("task_type", None)
            params.pop("devices", None)
            model = CatBoostRegressor(**params)
            model.fit(
                Pool(X_train, self.data.y_train, cat_features=cat_indices),
                eval_set=Pool(X_val, self.data.y_val, cat_features=cat_indices),
                early_stopping_rounds=self.config.get("early_stopping_rounds", 50),
            )

        predictions = model.predict(X_val)
        result = self.evaluate("CatBoost", self.data.y_val, predictions, self.data.X_val)
        self.cat_model = model
        return model, result, predictions

    def train_quantile_lightgbm(self) -> tuple[dict[float, Pipeline], dict[float, np.ndarray], list[EvaluationResult]]:
        models: dict[float, Pipeline] = {}
        predictions: dict[float, np.ndarray] = {}
        results: list[EvaluationResult] = []

        for quantile in self.config["quantiles"]:
            pipeline = self._quantile_pipeline(quantile, use_gpu=self.use_gpu)
            try:
                pipeline.fit(self.data.X_train, self.data.y_train)
            except Exception:
                if not self.use_gpu:
                    raise
                pipeline = self._quantile_pipeline(quantile, use_gpu=False)
                pipeline.fit(self.data.X_train, self.data.y_train)

            pred = pipeline.predict(self.data.X_val)
            models[quantile] = pipeline
            predictions[quantile] = pred
            results.append(self.evaluate(f"LightGBM Quantile {quantile:.1f}", self.data.y_val, pred, self.data.X_val))

        self.quantile_models = models
        return models, predictions, results

    def build_hybrid_predictions(
        self,
        catboost_predictions: np.ndarray,
        quantile_predictions: dict[float, np.ndarray],
    ) -> pd.DataFrame:
        results = pd.DataFrame(
            {
                "Actual": self.data.y_val.to_numpy(),
                "CatBoost_Pred": catboost_predictions,
                "Lower_Bound_10%": quantile_predictions[0.1],
                "Median_50%": quantile_predictions[0.5],
                "Upper_Bound_90%": quantile_predictions[0.9],
            },
            index=self.data.y_val.index,
        )
        results["Price_Range"] = results["Upper_Bound_90%"] - results["Lower_Bound_10%"]
        results["CatBoost_vs_Median_Diff"] = results["CatBoost_Pred"] - results["Median_50%"]
        return results

    def evaluate(self, name: str, y_true: pd.Series, predictions: np.ndarray, X_eval: pd.DataFrame) -> EvaluationResult:
        mae = mean_absolute_error(y_true, predictions)
        mse = mean_squared_error(y_true, predictions)
        rmse = float(np.sqrt(mse))
        r2 = r2_score(y_true, predictions)
        mape = self._mape(y_true, predictions)
        revpar_mape = None
        if "Occupancy_Rate" in X_eval.columns:
            revpar_actual = y_true.to_numpy() * X_eval["Occupancy_Rate"].to_numpy()
            revpar_pred = predictions * X_eval["Occupancy_Rate"].to_numpy()
            revpar_mape = self._mape(revpar_actual, revpar_pred)
        return EvaluationResult(name, mae, mse, rmse, r2, mape, revpar_mape)

    def _sklearn_preprocessor(self, ordinal: bool = False) -> ColumnTransformer:
        if not ordinal:
            return ColumnTransformer(
                [
                    (
                        "cat",
                        OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                        self.data.categorical_features,
                    ),
                    ("num", StandardScaler(), self.data.numerical_features),
                ],
                remainder="drop",
            )

        ordinal_features = ["Stock_Levels", "Product_Category", "Room_Type", "Is_Weekend", "Is_Holiday"]
        ordinal_features = [col for col in ordinal_features if col in self.data.categorical_features]
        nominal_features = [col for col in self.data.categorical_features if col not in ordinal_features]
        orders = {
            "Stock_Levels": ["Low", "Medium", "High"],
            "Product_Category": ["Basic", "Luxury"],
            "Room_Type": ["Standard", "Deluxe", "Suite"],
            "Is_Weekend": ["0", "1"],
            "Is_Holiday": ["0", "1"],
        }
        ordinal_orders = [orders[col] for col in ordinal_features]

        return ColumnTransformer(
            [
                ("num", StandardScaler(), self.data.numerical_features),
                ("nom", OneHotEncoder(handle_unknown="ignore"), nominal_features),
                (
                    "ord",
                    OrdinalEncoder(categories=ordinal_orders, handle_unknown="use_encoded_value", unknown_value=-1),
                    ordinal_features,
                ),
            ],
            remainder="drop",
            n_jobs=-1,
        )

    def _lightgbm_regressor(self) -> lgb.LGBMRegressor:
        params = dict(self.config["lightgbm_params"])
        params.update(random_state=self.random_state, verbose=-1)
        if self.use_gpu:
            params.update(device="gpu", gpu_platform_id=0, gpu_device_id=int(self.config.get("gpu_device", 0)))
        return lgb.LGBMRegressor(**params)

    def _xgboost_regressor(self) -> xgb.XGBRegressor:
        params = dict(self.config["xgboost_params"])
        params.update(random_state=self.random_state)
        if self.use_gpu:
            params.update(device="cuda", tree_method="hist")
        else:
            params.update(device="cpu", tree_method="hist")
        return xgb.XGBRegressor(**params)

    def _quantile_pipeline(self, quantile: float, use_gpu: bool) -> Pipeline:
        params = dict(self.config["quantile_lightgbm_params"])
        params.update(
            objective="quantile",
            alpha=quantile,
            random_state=self.random_state,
            verbose=-1,
        )
        if use_gpu:
            params.update(device="gpu", gpu_platform_id=0, gpu_device_id=int(self.config.get("gpu_device", 0)))
        return Pipeline(
            [
                ("preprocessor", self._sklearn_preprocessor(ordinal=False)),
                ("regressor", lgb.LGBMRegressor(**params)),
            ]
        )

    def _retry_cpu_pipeline(self, name: str, estimator: Any, ordinal: bool) -> Pipeline:
        if name == "LightGBM":
            estimator = lgb.LGBMRegressor(**dict(self.config["lightgbm_params"]), random_state=self.random_state, verbose=-1)
        elif name == "XGBoost":
            params = dict(self.config["xgboost_params"])
            params.update(random_state=self.random_state, device="cpu", tree_method="hist")
            estimator = xgb.XGBRegressor(**params)
        return Pipeline([("preprocessor", self._sklearn_preprocessor(ordinal=ordinal)), ("regressor", estimator)])

    def _catboost_frame(self, X: pd.DataFrame) -> pd.DataFrame:
        frame = X.copy()
        for col in self.data.categorical_features:
            frame[col] = frame[col].astype(str)
        return frame

    @staticmethod
    def _mape(y_true: pd.Series | np.ndarray, predictions: np.ndarray) -> float:
        y_array = np.asarray(y_true, dtype=float)
        pred_array = np.asarray(predictions, dtype=float)
        mask = y_array != 0
        return float(np.mean(np.abs((y_array[mask] - pred_array[mask]) / y_array[mask])) * 100)
