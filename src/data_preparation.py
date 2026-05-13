"""Data loading and feature preparation for the capstone price model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class PreparedData:
    """Container for model-ready train/validation/test splits."""

    df: pd.DataFrame
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    categorical_features: list[str]
    numerical_features: list[str]


class DataPreparation:
    """Reproduce the final feature set used in ``eda.ipynb``."""

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.target_column = config["target_column"]
        self.categorical_features = list(config["categorical_features"])
        self.numerical_features = list(config["numerical_features"])

    def load(self) -> pd.DataFrame:
        path = Path(self.config["file_path"])
        if not path.exists():
            raise FileNotFoundError(f"Dataset not found: {path}")
        return pd.read_csv(path)

    def clean_and_engineer(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean raw columns and create missing engineered columns when possible."""

        df = df.copy()
        df = df.drop(columns=["Unnamed: 0"], errors="ignore")

        for col in ["Optimal_Price", "Historical_Price", "Average_Competitor_Price"]:
            if col in df.columns:
                df[col] = self._money_to_float(df[col])

        if "Special_Events" in df.columns:
            df["Special_Events"] = df["Special_Events"].fillna("None").astype(str)

        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
            df["Day_of_Week"] = df.get("Day_of_Week", df["Date"].dt.dayofweek)
            df["Is_Weekend"] = df.get("Is_Weekend", (df["Date"].dt.dayofweek >= 5).astype(int))
            df["Month"] = df.get("Month", df["Date"].dt.month)
            df["Week_of_Year"] = df.get("Week_of_Year", df["Date"].dt.isocalendar().week.astype(int))

        legacy_distance = "Distance_to_City_Centre,_Shopping,_Landmarks"
        if legacy_distance in df.columns and "Distance_to_City_Centre" not in df.columns:
            df["Distance_to_City_Centre"] = (
                df[legacy_distance].astype(str).str.replace(" km", "", regex=False)
            )
        if "Distance_to_City_Centre" in df.columns:
            df["Distance_to_City_Centre"] = pd.to_numeric(df["Distance_to_City_Centre"], errors="coerce")

        self._add_transport_features(df)
        self._add_ratio_features(df)

        if "Optimal_Price" in df.columns and "Optimal_Price_logged" not in df.columns:
            df["Optimal_Price_logged"] = np.log1p(df["Optimal_Price"])

        for col in self.categorical_features:
            if col in df.columns:
                df[col] = df[col].fillna("Unknown").astype(str)

        for col in self.numerical_features:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
                df[col] = df[col].fillna(df[col].median())

        missing = self.missing_required_columns(df)
        if missing:
            missing_text = ", ".join(missing)
            raise ValueError(
                "The selected dataset is missing columns required by the final EDA model: "
                f"{missing_text}. Use data/group_capstone_data.csv or regenerate it from eda.ipynb."
            )

        return df

    def split(self, df: pd.DataFrame) -> PreparedData:
        X = df[self.categorical_features + self.numerical_features].copy()
        y = df[self.target_column].copy()

        X_train, X_temp, y_train, y_temp = train_test_split(
            X,
            y,
            test_size=self.config["test_size"],
            random_state=self.config["random_state"],
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp,
            y_temp,
            test_size=self.config["validation_test_split"],
            random_state=self.config["random_state"],
        )

        return PreparedData(
            df=df,
            X_train=X_train,
            X_val=X_val,
            X_test=X_test,
            y_train=y_train,
            y_val=y_val,
            y_test=y_test,
            categorical_features=self.categorical_features,
            numerical_features=self.numerical_features,
        )

    def prepare(self) -> PreparedData:
        return self.split(self.clean_and_engineer(self.load()))

    def missing_required_columns(self, df: pd.DataFrame) -> list[str]:
        required = [self.target_column] + self.categorical_features + self.numerical_features
        return [col for col in required if col not in df.columns]

    @staticmethod
    def _money_to_float(series: pd.Series) -> pd.Series:
        return pd.to_numeric(series.astype(str).str.replace(r"[\$,]", "", regex=True), errors="coerce")

    @staticmethod
    def _add_transport_features(df: pd.DataFrame) -> None:
        if "Transportation_Route_Options" not in df.columns:
            return

        modes = ["Bus", "Metro", "Taxi", "Uber"]
        route_text = df["Transportation_Route_Options"].fillna("").astype(str)
        for mode in modes:
            col = f"Mode_{mode}"
            if col not in df.columns:
                df[col] = route_text.str.contains(mode, case=False, regex=False)

        mode_cols = [f"Mode_{mode}" for mode in modes if f"Mode_{mode}" in df.columns]
        if "Total_Modes" not in df.columns and mode_cols:
            df["Total_Modes"] = df[mode_cols].astype(bool).sum(axis=1)

    @staticmethod
    def _add_ratio_features(df: pd.DataFrame) -> None:
        if {"Average_Competitor_Price", "Historical_Price"}.issubset(df.columns):
            if "Price_Ratio" not in df.columns:
                df["Price_Ratio"] = df["Average_Competitor_Price"] / df["Historical_Price"].replace(0, np.nan)
            if "Price_Differential" not in df.columns:
                df["Price_Differential"] = df["Historical_Price"] - df["Average_Competitor_Price"]

        if {"Sales_Volume", "Total_Modes"}.issubset(df.columns) and "Demand_Proxy" not in df.columns:
            df["Demand_Proxy"] = df["Sales_Volume"] / df["Total_Modes"].replace(0, np.nan)

        if "Optimal_Price" in df.columns and "Lagged_Price" not in df.columns:
            df["Lagged_Price"] = df["Optimal_Price"].shift(1).bfill()
