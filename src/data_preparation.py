# src/data_preparation.py
import logging
from typing import Tuple
import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

class DataPreparation:
    def __init__(self, config: dict, df: pd.DataFrame):
        self.config = config
        self.df = df.copy()
        self.preprocessor = None

    def clean_and_engineer(self) -> pd.DataFrame:
        logging.info("Cleaning and engineering features...")
        df = self.df.copy()

        # Clean price columns
        price_cols = ['Optimal_Price', 'Average_Competitor_Price', 'Historical_Price']
        for col in price_cols:
            if col in df.columns:
                df[col] = df[col].replace(r'[\$,]', '', regex=True).astype(float)

        # Engineer transportation modes
        trans_col = [c for c in df.columns if 'transport' in str(c).lower() and 'route' in str(c).lower()]
        if trans_col:
            trans_col = trans_col[0]
            modes = ['Bus', 'Metro', 'Grab', 'Taxi']
            for mode in modes:
                df[f'Mode_{mode}'] = df[trans_col].str.contains(mode, case=False, na=False).astype(int)
            df['Total_Modes'] = df[[f'Mode_{mode}' for mode in modes]].sum(axis=1)
            df = df.drop(columns=[trans_col])  # remove raw column

        # Distance column (auto-detect)
        dist_col = [c for c in df.columns if 'distance' in str(c).lower() and 'city' in str(c).lower()]
        if dist_col:
            df[dist_col[0]] = pd.to_numeric(df[dist_col[0]], errors='coerce')

        self.df_clean = df
        logging.info("Cleaning complete.")
        return df

    def create_preprocessor(self):
        df = self.df_clean

        # Dynamically get actual column names that exist
        cat_features = [c for c in self.config['categorical_features'] if c in df.columns]
        num_features = [c for c in self.config['numerical_features'] if c in df.columns]
        binary_features = [c for c in self.config['binary_mode_features'] if c in df.columns]

        logging.info(f"Categorical features: {cat_features}")
        logging.info(f"Numerical features  : {num_features}")
        logging.info(f"Binary features     : {binary_features}")

        preprocessor = ColumnTransformer([
            ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), cat_features),
            ('num', StandardScaler(), num_features),
            ('binary', 'passthrough', binary_features)
        ], remainder='drop', verbose_feature_names_out=False)

        self.preprocessor = preprocessor
        return preprocessor

    def split_data(self) -> Tuple[pd.DataFrame, ...]:
        df = self.df_clean.drop(columns=self.config.get('dropped_features', []), errors='ignore')
        X = df.drop(columns=[self.config['target_column']])
        y = df[self.config['target_column']]

        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=self.config['test_size'], random_state=self.config['random_state']
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=self.config['val_size'], random_state=self.config['random_state']
        )
        return X_train, X_val, X_test, y_train, y_val, y_test