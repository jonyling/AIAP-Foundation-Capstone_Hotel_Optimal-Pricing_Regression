# Tokyo Hotel Optimal Price Prediction

This capstone predicts `Optimal_Price` for a synthetic Tokyo hotel pricing dataset. The implementation follows the final modeling direction in `eda.ipynb`: a CatBoost point prediction model, supported by LightGBM quantile models that provide lower, median, and upper price estimates.

## Project Structure

```text
.
├── data/
│   ├── Capstone_data.csv
│   ├── group_capstone_data.csv
│   └── hybrid_catboost_quantile_predictions.csv
├── src/
│   ├── config.yaml
│   ├── data_preparation.py
│   └── model_training.py
├── eda.ipynb
├── main.py
├── README.md
└── requirements.txt
```

## Dataset

The final pipeline expects `data/group_capstone_data.csv`, which is the engineered dataset created during EDA. It contains the original pricing fields plus hotel demand, calendar, room, booking, and uncertainty-related features.

Core target:

- `Optimal_Price`

Final model features:

- Categorical: `Season`, `Special_Events`, `Transportation_Route_Options`, `Booking_Channel`, `Customer_Segment`, `Stock_Levels`, `Product_Category`, `Room_Type`, `Is_Weekend`, `Is_Holiday`
- Numerical: `Week_of_Year`, `Sales_Volume`, `Customer_Ratings`, `Historical_Price`, `Average_Competitor_Price`, `Total_Modes`, `Distance_to_City_Centre`, `Day_of_Week`, `Month`, `Lead_Time`, `Avg_Temperature`, `Occupancy_Rate`, `Price_Differential`, `Event_Intensity`, `Price_Ratio`, `Demand_Proxy`, `Lagged_Price`

## Models

The notebook comparison showed that tree boosting models perform best on this tabular pricing task.

Implemented models:

- Linear Regression, Ridge, Lasso
- Random Forest
- LightGBM
- XGBoost
- CatBoost
- Quantile LightGBM at 10%, 50%, and 90%

The recommended final output is a hybrid table:

- `CatBoost_Pred` for the best point prediction
- `Lower_Bound_10%`, `Median_50%`, and `Upper_Bound_90%` for pricing uncertainty
- `Price_Range` and `CatBoost_vs_Median_Diff` for quick review

## Setup

```bash
pip install -r requirements.txt
```

GPU training is enabled in `src/config.yaml` because the notebook used GPU CatBoost and LightGBM. On a CPU-only machine, either run with `--no-gpu` or set `use_gpu: false`.

## Run

Train all baseline models plus the final hybrid model:

```bash
python main.py
```

Force CPU:

```bash
python main.py --no-gpu
```

Train only the final CatBoost plus quantile LightGBM pipeline:

```bash
python main.py --skip-baselines
```

Train CatBoost only:

```bash
python main.py --skip-baselines --skip-quantiles
```

Predictions are saved to:

```text
data/hybrid_catboost_quantile_predictions.csv
```

## Evaluation

The script reports:

- MAE
- MSE
- RMSE
- R2
- MAPE
- RevPAR MAPE, when `Occupancy_Rate` is available

In `eda.ipynb`, the strongest validation result came from CatBoost, with LightGBM quantile regression close behind and useful for prediction intervals. The final recommendation is to use CatBoost as the primary price estimate and quantile LightGBM as an uncertainty companion.

## Notes

- `Capstone_data.csv` is the smaller original dataset. The final model needs the engineered `group_capstone_data.csv`.
- `catboost_info/` and generated prediction CSVs are ignored because they are runtime artifacts.
- The code has CPU fallbacks for GPU model failures, but CPU training can take longer.
