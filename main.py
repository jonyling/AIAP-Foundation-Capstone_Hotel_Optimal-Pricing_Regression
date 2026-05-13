"""Run the final capstone hotel price modeling pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

from src.data_preparation import DataPreparation
from src.model_training import EvaluationResult, ModelTraining


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Tokyo hotel optimal-price models.")
    parser.add_argument("--config", default="src/config.yaml", help="Path to YAML config.")
    parser.add_argument("--skip-baselines", action="store_true", help="Only train the final hybrid model.")
    parser.add_argument("--skip-quantiles", action="store_true", help="Train CatBoost without LightGBM intervals.")
    parser.add_argument("--no-gpu", action="store_true", help="Force CPU training even if config enables GPU.")
    return parser.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


def print_results(title: str, results: list[EvaluationResult]) -> None:
    if not results:
        return

    print(f"\n{title}")
    print("-" * len(title))
    for result in sorted(results, key=lambda item: item.r2, reverse=True):
        revpar = "" if result.revpar_mape is None else f" | RevPAR MAPE: {result.revpar_mape:6.2f}%"
        print(
            f"{result.model:24} "
            f"R2: {result.r2:7.4f} | "
            f"MAE: {result.mae:7.3f} | "
            f"RMSE: {result.rmse:7.3f} | "
            f"MAPE: {result.mape:6.2f}%"
            f"{revpar}"
        )


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    if args.no_gpu:
        config["use_gpu"] = False

    data = DataPreparation(config).prepare()
    print(f"Loaded model dataset: {data.df.shape[0]:,} rows, {data.df.shape[1]} columns")
    print(f"Train/val/test rows: {len(data.X_train):,}/{len(data.X_val):,}/{len(data.X_test):,}")

    trainer = ModelTraining(config, data)

    if not args.skip_baselines:
        baseline_results = trainer.train_baselines()
        print_results("Validation Model Comparison", baseline_results)

    _, cat_result, cat_predictions = trainer.train_catboost()
    print_results("Final Point Model", [cat_result])

    if args.skip_quantiles:
        return

    _, quantile_predictions, quantile_results = trainer.train_quantile_lightgbm()
    print_results("Quantile Interval Models", quantile_results)

    hybrid_predictions = trainer.build_hybrid_predictions(cat_predictions, quantile_predictions)
    output_path = Path(config["prediction_output_path"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    hybrid_predictions.to_csv(output_path, index=False)

    median = next(result for result in quantile_results if result.model == "LightGBM Quantile 0.5")
    print("\nFinal Hybrid Summary")
    print("--------------------")
    print(f"CatBoost R2:          {cat_result.r2:.4f}")
    print(f"CatBoost MAPE:        {cat_result.mape:.2f}%")
    print(f"Quantile median MAPE: {median.mape:.2f}%")
    print(f"Saved predictions:    {output_path}")
    print("\nSample predictions:")
    print(hybrid_predictions.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
