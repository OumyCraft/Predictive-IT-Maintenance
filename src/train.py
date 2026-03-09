from __future__ import annotations

from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing import clean_dataset


def build_models(random_state: int = 42) -> dict[str, object]:
    models: dict[str, object] = {
        "random_forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=10,
            min_samples_leaf=2,
            random_state=random_state,
            class_weight="balanced",
            n_jobs=-1,
        )
    }

    try:
        from xgboost import XGBClassifier

        models["xgboost"] = XGBClassifier(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=random_state,
        )
    except Exception:
        pass

    return models


def train(input_csv: Path, model_dir: Path, random_state: int = 42) -> dict:
    df = pd.read_csv(input_csv)
    df = clean_dataset(df)

    target_col = "incident_next_24h"
    features = [
        "asset_type",
        "cpu_usage",
        "ram_usage",
        "disk_io",
        "net_latency",
        "packet_loss",
        "temperature_c",
        "error_count_1h",
        "warning_count_1h",
        "reboot_count_24h",
    ]

    X = df[features]
    y = df[target_col].astype(int)

    numeric_features = [
        "cpu_usage",
        "ram_usage",
        "disk_io",
        "net_latency",
        "packet_loss",
        "temperature_c",
        "error_count_1h",
        "warning_count_1h",
        "reboot_count_24h",
    ]
    categorical_features = ["asset_type"]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=random_state,
        stratify=y,
    )

    best_name = None
    best_pipeline = None
    best_auc = -np.inf
    best_metrics = {}

    for model_name, model in build_models(random_state=random_state).items():
        pipeline = Pipeline(steps=[("prep", preprocessor), ("model", model)])
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test)[:, 1]

        metrics = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(y_test, y_proba)),
        }

        print(f"\nModel: {model_name}")
        print(json.dumps(metrics, indent=2))
        print(classification_report(y_test, y_pred, zero_division=0))

        if metrics["roc_auc"] > best_auc:
            best_auc = metrics["roc_auc"]
            best_name = model_name
            best_pipeline = pipeline
            best_metrics = metrics

    if best_pipeline is None or best_name is None:
        raise RuntimeError("No model could be trained.")

    model_dir.mkdir(parents=True, exist_ok=True)
    model_path = model_dir / "best_model.joblib"
    metadata_path = model_dir / "metadata.json"

    dump(best_pipeline, model_path)

    metadata = {
        "model_name": best_name,
        "metrics": best_metrics,
        "features": features,
        "target": target_col,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "incident_rate": float(y.mean()),
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nBest model saved to: {model_path}")
    print(f"Metadata saved to: {metadata_path}")

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train predictive maintenance model")
    parser.add_argument("--input", type=str, default="data/raw/simulated_metrics.csv", help="Input CSV")
    parser.add_argument("--model-dir", type=str, default="models", help="Model output directory")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    train(Path(args.input), Path(args.model_dir), random_state=args.seed)


if __name__ == "__main__":
    main()
