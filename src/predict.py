from __future__ import annotations

from pathlib import Path
import argparse
import pandas as pd
from joblib import load

from src.preprocessing import clean_dataset


def predict_last_rows(input_csv: Path, model_path: Path, rows: int = 10) -> pd.DataFrame:
    df = pd.read_csv(input_csv)
    df = clean_dataset(df)

    feature_cols = [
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

    model = load(model_path)

    sample = df.tail(rows).copy()
    proba = model.predict_proba(sample[feature_cols])[:, 1]
    pred = (proba >= 0.5).astype(int)

    sample["pred_incident_next_24h"] = pred
    sample["pred_probability"] = proba.round(4)

    return sample[["timestamp", "asset_id", "asset_type", "pred_incident_next_24h", "pred_probability"]]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run predictions on last rows")
    parser.add_argument("--input", type=str, default="data/raw/simulated_metrics.csv")
    parser.add_argument("--model", type=str, default="models/best_model.joblib")
    parser.add_argument("--rows", type=int, default=10)
    args = parser.parse_args()

    result = predict_last_rows(Path(args.input), Path(args.model), rows=args.rows)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
