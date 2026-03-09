from __future__ import annotations

from pathlib import Path

from src.data_simulation import save_dataset, simulate_dataset
from src.train import train


def main() -> None:
    dataset_path = Path("data/raw/simulated_metrics.csv")
    model_dir = Path("models")

    df = simulate_dataset(n_samples=12000, random_state=42)
    save_dataset(df, dataset_path)

    metadata = train(dataset_path, model_dir, random_state=42)

    print("\nPipeline complete ✅")
    print(f"Best model: {metadata['model_name']}")
    print(f"ROC-AUC: {metadata['metrics']['roc_auc']:.4f}")


if __name__ == "__main__":
    main()
