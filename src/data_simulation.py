from __future__ import annotations

from pathlib import Path
import argparse
import numpy as np
import pandas as pd


def simulate_dataset(n_samples: int = 12000, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    timestamps = pd.date_range("2025-01-01", periods=n_samples, freq="h")
    asset_type = rng.choice(["server", "network"], size=n_samples, p=[0.7, 0.3])

    cpu = np.clip(rng.normal(55, 20, n_samples), 1, 100)
    ram = np.clip(rng.normal(60, 18, n_samples), 1, 100)
    disk_io = np.clip(rng.normal(450, 220, n_samples), 20, 1500)
    net_latency = np.clip(rng.normal(18, 12, n_samples), 1, 180)
    packet_loss = np.clip(rng.normal(0.8, 1.5, n_samples), 0, 15)
    temperature = np.clip(rng.normal(42, 10, n_samples), 18, 95)
    error_count_1h = np.clip(rng.poisson(2.5, n_samples), 0, 70)
    warning_count_1h = np.clip(rng.poisson(5, n_samples), 0, 120)
    reboot_count_24h = np.clip(rng.poisson(0.15, n_samples), 0, 8)

    network_mask = asset_type == "network"
    net_latency[network_mask] = np.clip(net_latency[network_mask] + rng.normal(8, 4, network_mask.sum()), 1, 180)
    packet_loss[network_mask] = np.clip(packet_loss[network_mask] + rng.normal(0.6, 0.7, network_mask.sum()), 0, 15)

    risk_score = (
        0.020 * cpu
        + 0.018 * ram
        + 0.0012 * disk_io
        + 0.035 * net_latency
        + 0.25 * packet_loss
        + 0.04 * temperature
        + 0.16 * error_count_1h
        + 0.04 * warning_count_1h
        + 0.55 * reboot_count_24h
        + 0.9 * network_mask.astype(float)
        - 8.5
    )

    incident_probability = 1 / (1 + np.exp(-risk_score))
    incident_next_24h = rng.binomial(1, incident_probability)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "asset_id": [f"asset_{i % 250:03d}" for i in range(n_samples)],
            "asset_type": asset_type,
            "cpu_usage": cpu.round(2),
            "ram_usage": ram.round(2),
            "disk_io": disk_io.round(2),
            "net_latency": net_latency.round(2),
            "packet_loss": packet_loss.round(2),
            "temperature_c": temperature.round(2),
            "error_count_1h": error_count_1h,
            "warning_count_1h": warning_count_1h,
            "reboot_count_24h": reboot_count_24h,
            "incident_next_24h": incident_next_24h,
        }
    )

    for col in ["cpu_usage", "ram_usage", "disk_io", "net_latency", "packet_loss", "temperature_c"]:
        idx = rng.choice(df.index, size=max(1, int(0.01 * n_samples)), replace=False)
        df.loc[idx, col] = np.nan

    return df


def save_dataset(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate simulated IT maintenance dataset")
    parser.add_argument("--rows", type=int, default=12000, help="Number of rows to generate")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--out", type=str, default="data/raw/simulated_metrics.csv", help="Output CSV file")
    args = parser.parse_args()

    df = simulate_dataset(n_samples=args.rows, random_state=args.seed)
    save_dataset(df, Path(args.out))

    incident_rate = 100 * df["incident_next_24h"].mean()
    print(f"Dataset generated: {args.out}")
    print(f"Rows: {len(df)} | Incident rate: {incident_rate:.2f}%")


if __name__ == "__main__":
    main()
