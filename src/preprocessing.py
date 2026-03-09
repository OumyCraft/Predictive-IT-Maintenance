from __future__ import annotations

import pandas as pd


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    data = data.drop_duplicates()

    numeric_cols = [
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

    for col in numeric_cols:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")
            data[col] = data[col].fillna(data[col].median())

    if "timestamp" in data.columns:
        data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")

    if "asset_type" in data.columns:
        data["asset_type"] = data["asset_type"].fillna("unknown")

    return data
