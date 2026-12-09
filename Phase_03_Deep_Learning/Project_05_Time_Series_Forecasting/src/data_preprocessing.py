"""Functions for loading and preparing energy consumption data."""

import pandas as pd


def load_energy_data(file_path):
    """Load, sort, and prepare hourly energy consumption data."""
    df = pd.read_csv(file_path)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.sort_values("Datetime")
    df = df.drop_duplicates(subset="Datetime")
    df = df.set_index("Datetime")

    return df


def chronological_split(series, train_ratio=0.70, val_ratio=0.15):
    """Split a time series chronologically into train, validation, and test."""
    n = len(series)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    train = series.iloc[:train_end]
    validation = series.iloc[train_end:val_end]
    test = series.iloc[val_end:]

    return train, validation, test
