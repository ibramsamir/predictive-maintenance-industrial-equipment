"""Feature engineering: rolling statistics per machine."""
import pandas as pd

SENSORS = ["vibration_rms", "temperature_c", "pressure_bar", "motor_current_a", "rpm"]
WINDOWS = (6, 24)          # hours
HORIZON = 24               # label: failure within the next 24 hours


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["machine_id", "hour"]).copy()
    g = df.groupby("machine_id")
    for s in SENSORS:
        for w in WINDOWS:
            roll = g[s].rolling(w, min_periods=1)
            df[f"{s}_mean_{w}h"] = roll.mean().reset_index(level=0, drop=True)
            df[f"{s}_std_{w}h"] = roll.std().reset_index(level=0, drop=True).fillna(0)
        df[f"{s}_diff_6h"] = g[s].diff(6).fillna(0)
    return df


def add_label(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["failure_soon"] = (df["rul_hours"] <= HORIZON).astype(int)
    return df


def feature_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if any(c.startswith(s) for s in SENSORS)]
