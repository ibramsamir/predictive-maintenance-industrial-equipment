"""Score a CSV of sensor readings and print maintenance alerts.

Usage:  python src/predict.py data/sensor_data.csv --machine 3
Required columns: machine_id, hour, vibration_rms, temperature_c, pressure_bar, motor_current_a, rpm
"""
import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from features import add_features  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--machine", type=int, help="only score this machine_id")
    args = ap.parse_args()

    bundle = joblib.load("models/failure_classifier.joblib")
    df = pd.read_csv(args.csv)
    if args.machine is not None:
        df = df[df.machine_id == args.machine]
    df = add_features(df)
    df["p_failure_24h"] = bundle["model"].predict_proba(df[bundle["features"]])[:, 1]
    alerts = df[df.p_failure_24h >= bundle["threshold"]]

    for mid, g in alerts.groupby("machine_id"):
        first = g.iloc[0]
        print(f"ALERT machine {mid}: first warning at hour {int(first.hour)} "
              f"(P={first.p_failure_24h:.2f}) - schedule maintenance")
    if alerts.empty:
        print("No alerts: all machines operating normally.")


if __name__ == "__main__":
    main()
