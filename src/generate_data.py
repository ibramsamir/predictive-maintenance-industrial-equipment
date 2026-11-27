"""Generate a synthetic run-to-failure sensor dataset for rotating industrial equipment.

Each machine is simulated hourly from a healthy state until failure. During the
last phase before failure, vibration, bearing temperature and motor current
drift upwards (simulated bearing wear), with noise and varying load.

NOTE: This is simulated data created for demonstration. It is NOT real plant data.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def simulate_machine(machine_id: int, rng: np.random.Generator) -> pd.DataFrame:
    n = int(rng.integers(500, 900))                 # run length in hours until failure
    degr_len = int(rng.integers(70, 130))           # length of the degradation phase
    t = np.arange(n)
    load = 0.75 + 0.15 * np.sin(2 * np.pi * t / 24 + rng.uniform(0, 6.28)) + rng.normal(0, 0.03, n)

    # progress of wear: 0 while healthy, rises smoothly to 1 at failure
    wear = np.clip((t - (n - degr_len)) / degr_len, 0, 1) ** 1.6

    base_vib, base_temp = rng.uniform(1.8, 2.4), rng.uniform(58, 66)
    vib = base_vib * (0.9 + 0.2 * load) + 2.2 * wear + rng.normal(0, 0.12, n)
    temp = base_temp + 12 * load + 14 * wear + rng.normal(0, 0.8, n)
    pres = 6.0 + 0.8 * load - 0.7 * wear + rng.normal(0, 0.10, n)
    cur = 11 + 6 * load + 3.5 * wear + rng.normal(0, 0.25, n)
    rpm = 1480 - 25 * load - 40 * wear + rng.normal(0, 6, n)

    return pd.DataFrame({
        "machine_id": machine_id,
        "hour": t,
        "vibration_rms": vib,
        "temperature_c": temp,
        "pressure_bar": pres,
        "motor_current_a": cur,
        "rpm": rpm,
        "rul_hours": n - 1 - t,                     # remaining useful life
    })


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--machines", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/sensor_data.csv")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    df = pd.concat([simulate_machine(i, rng) for i in range(args.machines)], ignore_index=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Saved {len(df):,} rows for {args.machines} machines to {args.out}")


if __name__ == "__main__":
    main()
