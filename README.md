# Predictive Maintenance for Industrial Equipment

A Python workflow that analyses equipment-condition data (vibration, temperature, pressure,
motor current, speed), detects abnormal operating patterns and predicts failures in the
next 24 hours so that maintenance can be planned before a breakdown.

> **Important: the data is simulated.** No real plant data is used. `src/generate_data.py`
> creates run-to-failure sensor histories for 24 machines with a simulated bearing-wear phase
> (rising vibration, temperature and motor current). The goal of this repository is to show the
> workflow (features, models, evaluation, alerting), not to claim results on real equipment.
> Because the simulated degradation is simple, the scores below are much higher than
> real-world data would give.

## Approach

1. **Simulated data**: hourly readings of 5 sensors per machine until failure, with load
   cycles and noise; the remaining useful life (RUL) is known for every row.
2. **Features** (`src/features.py`): rolling mean and standard deviation over 6 h and 24 h,
   and 6-hour differences, computed per machine.
3. **Anomaly detection** (unsupervised): an Isolation Forest trained only on healthy
   operating data scores how unusual each reading is.
4. **Failure prediction** (supervised): a Random Forest predicts `failure within 24 h`.
5. **Evaluation without leakage**: the train/test split is done **by machine**, so no machine
   appears in both sets. The alert threshold is chosen on the training machines only
   (grouped cross-validation) and then applied unchanged to the test machines.
6. **Alerting** (`src/predict.py`): prints a maintenance alert at the first hour the
   failure probability crosses the threshold.

## Results (6 held-out simulated machines)

| Metric | Value |
|---|---|
| Isolation Forest ROC-AUC (anomaly score vs. failure < 24 h) | 0.992 |
| Random Forest ROC-AUC | 1.000 |
| Precision (failure < 24 h) at the chosen threshold | 0.965 |
| Recall (failure < 24 h) at the chosen threshold | 0.907 |
| F1 (failure < 24 h) | 0.935 |

Figures are in `results/`: `confusion_matrix.png`, `feature_importance.png`,
`machine_timeline.png`. Exact numbers are in `results/metrics.json`.

![Failure probability for one machine](results/machine_timeline.png)

## Usage

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python src/generate_data.py        # creates data/sensor_data.csv (simulated)
python src/train.py                # trains models, writes results/ and models/
python src/predict.py data/sensor_data.csv --machine 3   # prints maintenance alerts
```

Run all commands from the project root. Results are reproducible (fixed random seeds).

## Project structure

```
src/generate_data.py   simulated run-to-failure sensor data
src/features.py        rolling-window feature engineering and labels
src/train.py           training, evaluation, plots, model export
src/predict.py         scoring and maintenance alerts
results/               metrics and figures
```

## Limitations and next steps

- Replace the simulated data with real condition-monitoring data (for example a public
  bearing run-to-failure dataset) and re-evaluate; expect lower scores.
- Predict the remaining useful life (regression) instead of a fixed 24 h horizon.
- Add drift monitoring and connect the alerts to a PLC/SCADA or maintenance system.

## License

MIT
