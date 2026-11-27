"""Train and evaluate two models on the simulated data.

1. Isolation Forest (unsupervised): trained only on healthy data -> anomaly score.
2. Random Forest classifier (supervised): predicts failure within the next 24 h.

The train/test split is done BY MACHINE so no machine appears in both sets.
Run from the project root:  python src/train.py
"""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             precision_recall_curve, roc_auc_score)
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).parent))
from features import add_features, add_label, feature_columns  # noqa: E402

RESULTS = Path("results")
MODELS = Path("models")
SEED = 42


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    MODELS.mkdir(exist_ok=True)

    df = add_label(add_features(pd.read_csv("data/sensor_data.csv")))
    cols = feature_columns(df)

    machines = df["machine_id"].unique()
    rng = np.random.default_rng(SEED)
    test_machines = rng.choice(machines, size=len(machines) // 4, replace=False)
    train, test = df[~df.machine_id.isin(test_machines)], df[df.machine_id.isin(test_machines)]
    print(f"Train machines: {train.machine_id.nunique()} | Test machines: {test.machine_id.nunique()}")

    # ---- 1) Unsupervised anomaly detection (healthy data only) ----
    healthy = train[train.rul_hours > 200]
    scaler = StandardScaler().fit(healthy[cols])
    iso = IsolationForest(n_estimators=300, contamination=0.01, random_state=SEED)
    iso.fit(scaler.transform(healthy[cols]))
    iso_score = -iso.score_samples(scaler.transform(test[cols]))      # higher = more anomalous
    iso_auc = roc_auc_score(test.failure_soon, iso_score)

    # ---- 2) Supervised failure-in-24h classifier ----
    clf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                 class_weight="balanced", random_state=SEED, n_jobs=-1)
    clf.fit(train[cols], train.failure_soon)
    proba = clf.predict_proba(test[cols])[:, 1]
    rf_auc = roc_auc_score(test.failure_soon, proba)

    # alert threshold chosen on TRAIN machines only (grouped cross-validation, no test leakage):
    # smallest threshold that reaches >= 0.90 precision, i.e. best recall at that precision
    cv_proba = cross_val_predict(
        RandomForestClassifier(n_estimators=150, min_samples_leaf=3, class_weight="balanced",
                               random_state=SEED, n_jobs=-1),
        train[cols], train.failure_soon, groups=train.machine_id,
        cv=GroupKFold(n_splits=5), method="predict_proba")[:, 1]
    prec, rec, thr = precision_recall_curve(train.failure_soon, cv_proba)
    ok = np.where(prec[:-1] >= 0.90)[0]
    threshold = float(thr[ok[0]]) if len(ok) else 0.5
    pred = (proba >= threshold).astype(int)

    report = classification_report(test.failure_soon, pred, output_dict=True, zero_division=0)
    print(classification_report(test.failure_soon, pred, zero_division=0))

    metrics = {
        "train_machines": int(train.machine_id.nunique()),
        "test_machines": int(test.machine_id.nunique()),
        "isolation_forest_roc_auc": round(iso_auc, 3),
        "random_forest_roc_auc": round(rf_auc, 3),
        "alert_threshold": round(threshold, 3),
        "precision_failure_soon": round(report["1"]["precision"], 3),
        "recall_failure_soon": round(report["1"]["recall"], 3),
        "f1_failure_soon": round(report["1"]["f1-score"], 3),
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))

    # ---- plots ----
    ConfusionMatrixDisplay.from_predictions(test.failure_soon, pred, display_labels=["normal", "failure <24h"])
    plt.title("Confusion matrix (test machines)")
    plt.tight_layout(); plt.savefig(RESULTS / "confusion_matrix.png", dpi=150); plt.close()

    imp = pd.Series(clf.feature_importances_, index=cols).sort_values().tail(12)
    imp.plot.barh(figsize=(7, 5)); plt.title("Top 12 feature importances")
    plt.tight_layout(); plt.savefig(RESULTS / "feature_importance.png", dpi=150); plt.close()

    m = test[test.machine_id == test.machine_id.iloc[0]]
    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    ax[0].plot(m.hour, m.vibration_rms, lw=0.8); ax[0].set_ylabel("vibration RMS")
    p = clf.predict_proba(m[cols])[:, 1]
    ax[1].plot(m.hour, p, color="tab:red"); ax[1].axhline(threshold, ls="--", color="k", label="alert threshold")
    ax[1].set_ylabel("P(failure < 24 h)"); ax[1].set_xlabel("operating hour"); ax[1].legend()
    fig.suptitle(f"Machine {int(m.machine_id.iloc[0])}: sensor signal and failure probability")
    plt.tight_layout(); plt.savefig(RESULTS / "machine_timeline.png", dpi=150); plt.close()

    joblib.dump({"model": clf, "features": cols, "threshold": threshold}, MODELS / "failure_classifier.joblib")
    joblib.dump({"model": iso, "scaler": scaler, "features": cols}, MODELS / "anomaly_detector.joblib")
    print("Saved models and results.")


if __name__ == "__main__":
    main()
