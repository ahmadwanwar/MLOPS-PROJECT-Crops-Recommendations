"""Input-drift detection (Ahmad's side of monitoring).

* detect_drift():   dependency-light K-S test per feature (used in Airflow + tests)
* evidently_report(): full Evidently HTML report for dashboards/evidence
* simulate_drift(): controlled scenarios for the demo (spec allows simulated drift)
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.features.preprocessing import BASE_FEATURES

P_THRESHOLD = 0.01          # per-feature K-S p-value below this => feature drifted
DRIFT_SHARE_THRESHOLD = 0.30  # dataset drift if >=30% of features drifted


def detect_drift(reference: pd.DataFrame, current: pd.DataFrame,
                 features: list[str] = BASE_FEATURES) -> dict:
    per_feature = {}
    for f in features:
        stat, p = ks_2samp(reference[f].dropna(), current[f].dropna())
        per_feature[f] = {"ks_stat": float(stat), "p_value": float(p), "drifted": bool(p < P_THRESHOLD)}
    share = float(np.mean([v["drifted"] for v in per_feature.values()]))
    return {"drift_detected": share >= DRIFT_SHARE_THRESHOLD, "drift_share": share,
            "drifted_features": [k for k, v in per_feature.items() if v["drifted"]],
            "per_feature": per_feature, "n_reference": len(reference), "n_current": len(current)}


def simulate_drift(df: pd.DataFrame, scenario: str = "drought", seed: int = 0) -> pd.DataFrame:
    """Controlled drift scenarios on raw feature columns."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    if scenario == "drought":          # hotter, drier, less humid
        out["rainfall"] = (out["rainfall"] * 0.4).clip(lower=0)
        out["temperature"] = (out["temperature"] + 6).clip(upper=50)
        out["humidity"] = (out["humidity"] - 20).clip(lower=0)
    elif scenario == "acidic_soil":
        out["ph"] = (out["ph"] - 1.5).clip(lower=0)
    elif scenario == "none":
        out = out.sample(frac=1, random_state=seed, replace=True).reset_index(drop=True)
    else:
        raise ValueError(f"unknown scenario {scenario}")
    return out


def evidently_report(reference: pd.DataFrame, current: pd.DataFrame,
                     out_html: str = "reports/drift_report.html",
                     features: list[str] = BASE_FEATURES) -> dict:
    from evidently import DataDefinition, Dataset, Report
    from evidently.presets import DataDriftPreset
    dd = DataDefinition(numerical_columns=features)
    snap = Report([DataDriftPreset()]).run(
        Dataset.from_pandas(current[features], data_definition=dd),
        Dataset.from_pandas(reference[features], data_definition=dd))
    Path(out_html).parent.mkdir(parents=True, exist_ok=True)
    snap.save_html(out_html)
    for m in snap.dict()["metrics"]:
        if m["metric_name"].startswith("DriftedColumnsCount"):
            return {"drifted_columns": m["value"]["count"], "drift_share": m["value"]["share"]}
    return {}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", default="drought")
    ap.add_argument("--html", action="store_true")
    a = ap.parse_args()
    feats = pd.read_parquet("data/processed/features.parquet")
    labels_path = Path("data/processed/labels.parquet")
    if labels_path.exists():
        split = pd.read_parquet(labels_path)["split"]
        ref, holdout = feats[split == "train"], feats[split != "train"]
    else:
        ref, holdout = feats.iloc[:1500], feats.iloc[1500:]
    cur = simulate_drift(holdout, a.scenario)
    res = detect_drift(ref, cur)
    print(json.dumps({k: v for k, v in res.items() if k != "per_feature"}, indent=2))
    if a.html:
        print(evidently_report(ref, cur))
