"""Schema + data-quality validation with Pandera.

Ranges come from configs/pipeline_config.yaml so Pandera and the Flask API
(Hassan) enforce identical limits.
"""
import json
from pathlib import Path
import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Column, Check, DataFrameSchema

from src.utils.config import pipeline_config
from src.utils.logging_setup import get_logger

log = get_logger(__name__)

KNOWN_CROPS = [
    "rice", "maize", "chickpea", "kidneybeans", "pigeonpeas", "mothbeans", "mungbean",
    "blackgram", "lentil", "pomegranate", "banana", "mango", "grapes", "watermelon",
    "muskmelon", "apple", "orange", "papaya", "coconut", "cotton", "jute", "coffee",
]


def build_schema(cfg: dict | None = None) -> DataFrameSchema:
    cfg = cfg or pipeline_config()
    d = cfg["data"]
    cols = {
        f: Column(float, Check.in_range(*d["ranges"][f]), nullable=False, coerce=True)
        for f in d["features"]
    }
    cols[d["target"]] = Column(str, Check.isin(KNOWN_CROPS), nullable=False)
    return DataFrameSchema(cols, strict=False, unique_column_names=True)


def validate(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Raise pandera.errors.SchemaErrors listing *all* failures (lazy)."""
    return build_schema(cfg).validate(df, lazy=True)


def validation_report(df: pd.DataFrame, cfg: dict | None = None) -> dict:
    """Non-raising variant. Used by Airflow to decide pass/fail and by monitoring
    to count data-quality failures."""
    report = {"rows": len(df), "passed": True, "n_failures": 0, "failures": [],
              "duplicates": int(df.duplicated().sum())}
    try:
        validate(df, cfg)
    except pa.errors.SchemaErrors as e:
        fc = e.failure_cases
        report.update(passed=False, n_failures=int(len(fc)),
                      failures=fc.head(50).astype(str).to_dict("records"))
    # Class-balance sanity check: warn if any crop has <20 samples
    target = (cfg or pipeline_config())["data"]["target"]
    if target in df:
        counts = df[target].value_counts()
        report["min_class_count"] = int(counts.min())
        report["n_classes"] = int(counts.size)
    return report


def save_report(report: dict, path: str = "reports/validation_report.json") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    import sys
    from src.data.ingestion import load_local
    cfg = pipeline_config()
    rep = validation_report(load_local(cfg["data"]["raw_path"]), cfg)
    save_report(rep)
    log.info("Validation passed=%s failures=%d", rep["passed"], rep["n_failures"])
    sys.exit(0 if rep["passed"] else 1)
