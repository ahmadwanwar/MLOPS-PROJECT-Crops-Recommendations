"""Config loading helpers."""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_yaml(relpath: str) -> dict:
    with open(ROOT / relpath) as f:
        return yaml.safe_load(f)


def pipeline_config() -> dict:
    return load_yaml("configs/pipeline_config.yaml")


def model_params() -> dict:
    return load_yaml("configs/model_params.yaml")
