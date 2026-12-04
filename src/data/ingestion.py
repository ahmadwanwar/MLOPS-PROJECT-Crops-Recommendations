"""Data ingestion: local CSV or S3 (used by the Airflow DAG)."""
from pathlib import Path
import pandas as pd
from src.utils.logging_setup import get_logger

log = get_logger(__name__)


def load_local(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Raw dataset not found: {p}")
    df = pd.read_csv(p)
    log.info("Loaded %d rows x %d cols from %s", *df.shape, p)
    return df


def fetch_from_s3(bucket: str, key: str, dest: str) -> str:
    """Download raw data from S3. Credentials come from the IAM role / env, never code."""
    import boto3  # imported lazily so local/CI runs don't need boto3

    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    boto3.client("s3").download_file(bucket, key, dest)
    log.info("Downloaded s3://%s/%s -> %s", bucket, key, dest)
    return dest
