"""Data ingestion: local CSV/Parquet or S3 (used by the Airflow DAG and feedback jobs)."""
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
from src.utils.logging_setup import get_logger

log = get_logger(__name__)


def _read_tabular(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.lstrip("/"):
        raise ValueError(f"Invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.lstrip("/")


def load_local(path: str) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Dataset not found: {p}")
    df = _read_tabular(p)
    log.info("Loaded %d rows x %d cols from %s", *df.shape, p)
    return df


def fetch_from_s3(bucket: str, key: str, dest: str) -> str:
    """Download data from S3. Credentials come from the IAM role / env, never code."""
    import boto3  # imported lazily so local/CI runs don't need boto3

    Path(dest).parent.mkdir(parents=True, exist_ok=True)
    boto3.client("s3").download_file(bucket, key, dest)
    log.info("Downloaded s3://%s/%s -> %s", bucket, key, dest)
    return dest


def upload_to_s3(local_path: str, bucket: str, key: str) -> str:
    """Upload a local file to S3 using IAM role / env credentials."""
    import boto3

    p = Path(local_path)
    if not p.exists():
        raise FileNotFoundError(f"Cannot upload missing file: {p}")
    boto3.client("s3").upload_file(str(p), bucket, key)
    uri = f"s3://{bucket}/{key}"
    log.info("Uploaded %s -> %s", p, uri)
    return uri


def load_from_uri(path_or_uri: str) -> pd.DataFrame:
    """Load CSV or Parquet from either a local path or an s3://bucket/key URI."""
    if path_or_uri.startswith("s3://"):
        bucket, key = parse_s3_uri(path_or_uri)
        suffix = Path(key).suffix or ".csv"
        with tempfile.TemporaryDirectory() as tmp:
            dest = str(Path(tmp) / f"data{suffix}")
            fetch_from_s3(bucket, key, dest)
            return _read_tabular(Path(dest))
    return load_local(path_or_uri)
