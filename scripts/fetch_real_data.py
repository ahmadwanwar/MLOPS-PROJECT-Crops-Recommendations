"""Fetch the real Kaggle 'Crop Recommendation Dataset' (Atharva Ingle, Apache 2.0 License)
and verify it against the project's Pandera schema before saving to data/raw/crop_recommendation.csv.
"""
import argparse
import io
import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.validation import validate  # noqa: E402

DEFAULT_URL = "https://raw.githubusercontent.com/gabbygab1233/Crop-Recommender/main/Crop_recommendation.csv"


def fetch_and_verify(url: str = DEFAULT_URL, out: str = "data/raw/crop_recommendation.csv") -> dict:
    with urllib.request.urlopen(url, timeout=30) as resp:
        raw_bytes = resp.read()
    df = pd.read_csv(io.BytesIO(raw_bytes))
    validated = validate(df)
    dest = Path(out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    validated.to_csv(dest, index=False)
    return {
        "out": str(dest),
        "rows": int(len(validated)),
        "cols": int(validated.shape[1]),
        "classes": int(validated["label"].nunique()),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--out", default="data/raw/crop_recommendation.csv")
    args = ap.parse_args()
    print(fetch_and_verify(args.url, args.out))
