"""Capture code + data versions so every MLflow run is reproducible/auditable."""
import hashlib
import subprocess
from pathlib import Path


def git_commit(cwd: str | None = None) -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def file_md5(path: str | Path) -> str:
    """Same hash DVC records in .dvc files (md5 of content)."""
    p = Path(path)
    if not p.exists():
        return "missing"
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def feast_repo_version(repo_dir: str = "feature_store/feature_repo") -> str:
    """Hash of all feature-definition files (stands in for a repo commit)."""
    h = hashlib.md5()
    for p in sorted(Path(repo_dir).glob("*.py")) + sorted(Path(repo_dir).glob("*.yaml")):
        h.update(p.read_bytes())
    return h.hexdigest()[:12]
