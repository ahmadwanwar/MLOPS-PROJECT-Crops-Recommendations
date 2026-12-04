"""Configure named DVC remotes for AWS S3, MinIO (local S3), or DagsHub without secrets in Git.

Examples:
  python scripts/setup_remotes.py --s3-bucket my-mlops-crop-bucket --s3-prefix dvc-store --region us-east-1 --default
  python scripts/setup_remotes.py --s3-bucket mlops-dvc --minio-endpoint http://localhost:9000 --default
"""
import argparse
import subprocess


def run_dvc(args: list[str]) -> None:
    subprocess.run(["dvc", *args], check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--s3-bucket")
    ap.add_argument("--s3-prefix", default="dvc-store")
    ap.add_argument("--region", default="")
    ap.add_argument("--minio-endpoint", default="", help="S3-compatible endpoint URL (e.g. http://localhost:9000)")
    ap.add_argument("--dagshub-owner")
    ap.add_argument("--dagshub-repo")
    ap.add_argument("--default", action="store_true", help="Set the configured remote as default")
    a = ap.parse_args()

    if a.s3_bucket:
        prefix = a.s3_prefix.strip("/")
        url = f"s3://{a.s3_bucket}/{prefix}" if prefix else f"s3://{a.s3_bucket}"
        name = "minio" if a.minio_endpoint else "s3"
        run_dvc(["remote", "add", "-f", name, url])
        if a.region:
            run_dvc(["remote", "modify", name, "region", a.region])
        if a.minio_endpoint:
            run_dvc(["remote", "modify", name, "endpointurl", a.minio_endpoint])
        if a.default:
            run_dvc(["remote", "default", name])
        print(f"Configured DVC remote '{name}' -> {url}")

    if a.dagshub_owner and a.dagshub_repo:
        url = f"https://dagshub.com/{a.dagshub_owner}/{a.dagshub_repo}.dvc"
        run_dvc(["remote", "add", "-f", "dagshub", url])
        run_dvc(["remote", "modify", "dagshub", "auth", "basic"])
        if a.default:
            run_dvc(["remote", "default", "dagshub"])
        print(f"Configured DVC remote 'dagshub' -> {url}")
        print("Set credentials locally via: dvc remote modify --local dagshub user <user> && dvc remote modify --local dagshub password <token>")


if __name__ == "__main__":
    main()
