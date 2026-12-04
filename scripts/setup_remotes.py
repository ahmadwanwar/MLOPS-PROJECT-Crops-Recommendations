"""Configure named DVC remotes for DagsHub or AWS S3 without storing secrets in Git.

Examples:
  python scripts/setup_remotes.py --dagshub-owner ahmadwanwar --dagshub-repo MLOPS-PROJECT-Crops-Recommendations --default
  python scripts/setup_remotes.py --s3-bucket my-mlops-crop-bucket --s3-prefix dvc-store
"""
import argparse
import subprocess


def run_dvc(args: list[str]) -> None:
    subprocess.run(["dvc", *args], check=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dagshub-owner")
    ap.add_argument("--dagshub-repo")
    ap.add_argument("--s3-bucket")
    ap.add_argument("--s3-prefix", default="dvc-store")
    ap.add_argument("--default", action="store_true", help="Set the configured remote as default")
    a = ap.parse_args()

    if a.dagshub_owner and a.dagshub_repo:
        url = f"https://dagshub.com/{a.dagshub_owner}/{a.dagshub_repo}.dvc"
        run_dvc(["remote", "add", "-f", "dagshub", url])
        run_dvc(["remote", "modify", "dagshub", "auth", "basic"])
        if a.default:
            run_dvc(["remote", "default", "dagshub"])
        print(f"Configured DVC remote 'dagshub' -> {url}")
        print("Set credentials locally via: dvc remote modify --local dagshub user <user> && dvc remote modify --local dagshub password <token>")

    if a.s3_bucket:
        url = f"s3://{a.s3_bucket}/{a.s3_prefix.strip('/')}"
        run_dvc(["remote", "add", "-f", "s3", url])
        if a.default:
            run_dvc(["remote", "default", "s3"])
        print(f"Configured DVC remote 's3' -> {url} (uses IAM role / AWS env credentials)")


if __name__ == "__main__":
    main()
