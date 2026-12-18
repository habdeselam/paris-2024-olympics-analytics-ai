"""Download and extract the Paris 2024 Olympic Summer Games Kaggle dataset."""

import argparse
from pathlib import Path
import shutil
import urllib.request
import zipfile

DATASET_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "piterfm/paris-2024-olympic-summer-games"
)
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def has_extracted_files(directory: Path) -> bool:
    if not directory.exists():
        return False
    return any(not p.name.startswith(".") for p in directory.iterdir())


def safe_extract(zf: zipfile.ZipFile, dest: Path) -> int:
    dest_resolved = dest.resolve()
    count = 0
    for member in zf.infolist():
        target = (dest_resolved / member.filename).resolve()
        try:
            target.relative_to(dest_resolved)
        except ValueError as exc:
            raise RuntimeError(f"Unsafe zip member path: {member.filename}") from exc
        zf.extract(member, dest_resolved)
        if not member.is_dir():
            count += 1
    return count


def download_dataset(out_dir: Path, force: bool = False) -> None:
    if has_extracted_files(out_dir) and not force:
        print(
            f"Dataset already present in {out_dir}. "
            "Use --force to re-download."
        )
        return

    if force and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    zip_path = out_dir / ".dataset.zip"
    try:
        req = urllib.request.Request(
            DATASET_URL, headers={"User-Agent": "python-urllib/3"}
        )
        with urllib.request.urlopen(req, timeout=120) as resp, open(
            zip_path, "wb"
        ) as fh:
            shutil.copyfileobj(resp, fh)

        if not zipfile.is_zipfile(zip_path):
            raise RuntimeError("Downloaded file is not a valid zip archive.")

        zip_mb = zip_path.stat().st_size / (1024 * 1024)
        with zipfile.ZipFile(zip_path, "r") as zf:
            file_count = safe_extract(zf, out_dir)
    finally:
        if zip_path.exists():
            zip_path.unlink()

    extracted_bytes = sum(
        p.stat().st_size for p in out_dir.rglob("*") if p.is_file()
    )
    extracted_mb = extracted_bytes / (1024 * 1024)
    print(
        f"Downloaded {zip_mb:.2f} MB zip -> extracted {file_count} files "
        f"({extracted_mb:.2f} MB) into {out_dir}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Destination directory for extracted CSV files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete existing files in out-dir and re-download.",
    )
    args = parser.parse_args()
    download_dataset(args.out_dir, force=args.force)


if __name__ == "__main__":
    main()
