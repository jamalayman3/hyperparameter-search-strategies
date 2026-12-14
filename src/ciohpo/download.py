"""Download the UCI Concrete Compressive Strength dataset and verify it.

Usage:  python -m ciohpo.download [--force]
"""
import hashlib
import sys
import urllib.request
import zipfile

from .config import load_config, path

EXPECTED_MEMBERS = ("Concrete_Data.xls", "Concrete_Readme.txt")


def sha256(file) -> str:
    h = hashlib.sha256()
    with open(file, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def download(force: bool = False) -> None:
    cfg = load_config()["dataset"]
    raw = path(cfg["raw_dir"])
    raw.mkdir(parents=True, exist_ok=True)
    zip_path = raw / "concrete.zip"

    if force or not zip_path.exists():
        print(f"Downloading {cfg['url']}")
        urllib.request.urlretrieve(cfg["url"], zip_path)

    got = sha256(zip_path)
    if got != cfg["sha256"]:
        raise RuntimeError(f"Checksum mismatch for {zip_path}: got {got}, expected {cfg['sha256']}")

    # Extract only the expected files.
    with zipfile.ZipFile(zip_path) as z:
        for name in EXPECTED_MEMBERS:
            z.extract(name, raw)
    print(f"OK: checksum verified, extracted {', '.join(EXPECTED_MEMBERS)} to {raw}")


if __name__ == "__main__":
    download(force="--force" in sys.argv)
