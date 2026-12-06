"""Download and unpack the training data from the GitHub release.

usage: python training/get_data.py            # -> dataset_split/ and unknown_split/ in the repo root
"""
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = "https://github.com/AnonNattIV/LeafScanWebApp/releases/download/dataset-v1"
FILES = ["leafscan-dataset-split.zip", "leafscan-unknown-split.zip"]


def main() -> None:
    sums = {}
    with urllib.request.urlopen(f"{RELEASE}/SHA256SUMS") as r:
        for line in r.read().decode().splitlines():
            digest, name = line.split()
            sums[name] = digest
    for name in FILES:
        dst = ROOT / name
        if not dst.exists():
            print(f"downloading {name} ...")
            urllib.request.urlretrieve(f"{RELEASE}/{name}", dst)
        h = hashlib.sha256()
        with dst.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest() != sums[name]:
            sys.exit(f"checksum mismatch for {name}; delete it and retry")
        with zipfile.ZipFile(dst) as z:
            z.extractall(ROOT)
        dst.unlink()
        print(f"extracted {name}")


if __name__ == "__main__":
    main()
