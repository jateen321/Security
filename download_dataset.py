"""
Download the NSL-KDD dataset from a public GitHub mirror.

Creates a data/ directory and downloads KDDTrain+.txt and KDDTest+.txt.
"""

import os
import urllib.request

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

FILES = {
    "KDDTrain+.txt": (
        "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTrain%2B.txt"
    ),
    "KDDTest+.txt": (
        "https://raw.githubusercontent.com/defcom17/NSL_KDD/master/KDDTest%2B.txt"
    ),
}


def download_dataset():
    """Download NSL-KDD dataset files into the data/ directory."""
    os.makedirs(DATA_DIR, exist_ok=True)

    for filename, url in FILES.items():
        dest = os.path.join(DATA_DIR, filename)
        if os.path.exists(dest):
            print(f"[skip] {filename} already exists.")
            continue
        print(f"[downloading] {filename} ...")
        try:
            urllib.request.urlretrieve(url, dest)
            print(f"[done] saved to {dest}")
        except Exception as exc:
            print(f"[error] failed to download {filename}: {exc}")
            raise


if __name__ == "__main__":
    download_dataset()
    print("\nDataset download complete.")
