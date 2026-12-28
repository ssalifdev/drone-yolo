"""Download DUT Anti-UAV (detection train/val/test + tracking img/gt) from the
authors' Google Drive links (https://github.com/wangdongdut/DUT-Anti-UAV) and
extract them safely into data/raw/.

Example:
    python scripts/download_dut.py            # everything
    python scripts/download_dut.py --only train val test
"""
from __future__ import annotations

import argparse
import tarfile
import zipfile
from pathlib import Path

import gdown

RAW = Path("data/raw")
FILES = {
    "train": "1RVsSGPUKTdmoyoPTBTWwroyulLek1eTj",
    "val": "1333uEQfGuqTKslRkkeLSCxylh6AQ0X6n",
    "test": "1L1zeW1EMDLlXHClSDcCjl3rs_A6sVai0",
    "track_img": "1dlSPDggg6TRFMcC1jlYIJxxzUQS1mIh9",
    "track_gt": "16PE3tBhT0lUGZLA8-zIRYvNUvxfhFZJq",
}


def safe_extract(archive: Path, dest: Path) -> None:
    """Extract zip/tar, refusing members that would escape `dest`."""
    dest = dest.resolve()
    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as zf:
            for m in zf.namelist():
                if not (dest / m).resolve().is_relative_to(dest):
                    raise ValueError(f"Unsafe path in archive: {m}")
            zf.extractall(dest)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as tf:
            tf.extractall(dest, filter="data")
    else:
        raise ValueError(f"Not a zip/tar archive: {archive} (Drive quota page? try again later)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="*", choices=list(FILES), default=list(FILES))
    args = p.parse_args()
    (RAW / "archives").mkdir(parents=True, exist_ok=True)
    for name in args.only:
        archive = RAW / "archives" / f"{name}.zip"
        if not archive.exists():
            print(f"Downloading {name} ...")
            out = gdown.download(id=FILES[name], output=str(archive), quiet=False)
            if out is None:
                raise SystemExit(f"Download failed for {name}; try again later or fetch manually.")
        target = RAW / name
        if target.exists() and any(target.iterdir()):
            print(f"{name}: already extracted")
            continue
        target.mkdir(parents=True, exist_ok=True)
        print(f"Extracting {archive} -> {target}")
        safe_extract(archive, target)
    print("Done.")


if __name__ == "__main__":
    main()
