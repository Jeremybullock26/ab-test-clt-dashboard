"""Download the UCI Online Retail II dataset into data/raw/.

Source: https://archive.ics.uci.edu/dataset/502/online+retail+ii
(CC BY 4.0). Two years of transactions (Dec 2009 - Dec 2011) from a
UK-based online gift retailer, many of whose customers are wholesalers.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import requests

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
ZIP_PATH = RAW_DIR / "online_retail_ii.zip"
XLSX_NAME = "online_retail_II.xlsx"


def download(url: str = URL, dest: Path = ZIP_PATH) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Already downloaded: {dest}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url}")
    tmp = dest.with_suffix(".part")
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    tmp.rename(dest)
    print(f"Saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


def extract(zip_path: Path = ZIP_PATH, out_dir: Path = RAW_DIR) -> Path:
    target = out_dir / XLSX_NAME
    if target.exists():
        print(f"Already extracted: {target}")
        return target
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if m.lower().endswith(".xlsx")]
        if not members:
            sys.exit(f"No .xlsx file found in {zip_path}: {zf.namelist()}")
        # Extract by reading bytes so archive paths can't escape out_dir.
        target.write_bytes(zf.read(members[0]))
    print(f"Extracted {target}")
    return target


if __name__ == "__main__":
    extract(download())
