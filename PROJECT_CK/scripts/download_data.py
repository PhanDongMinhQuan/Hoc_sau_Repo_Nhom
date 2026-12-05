"""Tải và giải nén UCI HAR Smartphones vào data/UCI HAR Dataset.

Chạy từ PROJECT_CK:
    python scripts/download_data.py                 # tải từ UCI
    python scripts/download_data.py --zip duong_dan.zip   # dùng tệp ZIP đã có

Gói tải từ UCI chứa một tệp ZIP bên trong ("UCI HAR Dataset.zip"); script giải
nén cả hai lớp. Mã SHA-256 của tệp ZIP được in ra để đối chiếu với README.
"""
import argparse
import sys
import hashlib
import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
# SHA-256 gói UCI do nhóm ghi lại khi tải (experiments/phase1/README.md).
UCI_SHA256 = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
TARGET = "UCI HAR Dataset"


def extract(blob, out):
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        names = archive.namelist()
        inner = [n for n in names if n.endswith(f"{TARGET}.zip")]
        if inner:  # gói gốc của UCI: ZIP lồng ZIP
            return extract(archive.read(inner[0]), out)
        members = [n for n in names if n.startswith(f"{TARGET}/") and "__MACOSX" not in n]
        if not members:
            raise ValueError(f"Không tìm thấy thư mục '{TARGET}' trong tệp ZIP")
        archive.extractall(out, members)


def main(zip_path, out):
    if zip_path is None:
        print("Đang tải", URL)
        with urllib.request.urlopen(URL, timeout=120) as response:
            blob = response.read()
    else:
        blob = Path(zip_path).read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    print("SHA-256:", digest, "(khớp gói UCI đã ghi)" if digest == UCI_SHA256
          else "(khác gói UCI đã ghi; bản đóng gói lại vẫn dùng được nếu đủ 9 tệp tín hiệu)")
    target = out / TARGET
    if target.exists():
        shutil.rmtree(target)
    out.mkdir(parents=True, exist_ok=True)
    extract(blob, out)
    for split in ("train", "test"):
        signals = target / split / "Inertial Signals"
        count = len(list(signals.glob("*.txt")))
        if count != 9:
            raise SystemExit(f"{signals}: cần 9 tệp tín hiệu, có {count}")
    print("Đã giải nén vào", target)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định cp1252
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", dest="zip_path", help="Dùng tệp ZIP có sẵn thay vì tải")
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    main(args.zip_path, args.out)
