"""Tải và giải nén UCI HAR Smartphones vào data/UCI HAR Dataset.

Chạy từ PROJECT_CK:
    python scripts/download_data.py                 # tải từ UCI
    python scripts/download_data.py --zip duong_dan.zip   # dùng tệp ZIP đã có

Gói tải từ UCI chứa một tệp ZIP bên trong ("UCI HAR Dataset.zip"); script giải
nén cả hai lớp. Mã SHA-256 của tệp ZIP được in ra để đối chiếu với README.
"""

import argparse
import hashlib
import io
import sys
import tempfile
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
    target = out / TARGET
    if target.exists():
        validate(target)
        if zip_path is not None:
            raise FileExistsError(f"{target} đã có dữ liệu. Hãy chọn thư mục --out mới để giải nén.")
        print("Dùng dữ liệu đã có tại", target)
        return
    if zip_path is None:
        print("Đang tải", URL)
        with urllib.request.urlopen(URL, timeout=120) as response:
            blob = response.read()
    else:
        blob = Path(zip_path).read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    print("SHA-256:", digest)
    if digest == UCI_SHA256:
        print("Khớp gói UCI gốc.")
    elif zip_path is None:
        raise ValueError("Mã băm từ UCI đã thay đổi. Kiểm tra lại phiên bản dữ liệu trước khi chạy.")
    else:
        print("Đang kiểm tra các tệp train và test trong ZIP cục bộ.")
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as staging:
        extract(blob, Path(staging))
        extracted = Path(staging) / TARGET
        validate(extracted)
        extracted.rename(target)
    print("Đã giải nén vào", target)


def validate(target):
    for split in ("train", "test"):
        folder = target / split
        required = [folder / f"{name}_{split}.txt" for name in ("X", "y", "subject")]
        required.extend(
            folder / "Inertial Signals" / f"{sensor}_{axis}_{split}.txt"
            for sensor in ("body_acc", "total_acc", "body_gyro")
            for axis in "xyz"
        )
        for file in required:
            if not file.is_file() or not file.stat().st_size:
                raise ValueError(f"Thiếu dữ liệu {file}. Hãy chọn thư mục --out mới.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # console Windows mặc định cp1252
    parser = argparse.ArgumentParser()
    parser.add_argument("--zip", dest="zip_path", help="Dùng tệp ZIP có sẵn thay vì tải")
    parser.add_argument("--out", type=Path, default=Path("data"))
    args = parser.parse_args()
    try:
        main(args.zip_path, args.out)
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        parser.error(f"{exc}. Có thể tải thủ công từ {URL} rồi dùng --zip với tệp đã tải.")
