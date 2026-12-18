"""Đối chiếu trọng số PyTorch với danh mục khóa trước khi chấm điểm và suy luận."""

import csv
import hashlib
import io

import torch
from models import HARModel


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def read_lock(folder, expected=None):
    rows = read_rows(folder / "main_checkpoints.csv")
    locks = {row["run"]: row for row in rows}
    if len(rows) != len(locks) or (expected is not None and set(locks) != set(expected)):
        raise ValueError(f"{folder}: thiếu, thừa hoặc trùng lượt chạy trong danh mục checkpoint")
    return locks


def load_model(folder, lock, split_hash):
    """Kiểm tra tệp và cấu hình bên trong trước khi nạp trọng số lên CPU."""
    name = lock["run"]
    relative_path = f"main/{name}/best.pt"
    if lock["checkpoint"].replace("\\", "/") != relative_path:
        raise ValueError(f"{name}: sai đường dẫn checkpoint")
    data = (folder / relative_path).read_bytes()
    if len(data) != int(lock["bytes"]) or hashlib.sha256(data).hexdigest() != lock["sha256"].lower():
        raise ValueError(f"{name}: checkpoint khác bản đã khóa")

    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    config = state["config"]
    if f"{config['variant']}_{config['seed']}" != name or config["split_sha256"] != split_hash:
        raise ValueError(f"{name}: mô hình, seed hoặc cách chia khác cấu hình đã khóa")
    model = HARModel(config["variant"], config["dropout"])
    model.load_state_dict(state["model"])
    return model.eval(), state["epoch"]
