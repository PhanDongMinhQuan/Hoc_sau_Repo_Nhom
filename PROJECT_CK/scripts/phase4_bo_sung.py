"""Huấn luyện 5 cấu hình trên CPU với thuật toán tất định, 5 seed và trần 100 epoch.

Dùng lại lr và dropout từ đợt dò GPU. Hai seed bổ sung là 64 và 77.
Chạy lại F_38 một lần để đối chiếu trọng số trước khi đánh giá test.
"""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import evaluate_test
import numpy as np
import torch
from har_data import split_digest
from models import SIZES
from phase2 import load_data, lock_checkpoints, train, write_csv, write_json

SEEDS = (38, 53, 91, 64, 77)
LIMIT = 100


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest().upper()


def run(root, out, manifest_path, resume=False):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(manifest_path.read_text())
    digest = split_digest(manifest)
    choice = json.loads(Path("experiments/phase2/selected_config.json").read_text())
    protocol = dict(
        purpose="Bổ sung sau khi mở test; không thay kết quả chính",
        device="cpu",
        deterministic=True,
        threads=4,
        torch=str(torch.__version__),
        lr=choice["lr"],
        dropout=choice["dropout"],
        max_epochs=LIMIT,
        patience=8,
        seeds=list(SEEDS),
        split_sha256=digest,
        selection="epoch có Macro-F1 xác thực cao nhất, như giai đoạn 2",
    )
    protocol_path = out / "protocol.json"
    if any(out.iterdir()):
        if not resume:
            raise ValueError("Chọn thư mục mới hoặc thêm --resume để tiếp tục đợt cũ.")
        if not protocol_path.exists() or json.loads(protocol_path.read_text()) != protocol:
            raise ValueError("Cấu hình CPU đã lưu khác lượt hiện tại")
    write_json(protocol_path, protocol)
    data = load_data(root, manifest, torch.device("cpu"))

    main = []
    for seed in SEEDS:
        for variant in SIZES:
            main.append(
                train(
                    out / "main" / f"{variant}_{seed}",
                    variant,
                    choice["lr"],
                    choice["dropout"],
                    seed,
                    LIMIT,
                    data,
                    digest,
                )
            )
            write_csv(out / "main_runs.csv", main)
    summary = []
    for variant in SIZES:
        rows = [r for r in main if r["variant"] == variant]
        scores = [r["val_macro_f1"] for r in rows]
        summary.append(
            dict(
                variant=variant,
                mean=float(np.mean(scores)),
                sample_std=float(np.std(scores, ddof=1)),
                max_best_epoch=max(r["best_epoch"] for r in rows),
                runs_hit_limit=sum(r["epochs"] == LIMIT for r in rows),
            )
        )
    write_csv(out / "validation_summary.csv", summary)
    lock_checkpoints(out, main)

    # Huấn luyện lại riêng F_38 và so từng tensor với lần chạy đầu.
    first = torch.load(out / "main" / "F_38" / "best.pt", weights_only=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        check = Path(tmp) / "F_38"
        train(check, "F", choice["lr"], choice["dropout"], 38, LIMIT, data, digest)
        second = torch.load(check / "best.pt", weights_only=True)
    same = all(torch.equal(first["model"][k], second["model"][k]) for k in first["model"])
    write_json(
        out / "kiem_tra_tat_dinh.json",
        dict(
            run="F_38",
            same_weights=bool(same),
            same_best_epoch=first["epoch"] == second["epoch"],
            sha256_first=sha(out / "main" / "F_38" / "best.pt"),
        ),
    )
    if not same or first["epoch"] != second["epoch"]:
        raise ValueError("F_38 chạy lại có trọng số hoặc epoch được chọn khác lần đầu")
    print("F_38 khớp trọng số và epoch khi huấn luyện lại.", flush=True)

    # Chấm test bằng đúng quy trình của giai đoạn 3, với 5 seed.
    evaluate_test.evaluate(root, out / "test", out, manifest_path, seeds=SEEDS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--manifest", type=Path, default=Path("experiments/phase1/split_manifest.json"))
    parser.add_argument("--resume", action="store_true", help="Tiếp tục lượt dở dang, dùng lại lượt đã xong")
    args = parser.parse_args()
    run(args.data, args.out, args.manifest, args.resume)
