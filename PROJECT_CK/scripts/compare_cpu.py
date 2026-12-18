"""So sánh một lần huấn luyện lại từ đầu với các lượt CPU hoặc A3 đã lưu."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from checkpoints import read_lock, read_rows


def sample_ids(predictions):
    return [(r["line"], r["actual_id"], r["person"]) for r in predictions]


def compare(reference, replay, out):
    if reference.resolve() == replay.resolve():
        raise ValueError("Cần hai thư mục khác nhau")
    configs = [json.loads((folder / "protocol.json").read_text()) for folder in (reference, replay)]
    if configs[0] != configs[1]:
        raise ValueError("Khác cấu hình CPU hoặc phiên bản PyTorch")
    is_a3 = "masked_channels" in configs[0]
    models = ("A3",) if is_a3 else ("M0", "M1", "F", "A1", "A2")
    seeds = configs[0]["seeds"]
    names = [f"{v}_{s}" for s in seeds for v in models]
    results = []
    for folder in (reference, replay):
        runs = read_rows(folder / "main_runs.csv")
        locks = read_lock(folder, names)
        by_run = {f"{r['variant']}_{r['seed']}": r for r in runs}
        hashes = {name: row["sha256"] for name, row in locks.items()}
        if set(names) != set(by_run) or len(runs) != len(names):
            raise ValueError(f"Thiếu hoặc thừa lượt chạy ở {folder}")
        for name in names:
            digest = hashlib.sha256((folder / "main" / name / "best.pt").read_bytes()).hexdigest().upper()
            if digest != hashes[name]:
                raise ValueError(f"Sai mã băm ở {folder}/{name}")
        results.append((by_run, hashes, read_rows(folder / "test/test_predictions.csv")))
    (original, old_hash, old_pred), (repeat, new_hash, new_pred) = results
    if len(old_pred) != 2947 or sample_ids(old_pred) != sample_ids(new_pred):
        raise ValueError("Các mẫu kiểm tra không khớp")
    rows = []
    for name in names:
        diff = sum(a[name] != b[name] for a, b in zip(old_pred, new_pred))
        rows.append(
            dict(
                run=name,
                epoch_original=original[name]["best_epoch"],
                epoch_replay=repeat[name]["best_epoch"],
                sha256_original=old_hash[name],
                sha256_replay=new_hash[name],
                same_sha256=old_hash[name] == new_hash[name],
                predictions=len(old_pred),
                differences=diff,
                replay_started=repeat[name]["started"],
                replay_ended=repeat[name]["ended"],
            )
        )
    bootstrap_ok = read_rows(reference / "test/paired_bootstrap.csv") == read_rows(
        replay / "test/paired_bootstrap.csv"
    )
    success = all(
        r["same_sha256"] and r["epoch_original"] == r["epoch_replay"] and not r["differences"] for r in rows
    )
    out.mkdir(parents=True, exist_ok=True)
    filename = "doi_chieu_a3.csv" if is_a3 else "doi_chieu_cpu.csv"
    with (out / filename).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        f"{len(rows)} lượt, {len(rows) * len(old_pred)} dự đoán. "
        f"Khớp trọng số, epoch và nhãn: {success}. Khớp bootstrap: {bootstrap_ok}."
    )
    return success and bootstrap_ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("experiments/bo_sung_cpu"))
    args = parser.parse_args()
    if not compare(args.reference, args.replay, args.out):
        raise SystemExit(1)
