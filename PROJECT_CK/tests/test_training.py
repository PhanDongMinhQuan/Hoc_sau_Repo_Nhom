"""Kiểm tra phục hồi huấn luyện và tính điểm trên dữ liệu nhỏ."""

import csv

import numpy as np
import phase2
import pytest
import torch
from evaluate_test import macro_from_counts
from sklearn.metrics import f1_score


def test_resume_after_interrupted_log(tmp_path, monkeypatch):
    """Dừng giữa lúc ghi resume.pt và epochs.csv rồi so với lượt chạy liền mạch."""
    rng = torch.Generator().manual_seed(38)
    data = {
        name: (torch.randn(12, 9, 128, generator=rng), torch.arange(12) % 6)
        for name in ("train", "validation")
    }
    full, paused = tmp_path / "full", tmp_path / "paused"
    params = ("M0", 0.001, 0.3, 38, 3, data, "split")
    phase2.train(full, *params)
    write_csv = phase2.write_csv

    def stop_during_second_epoch(path, rows):
        if len(rows) == 2:
            raise InterruptedError("Dừng sau khi lưu trạng thái")
        write_csv(path, rows)

    with monkeypatch.context() as patch:
        patch.setattr(phase2, "write_csv", stop_during_second_epoch)
        with pytest.raises(InterruptedError):
            phase2.train(paused, *params)
    assert (paused / "resume.pt").is_file()
    result = phase2.train(paused, *params)
    assert not (paused / "resume.pt").exists()
    assert phase2.train(paused, *params) == result

    def history(folder):
        with (folder / "epochs.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        for row in rows:
            del row["seconds"]
        return rows

    assert history(full) == history(paused)
    expected = torch.load(full / "best.pt", weights_only=True)
    actual = torch.load(paused / "best.pt", weights_only=True)
    assert expected["epoch"] == actual["epoch"]
    for name, tensor in expected["model"].items():
        assert torch.equal(tensor, actual["model"][name])

    (paused / "epochs.csv").write_text("epoch,val_macro_f1\n1,0.5\n")
    with pytest.raises(ValueError, match="log"):
        phase2.train(paused, *params)


def test_macro_f1_with_missing_classes():
    # Khi bootstrap theo người, một số lớp có thể vắng mặt trong mẫu lấy lại.
    actual = np.array([0, 0, 1, 2, 3, 3, 3])
    predicted = np.array([0, 1, 1, 2, 1, 3, 0])
    cm = np.zeros((6, 6), dtype=int)
    np.add.at(cm, (actual, predicted), 1)
    expected = f1_score(actual, predicted, average="macro", labels=range(6), zero_division=0)
    assert macro_from_counts(cm) == pytest.approx(expected)
    np.testing.assert_allclose(macro_from_counts(np.stack([cm, cm * 2])), [expected, expected])
