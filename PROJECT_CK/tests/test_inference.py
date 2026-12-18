"""Các tệp được dùng chung giữa dòng lệnh và ứng dụng Streamlit."""

import io
from pathlib import Path

import numpy as np
import pytest
from checkpoints import load_model, read_lock
from predict import load_window, parse_window, predict

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "demo/samples/uci_4838.csv"


@pytest.mark.parametrize("run, expected", [("M0_91", "Upstairs"), ("F_38", "Walking")])
def test_demo_disagreement(run, expected):
    result = predict(load_window(EXAMPLE), run)
    assert result["activity"] == expected
    assert sum(result["softmax"].values()) == pytest.approx(1)


@pytest.mark.parametrize("invalid", ["NaN", "inf", "3.5e38", "abc", ""])
def test_invalid_measurements(invalid):
    header, row, *others = EXAMPLE.read_text().splitlines()
    fields = row.split(",")
    fields[1] = invalid
    stream = io.StringIO("\n".join([header, ",".join(fields), *others]))
    with pytest.raises(ValueError):
        parse_window(stream)


def test_reject_short_window_and_swapped_channels():
    lines = EXAMPLE.read_text().splitlines()
    with pytest.raises(ValueError, match="128"):
        parse_window(io.StringIO("\n".join(lines[:-1])))
    lines[0] = ",".join(reversed(lines[0].split(",")))
    with pytest.raises(ValueError, match="Thứ tự"):
        parse_window(io.StringIO("\n".join(lines)))


def test_checkpoint_and_scaler_must_match():
    folder = ROOT / "experiments/phase2"
    lock = read_lock(folder)["F_38"]
    with pytest.raises(ValueError, match="cách chia"):
        load_model(folder, lock, "khác manifest")
    with pytest.raises(ValueError, match="đã khóa"):
        load_model(folder, {**lock, "sha256": "0" * 64}, "khác manifest")


def test_read_utf8_bom(tmp_path):
    sample = tmp_path / "mẫu.csv"
    sample.write_text(EXAMPLE.read_text(), encoding="utf-8-sig")
    np.testing.assert_array_equal(load_window(sample), load_window(EXAMPLE))
