"""Các lỗi đầu vào có thể làm sai cách chia theo người hoặc nhãn hoạt động."""

import json
from pathlib import Path

import numpy as np
import pytest
from har_data import CHANNELS, development_masks, overlap_counts, read_original, standardize

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def uci_sample(tmp_path):
    folder = tmp_path / "train"
    signals = folder / "Inertial Signals"
    signals.mkdir(parents=True)
    for channel in CHANNELS:
        np.savetxt(signals / f"{channel}_train.txt", np.zeros((6, 128)), fmt="%d")
    np.savetxt(folder / "subject_train.txt", np.ones(6), fmt="%d")
    np.savetxt(folder / "y_train.txt", np.arange(1, 7), fmt="%d")
    return folder


def test_missing_subject(uci_sample):
    np.savetxt(uci_sample / "subject_train.txt", np.ones(5), fmt="%d")
    with pytest.raises(ValueError, match="số dòng"):
        read_original(uci_sample.parent, "train")


def test_invalid_label(uci_sample):
    np.savetxt(uci_sample / "y_train.txt", [1, 2, 3, 4, 5, 7], fmt="%d")
    with pytest.raises(ValueError, match="nhãn"):
        read_original(uci_sample.parent, "train")


def test_nonfinite_signal(uci_sample):
    values = np.zeros((6, 128))
    values[2, 3] = np.nan
    np.savetxt(uci_sample / "Inertial Signals/body_gyro_z_train.txt", values)
    with pytest.raises(ValueError, match="hữu hạn"):
        read_original(uci_sample.parent, "train")


def test_detect_one_overlapping_half_window():
    sequence = np.arange(9 * 192).reshape(1, 9, 192)
    counts = overlap_counts(
        {
            "train": (sequence[:, :, :128], None, None),
            "validation": (sequence[:, :, 64:], None, None),
        }
    )
    assert counts == {"train_suffix_to_validation_prefix": 1, "validation_suffix_to_train_prefix": 0}


def test_excluded_line_is_not_reintroduced():
    manifest = {
        "splits": {
            "train": {"subjects": [1], "before": 2, "after": 1, "excluded_lines": [3]},
            "validation": {"subjects": [2], "before": 1, "after": 1},
            "test": {"subjects": [3]},
        }
    }
    masks = development_masks(np.array([1, 2, 1]), manifest)
    assert masks["train"].tolist() == [True, False, False]
    assert masks["validation"].tolist() == [False, True, False]


def test_validation_cannot_share_a_training_subject():
    manifest = {
        "splits": {
            "train": {"subjects": [1, 2]},
            "validation": {"subjects": [2]},
            "test": {"subjects": [3]},
        }
    }
    with pytest.raises(ValueError, match="nhiều tập"):
        development_masks(np.array([1, 2]), manifest)


def test_window_matches_batch_normalization():
    manifest = json.loads((ROOT / "experiments/phase1/split_manifest.json").read_text())
    batch = np.random.default_rng(38).normal(size=(2, 9, 128)).astype(np.float32)
    np.testing.assert_array_equal(standardize(batch[0], manifest), standardize(batch, manifest)[0])
    manifest["channels"].reverse()
    with pytest.raises(ValueError, match="thứ tự"):
        standardize(batch, manifest)
