"""Unit test cho M0, M1, F, A1, A2, A3 và cách chia dữ liệu.

Chạy từ PROJECT_CK:  python -m pytest -q tests
Các test dữ liệu tự bỏ qua nếu chưa có thư mục data/UCI HAR Dataset.
"""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from models import MODEL_SIZES, SIZES, HARModel

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "UCI HAR Dataset"
VARIANTS = list(MODEL_SIZES)


@pytest.mark.parametrize("variant", VARIANTS)
def test_so_tham_so_khop_de_cuong(variant):
    model = HARModel(variant, dropout=0.3)
    assert sum(p.numel() for p in model.parameters()) == MODEL_SIZES[variant]


def test_m1_lech_f_duoi_mot_phan_tram():
    # Đối chứng M1 phải gần cùng quy mô với F (đề cương: lệch khoảng 0,34%).
    assert abs(SIZES["M1"] - SIZES["F"]) / SIZES["F"] < 0.01


@pytest.mark.parametrize("variant", VARIANTS)
def test_kich_thuoc_dau_ra(variant):
    model = HARModel(variant, dropout=0.3).eval()
    with torch.inference_mode():
        out = model(torch.randn(4, 9, 128))
    assert out.shape == (4, 6)
    assert torch.isfinite(out).all()


def test_bo_trich_xuat_cho_64_buoc_64_kenh():
    model = HARModel("F", dropout=0.3).eval()
    with torch.inference_mode():
        features = model.encoder(torch.randn(2, 9, 128))
    assert features.shape == (2, 64, 64)


def test_m1_khong_co_khoi_hoi_tiep():
    model = HARModel("M1", dropout=0.3)
    assert not any(isinstance(m, torch.nn.RNNBase) for m in model.modules())


@pytest.mark.parametrize("variant,channels", [("A1", slice(6, 9)), ("A2", slice(3, 6)), ("A3", slice(0, 3))])
def test_ablation_chi_che_dung_ba_kenh(variant, channels):
    # Cùng seed -> cùng trọng số khởi tạo. A1/A2/A3 phải cho cùng đầu ra với F
    # khi F nhận đầu vào đã che sẵn đúng ba kênh tương ứng.
    torch.manual_seed(0)
    full = HARModel("F", dropout=0.3).eval()
    torch.manual_seed(0)
    ablated = HARModel(variant, dropout=0.3).eval()
    x = torch.randn(3, 9, 128)
    masked = x.clone()
    masked[:, channels] = 0
    with torch.inference_mode():
        assert torch.allclose(ablated(x), full(masked))
        assert not torch.allclose(ablated(x), full(x))


def test_a3_chi_thuoc_dot_kham_pha():
    assert set(SIZES) == {"M0", "M1", "F", "A1", "A2"}
    assert MODEL_SIZES["A3"] == SIZES["F"]


def test_ablation_khong_sua_tensor_dau_vao():
    model = HARModel("A2", dropout=0.3).eval()
    x = torch.randn(2, 9, 128)
    before = x.clone()
    with torch.inference_mode():
        model(x)
    assert torch.equal(x, before)


def test_manifest_tach_rieng_nguoi_giua_ba_tap():
    manifest = json.loads((ROOT / "experiments/phase1/split_manifest.json").read_text())
    groups = {name: set(split["subjects"]) for name, split in manifest["splits"].items()}
    assert len(groups["train"]) == 16 and len(groups["validation"]) == 5 and len(groups["test"]) == 9
    assert groups["train"].isdisjoint(groups["validation"])
    assert groups["train"].isdisjoint(groups["test"])
    assert groups["validation"].isdisjoint(groups["test"])
    for split in manifest["splits"].values():
        assert len(split["class_counts"]) == 6 and min(split["class_counts"].values()) > 0


@pytest.mark.skipif(not DATA.exists(), reason="Chưa có dữ liệu UCI HAR trong data/")
def test_chia_lai_tu_du_lieu_goc_khop_manifest():
    from har_data import read_original
    from sklearn.model_selection import GroupShuffleSplit

    x, y, people = read_original(DATA, "train")
    train, val = next(GroupShuffleSplit(n_splits=1, test_size=5, random_state=38).split(x, y, people))
    manifest = json.loads((ROOT / "experiments/phase1/split_manifest.json").read_text())
    assert sorted(map(int, set(people[val]))) == manifest["splits"]["validation"]["subjects"]
    assert sorted(map(int, set(people[train]))) == manifest["splits"]["train"]["subjects"]
    np.testing.assert_allclose(
        x[train].mean(axis=(0, 2), dtype=np.float64), manifest["mean"], atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(
        x[train].std(axis=(0, 2), dtype=np.float64), manifest["std"], atol=1e-10, rtol=0
    )
