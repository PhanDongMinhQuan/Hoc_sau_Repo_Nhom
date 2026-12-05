"""Local Streamlit demo for the checkpoint selected on validation."""
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from har_data import CHANNELS
from phase2 import HARModel
from predict_baseline import load_window

ACTIVITIES = ["Đi bộ", "Lên cầu thang", "Xuống cầu thang", "Ngồi", "Đứng", "Nằm"]
st.set_page_config(page_title="Nhận dạng hoạt động", layout="centered")


@st.cache_resource
def load_model():
    selection = json.loads((ROOT / "experiments/phase3/demo_selection.json").read_text())
    run = f"{selection['variant']}_{selection['seed']}"
    state = torch.load(ROOT / "experiments/phase2/main" / run / "best.pt",
                       map_location="cpu", weights_only=True)
    model = HARModel(selection["variant"], state["config"]["dropout"]).eval()
    model.load_state_dict(state["model"])
    manifest = json.loads((ROOT / "experiments/phase1/split_manifest.json").read_text())
    assert manifest["channels"] == CHANNELS
    return model, np.array(manifest["mean"], dtype="float32"), np.array(manifest["std"], dtype="float32")


st.title("Nhận dạng hoạt động từ điện thoại")
st.write("Mỗi cửa sổ dài 2,56 giây, gồm chín kênh cảm biến đã xử lý theo UCI HAR.")
sample = ROOT / "experiments/phase1/validation_example_4695.csv"
upload = st.file_uploader("Chọn CSV có 128 dòng dữ liệu và tiêu đề đúng thứ tự kênh", type=["csv"])
if upload is None:
    values = load_window(sample)
    st.caption("Đang dùng mẫu xác thực của người 23, dòng 4695. Nhãn gốc của mẫu là đứng.")
else:
    try:
        reader = csv.reader(io.StringIO(upload.getvalue().decode("utf-8-sig")))
        if next(reader, []) != CHANNELS:
            raise ValueError("Thứ tự cột cần dùng: " + ", ".join(CHANNELS))
        values = np.asarray(list(reader), dtype="float32")
        if values.shape != (128, 9) or not np.isfinite(values).all():
            raise ValueError("CSV cần có đúng 128 dòng, chín cột và giá trị hữu hạn.")
    except (ValueError, UnicodeError, csv.Error) as error:
        st.error(str(error))
        st.stop()
model, mean, std = load_model()
with torch.inference_mode():
    scores = model(torch.from_numpy(((values-mean)/np.maximum(std,1e-8)).T.copy())[None]).softmax(1)[0].numpy()
st.metric("Hoạt động dự đoán", ACTIVITIES[int(scores.argmax())])
st.caption("CNN-GAP · seed 91 · chọn theo tập xác thực. Điểm softmax chưa hiệu chuẩn.")
group = st.radio("Nhóm tín hiệu", ["Gia tốc cơ thể", "Gia tốc toàn phần", "Con quay"], horizontal=True)
idx = ["Gia tốc cơ thể", "Gia tốc toàn phần", "Con quay"].index(group)*3
fig, ax = plt.subplots(figsize=(8, 2.2), layout="constrained")
ax.plot(np.arange(128)/50, values[:,idx:idx+3])
ax.set(xlabel="Thời gian (s)", ylabel="rad/s" if idx==6 else "g")
ax.legend(["x","y","z"], ncol=3)
st.pyplot(fig)
plt.close(fig)
st.table(pd.DataFrame({"Hoạt động":ACTIVITIES,"Điểm softmax":np.round(scores,4)}).set_index("Hoạt động"))
st.download_button("Tải CSV mẫu", sample.read_bytes(), file_name=sample.name, mime="text/csv")

with st.expander("Đối chiếu dự đoán và nguồn minh chứng"):
    if upload is None:
        st.write(f"Nhãn thật: Đứng · Dự đoán: {ACTIVITIES[int(scores.argmax())]}.")
        st.caption("Nguồn: dòng 4695 của tập train chính thức UCI, thuộc tập xác thực của nhóm.")
    else:
        st.write("CSV tải lên chỉ chứa tín hiệu. Cần nhãn do người dùng cung cấp để kiểm tra dự đoán.")
    st.caption("Demo dùng M0 seed 91. Trang Kiem_tra_nhan trong nhật ký Excel phân tích CNN-GRU seed 38 trên tập test.")
