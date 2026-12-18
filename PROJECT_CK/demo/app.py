"""So sánh CNN-GAP và CNN-GRU trên một cửa sổ UCI HAR."""

import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
import streamlit as st
from matplotlib.figure import Figure

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
SAMPLES = ROOT / "demo/samples"
# Streamlit chạy lại tệp mỗi khi người dùng đổi mẫu hoặc chọn nhóm tín hiệu.
scripts = str(ROOT / "scripts")
if scripts not in sys.path:
    sys.path.insert(0, scripts)

from checkpoints import load_model, read_lock  # noqa: E402
from har_data import CHANNELS, split_digest  # noqa: E402
from predict import load_window, parse_window, predict_scores  # noqa: E402

ACTIVITIES = ["Đi bộ", "Lên cầu thang", "Xuống cầu thang", "Ngồi", "Đứng", "Nằm"]
GROUPS = ["Gia tốc cơ thể", "Gia tốc toàn phần", "Con quay"]
MODELS = ["CNN-GAP", "CNN-GRU"]
COLORS = ["#08736b", "#a64b25"]
st.set_page_config(page_title="Nhận dạng hoạt động · Nhóm 20", layout="wide")


@st.cache_resource
def load_models():
    manifest = json.loads((EXP / "phase1/split_manifest.json").read_text())
    selection = json.loads((EXP / "phase3/demo_selection.json").read_text())
    if selection["variant"] != "M0":
        raise ValueError("Cần dùng CNN-GAP đã chọn cho bản minh họa.")
    locks = read_lock(EXP / "phase2")
    digest = split_digest(manifest)
    models = []
    for variant, seed in (("M0", int(selection["seed"])), ("F", 38)):
        name = f"{variant}_{seed}"
        if name not in locks:
            raise ValueError(f"Thiếu {name} trong danh mục checkpoint.")
        model, epoch = load_model(EXP / "phase2", locks[name], digest)
        if variant == "M0" and epoch != int(selection["best_epoch"]):
            raise ValueError("Epoch trong bản chọn CNN-GAP khác checkpoint đã lưu.")
        models.append((model, seed))
    return models, manifest


def infer(values):
    models, manifest = load_models()
    scores = predict_scores(values, [model for model, _ in models], manifest)
    return scores, [seed for _, seed in models]


def percent(value):
    return f"{100 * value:.1f}%".replace(".", ",")


def comparison(scores, seeds, actual):
    blocks = []
    for i, name in enumerate(MODELS):
        choice = int(scores[i].argmax())
        result = ""
        if actual is not None:
            result = '<span class="ok">Đúng</span>' if choice == actual else '<span class="miss">Sai</span>'
        blocks.append(f"""<div class="prediction" style="--tone:{COLORS[i]}">
            <div class="head"><b>{name}</b> · seed {seeds[i]} {result}</div>
            <div class="output">{ACTIVITIES[choice]} <em>{percent(scores[i, choice])}</em></div></div>""")
    st.markdown('<div class="pair">' + "".join(blocks) + "</div>", unsafe_allow_html=True)


def score_table(scores):
    rows = []
    for j, label in enumerate(ACTIVITIES):
        bars = []
        for value, color in zip(scores[:, j], COLORS):
            bars.append(f"""<div class="track"><div style="width:{value * 100:.4f}%;background:{color}"></div></div>
                         <span>{percent(value)}</span>""")
        rows.append(f'<div class="activity">{label}</div><div class="bars">{"".join(bars)}</div>')
    st.markdown('<div class="scores">' + "".join(rows) + "</div>", unsafe_allow_html=True)


def signals(values, selected):
    indices = range(3) if selected == "Cả 9 kênh" else [GROUPS.index(selected)]
    fig = Figure(figsize=(7.1, 3.6 if len(indices) == 1 else 5.3), layout="constrained")
    axes = fig.subplots(len(indices), 1, sharex=True, squeeze=False).ravel()
    for ax, i in zip(axes, indices):
        for j, color in enumerate(("#08736b", "#c25b29", "#4556af")):
            ax.plot(np.arange(128) / 50, values[:, 3 * i + j], color=color, linewidth=1.65, label="XYZ"[j])
        ax.set_ylabel("rad/s" if i == 2 else "g")
        ax.set_xlim(0, 2.56)
        ax.spines[:].set_visible(False)
        ax.grid(True, color="#e4eceb", linewidth=0.8)
        ax.tick_params(colors="#476466", length=0, pad=6)
        if len(indices) > 1:
            ax.set_title(GROUPS[i], loc="left", fontsize=10, color="#244844")
    axes[0].legend(ncol=3, loc="lower right", bbox_to_anchor=(1, 1.0), frameon=False, borderaxespad=0)
    axes[-1].set_xlabel("Thời gian (giây)", color="#476466")
    st.pyplot(fig, clear_figure=True)


def main():
    st.markdown(
        "<style>" + (ROOT / "demo/style.css").read_text(encoding="utf-8") + "</style>", unsafe_allow_html=True
    )
    st.markdown(
        '<div class="project">UCI HAR &nbsp; / &nbsp; HỌC SÂU &nbsp; / &nbsp; NHÓM 20</div>',
        unsafe_allow_html=True,
    )
    st.title("Nhận dạng hoạt động từ điện thoại", anchor=False)
    examples = json.loads((SAMPLES / "index.json").read_text())
    special = {4838: "Hai mô hình khác nhau", 4695: "Cùng nhầm tư thế"}
    labels = []
    for example in examples:
        line = example["line"]
        label = special.get(line, ACTIVITIES[example["activity"] - 1])
        labels.append(f"{label} · {line}")
    source, control, action = st.columns([2.4, 3.5, 1.2], vertical_alignment="bottom")
    use_file = source.radio("Nguồn dữ liệu", ["Mẫu có sẵn", "Tải CSV lên"], horizontal=True) == "Tải CSV lên"
    actual = None
    if use_file:
        upload = control.file_uploader("CSV theo định dạng UCI HAR", type=["csv"])
        sample = examples[0]
    else:
        idx = control.selectbox("Cửa sổ xác thực", range(len(examples)), format_func=labels.__getitem__)
        sample = examples[idx]
        actual = sample["activity"] - 1
    path = SAMPLES / sample["file"]
    action.download_button(
        "Tải CSV mẫu", path.read_bytes(), file_name=path.name, mime="text/csv", use_container_width=True
    )
    if use_file:
        st.caption(
            "CSV UTF-8 gồm tiêu đề và 128 dòng × 9 kênh theo tệp mẫu. Gia tốc tính bằng g, con quay bằng rad/s."
        )
        if upload is None:
            st.info("Chọn tệp tín hiệu đã xử lý theo UCI HAR để so sánh hai dự đoán.")
            return
        if upload.size > 1024 * 1024:
            st.error("Tệp quá lớn. Hãy chọn một cửa sổ 128 × 9, tối đa 1 MB.")
            return
        try:
            values = parse_window(io.StringIO(upload.getvalue().decode("utf-8-sig")))
        except (UnicodeError, csv.Error):
            st.error("Hãy lưu CSV bằng UTF-8 và dùng dấu phẩy để phân cách các cột.")
            return
        st.write("**CSV cá nhân** · Chưa có nhãn thật để đối chiếu.")
    else:
        values = load_window(path)
        st.markdown(
            f"**Nhãn thật · {ACTIVITIES[actual]}**　 Người {sample['person']} · Dòng {sample['line']} "
            "của tập train UCI　 /　 128 mẫu · 50 Hz · 2,56 giây"
        )
    scores, seeds = infer(values)
    comparison(scores, seeds, actual)
    left, right = st.columns([1.1, 1], gap="medium")
    with left:
        st.subheader("Tín hiệu cảm biến", anchor=False)
        group = st.radio(
            "Nhóm tín hiệu", [*GROUPS, "Cả 9 kênh"], horizontal=True, label_visibility="collapsed"
        )
        signals(values, group)
    with right:
        st.subheader("Điểm softmax theo hoạt động", anchor=False)
        st.markdown('<div class="legend"><b>CNN-GAP</b><b>CNN-GRU</b></div>', unsafe_allow_html=True)
        score_table(scores)
    with st.expander("Cách đọc kết quả và nguồn dữ liệu"):
        st.write(
            "M0 seed 91 đạt Macro-F1 xác thực cao nhất trong 15 lượt chính. "
            "F seed 38 là ví dụ CNN-GRU dùng trong phân tích lỗi của báo cáo. "
            "Hai mô hình nhận cùng một tín hiệu, chuẩn hóa bằng thống kê của 16 người huấn luyện."
        )
        st.write(
            "Điểm softmax chưa hiệu chuẩn. Tám ví dụ được chọn để minh họa cả dự đoán đúng và sai. "
            "Đánh giá mô hình dựa trên 2.947 cửa sổ của 9 người kiểm tra."
        )
        st.write("Các cột theo thứ tự " + ", ".join(CHANNELS) + ".")
        st.markdown("[UCI HAR Using Smartphones](https://doi.org/10.24432/C54S4K)")


try:
    main()
except (ValueError, OSError, RuntimeError, KeyError, csv.Error) as exc:
    st.error(str(exc))
