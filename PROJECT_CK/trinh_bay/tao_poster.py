"""Dựng poster A1 dọc của Nhóm 20, cùng giao diện với slide, từ hình trong bao_cao/hinh.

Chạy từ thư mục PROJECT_CK:  python trinh_bay/tao_poster.py
Xuất PDF bằng PowerPoint: mở Poster_Nhom20.pptx, lưu thành PDF.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "bao_cao" / "hinh"
OUT = ROOT / "trinh_bay" / "Poster_Nhom20.pptx"
FONT = "Times New Roman"

CREAM = RGBColor(0xF7, 0xF3, 0xEA)
TEAL = RGBColor(0x0F, 0x5E, 0x63)
TEAL_L = RGBColor(0x5F, 0xA8, 0xA4)
TEAL_XL = RGBColor(0xDC, 0xEB, 0xE9)
ORANGE = RGBColor(0xC8, 0x55, 0x3D)
GOLD = RGBColor(0xB8, 0x86, 0x1B)
INK = RGBColor(0x1F, 0x29, 0x33)
GREY = RGBColor(0x6B, 0x74, 0x7D)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LINE = RGBColor(0xD9, 0xD3, 0xC4)

W, H = 23.39, 33.11          # A1 dọc, 594 × 841 mm
MX = 1.0                     # lề trái phải
GAP = 0.8                    # khoảng giữa hai cột
CW = (W - 2 * MX - GAP) / 2  # bề rộng một cột
XL, XR = MX, MX + CW + GAP


def make_wave(path, width, seed=4):
    rng = np.random.default_rng(seed)
    fig = plt.figure(figsize=(width, 1.1), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    x = np.linspace(0, width, 2600)
    for k, (amp, alpha, lw) in enumerate(((0.30, 0.55, 2.2), (0.20, 0.35, 1.6), (0.12, 0.25, 1.2))):
        y = 0.55 + amp * (np.sin(x * (1.6 + k * 0.6) + k) * np.exp(-((x - 4 - 7 * k) % width) / 14)
                          + 0.4 * np.sin(x * 5.5 + k * 2)) + rng.normal(0, 0.01, x.size)
        ax.plot(x, y, color="#5FA8A4", alpha=alpha, lw=lw)
    ax.set_xlim(0, width)
    ax.set_ylim(0, 1.1)
    ax.axis("off")
    fig.savefig(path, transparent=True)
    plt.close(fig)


WAVE = ROOT / "trinh_bay" / "_song_poster.png"
make_wave(WAVE, W)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
s = prs.slides.add_slide(prs.slide_layouts[6])


def rect(x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE, radius=None):
    r = s.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    r.fill.solid()
    r.fill.fore_color.rgb = fill
    if line is None:
        r.line.fill.background()
    else:
        r.line.color.rgb = line
        r.line.width = Pt(1.25)
    r.shadow.inherit = False
    if radius is not None:
        r.adjustments[0] = radius
    return r


def text(x, y, w, h, runs, size=26, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False, spacing=1.12, before=10):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Inches(0.05))
    paras = [runs] if isinstance(runs, str) else runs
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        if i:
            p.space_before = Pt(before)
        parts = [(para, {})] if isinstance(para, str) else para
        for part in parts:
            t, o = (part, {}) if isinstance(part, str) else part
            r = p.add_run()
            r.text = t
            f = r.font
            f.name = FONT
            f.size = Pt(o.get("size", size))
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", italic)
            f.color.rgb = o.get("color", color)
    return tb


def bullets(x, y, w, h, items, size=26, gap=14):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_before = Pt(0 if i == 0 else gap)
        p.line_spacing = 1.12
        r = p.add_run()
        r.text = "■  "
        r.font.size = Pt(size - 10)
        r.font.color.rgb = TEAL_L
        r.font.name = FONT
        for part in ([it] if isinstance(it, str) else it):
            t, o = (part, {}) if isinstance(part, str) else part
            r = p.add_run()
            r.text = t
            r.font.name = FONT
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", False)
            r.font.color.rgb = o.get("color", INK)
    return tb


def picture(name, x, y, w, h, pad=0.15):
    path = FIG / f"{name}.png"
    rect(x, y, w, h, WHITE, LINE, MSO_SHAPE.ROUNDED_RECTANGLE, 0.03)
    x, y, w, h = x + pad, y + pad, w - 2 * pad, h - 2 * pad
    iw, ih = Image.open(path).size
    k = min(w / iw, h / ih)
    pw, ph = iw * k, ih * k
    s.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


def fig_h(name, w, pad=0.15):
    iw, ih = Image.open(FIG / f"{name}.png").size
    return (w - 2 * pad) * ih / iw + 2 * pad


def section(x, y, num, title):
    rect(x, y + 0.08, 0.14, 0.72, TEAL)
    text(x + 0.35, y, CW - 0.35, 0.9, [[(f"{num}  ", {"color": ORANGE}), (title, {})]], 40, TEAL, True)
    return y + 0.98


def table(x, y, w, rows, col_w, size=24, highlight=None, row_h=0.62, center_from=1):
    nr, nc = len(rows), len(rows[0])
    t = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr)).table
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = TEAL if i == 0 else (TEAL_XL if i == highlight else WHITE)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.margin_left = c.margin_right = Inches(0.12)
            c.margin_top = c.margin_bottom = Inches(0.05)
            tf = c.text_frame
            tf.word_wrap = True
            tf.text = ""
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j < center_from else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(v)
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.bold = i == 0 or i == highlight
            r.font.color.rgb = WHITE if i == 0 else INK
    return y + row_h * nr


def stat(x, y, w, h, value, label, color=TEAL):
    rect(x, y, w, h, WHITE, LINE, MSO_SHAPE.ROUNDED_RECTANGLE, 0.06)
    rect(x, y + 0.25, 0.12, h - 0.5, color)
    text(x + 0.35, y + 0.15, w - 0.5, 1.0, value, 54, color, True)
    text(x + 0.35, y + 1.1, w - 0.5, h - 1.2, label, 21, GREY, spacing=1.05)


# ====================================================================== nền và đầu poster
rect(0, 0, W, H, CREAM)
rect(0, 0, 0.45, H, TEAL)
s.shapes.add_picture(str(ROOT / "bao_cao" / "sgu_logo.png"), Inches(MX + 0.2), Inches(0.9), Inches(2.3))
text(MX + 2.85, 1.05, 14, 0.8, "TRƯỜNG ĐẠI HỌC SÀI GÒN", 40, TEAL, True)
text(MX + 2.85, 1.85, 14, 0.7, "Khoa Toán Ứng dụng  |  Môn Học sâu  |  Lớp DDU1231", 28, GREY)
text(W - MX - 6.5, 1.05, 6.5, 0.7, "ĐỒ ÁN CUỐI KỲ", 30, ORANGE, True, PP_ALIGN.RIGHT)
text(W - MX - 6.5, 1.75, 6.5, 0.7, "NHÓM 20", 30, ORANGE, True, PP_ALIGN.RIGHT)

text(MX + 0.2, 3.1, W - 2 * MX, 2.4,
     ["Nhận dạng hoạt động người", "từ cảm biến điện thoại bằng CNN-GRU"], 72, TEAL, True, spacing=1.0, before=0)
text(MX + 0.2, 5.45, W - 2 * MX, 0.7,
     "Đánh giá trên người dùng mới và vai trò của từng nhóm tín hiệu", 36, INK, italic=True)
text(MX + 0.2, 6.2, W - 2 * MX, 0.7,
     [[("Thực hiện: ", {"bold": True}), ("Phan Đồng Minh Quân 3123580038, Võ Minh Tiến 3123580053      ", {}),
       ("GVHD: ", {"bold": True}), ("TS. Đỗ Như Tài", {})]], 28, INK)
s.shapes.add_picture(str(WAVE), Inches(0.45), Inches(6.85), Inches(W - 0.45), Inches(1.1))

# ====================================================================== bốn con số chính
y0, sh = 8.05, 2.15
sw = (W - 2 * MX - 3 * 0.45) / 4
for i, (v, lab, c) in enumerate([
        ("30 người", "10.299 cửa sổ 2,56 giây; chia 16 huấn luyện, 5 xác thực, 9 kiểm tra", TEAL),
        ("0,919", "Macro-F1 của CNN-GRU trên 9 người chưa từng thấy khi huấn luyện", TEAL),
        ("−0,080", "Macro-F1 giảm khi bỏ ba kênh gia tốc toàn phần", ORANGE),
        ("15/15", "checkpoint được kiểm chứng độc lập, cho lại đúng kết quả", TEAL)]):
    stat(MX + i * (sw + 0.45), y0, sw, sh, v, lab, c)

TOP = y0 + sh + 0.55

# ====================================================================== cột trái
y = section(XL, TOP, "1", "Bài toán và câu hỏi nghiên cứu")
text(XL, y, CW, 2.9, ["Đầu vào là một cửa sổ 2,56 giây gồm 128 thời điểm × 9 kênh gia tốc và con quay. Đầu ra là một trong sáu hoạt động: "
     "đi bộ, lên cầu thang, xuống cầu thang, ngồi, đứng, nằm.",
     "Dữ liệu UCI HAR của 30 người được chia theo người, không ai xuất hiện ở hai tập. Chuẩn hóa bằng thống kê tập huấn luyện; "
     "tập kiểm tra chỉ mở sau khi đã khóa checkpoint."], 25)
y = table(XL, y + 3.0, CW, [
    ["RQ", "Câu hỏi", "So sánh"],
    ["RQ1", "GRU có giúp nhận dạng tốt hơn, kể cả khi số tham số gần bằng nhau?", "F − M0, F − M1"],
    ["RQ2a", "Ba kênh con quay đóng góp bao nhiêu?", "F − A1"],
    ["RQ2b", "Ba kênh gia tốc toàn phần đóng góp bao nhiêu?", "F − A2"]],
    [1.25, 6.35, 2.3], 22, row_h=0.78, center_from=2)
text(XL, y + 0.15, CW, 0.9, "Tiêu chí chốt trước khi huấn luyện: chênh lệch trung bình từ 0,01 và dương ở cả 3 seed.",
     22, GREY, italic=True)

y = section(XL, y + 1.2, "2", "Kiến trúc và mô hình đối chứng")
h = 3.8
picture("f04_kien_truc", XL, y, CW, h)
y = table(XL, y + h + 0.3, CW, [
    ["Mã", "Mô hình", "Tham số"],
    ["M0", "CNN 1D, lấy trung bình theo thời gian", "12.358"],
    ["M1", "CNN 1D thêm hai lớp 1×1, không hồi tiếp", "37.190"],
    ["F", "CNN 1D rồi GRU 64 chiều", "37.318"],
    ["A1", "F, che ba kênh con quay", "37.318"],
    ["A2", "F, che ba kênh gia tốc toàn phần", "37.318"]],
    [1.1, 6.8, 2.0], 22, highlight=3, row_h=0.56, center_from=2)
text(XL, y + 0.15, CW, 1.0, "Cùng lr 0,001 và dropout 0,3 chọn qua 12 lượt dò trên tập xác thực; mỗi cấu hình 3 seed 38, 53, 91. "
     "M1 lệch F 128 tham số để tách tác dụng của GRU khỏi quy mô mô hình.", 22, GREY, italic=True)
LEFT_END = y + 1.2

# ====================================================================== cột phải
y = section(XR, TOP, "3", "Kết quả trên 9 người kiểm tra")
h = 4.4
picture("f08_ket_qua_test", XR, y, CW, h)
y = y + h + 0.2
text(XR, y, CW, 1.3, [[("F đứng đầu với Macro-F1 0,9194 ± 0,0182", {"bold": True}),
                       (", hơn M1 0,008 và M0 0,014, nhưng thua cả hai ở seed 53 và chậm hơn M0 khoảng 5 lần "
                        "khi suy luận trên CPU.", {})]], 24)
y += 1.35

y = section(XR, y + 0.3, "4", "Ablation và huấn luyện lại")
y = table(XR, y, CW, [
    ["Chênh lệch", "Đợt chính", "Seed dương", "Huấn luyện lại", "Seed dương"],
    ["F − M0", "+0,014", "2/3", "+0,004", "3/3"],
    ["F − M1", "+0,008", "2/3", "−0,002", "1/3"],
    ["F − A1", "+0,021", "3/3", "+0,005", "1/3"],
    ["F − A2", "+0,080", "3/3", "+0,089", "3/3"]],
    [2.0, 1.85, 1.85, 2.35, 1.85], 22, highlight=4, row_h=0.58)
text(XR, y + 0.15, CW, 0.9, "Huấn luyện lại toàn bộ 27 lượt từ đầu: chỉ kết luận về gia tốc toàn phần giữ nguyên qua cả hai đợt.",
     22, GREY, italic=True)
y += 1.15

y = section(XR, y + 0.2, "5", "Phân tích lỗi")
side = 4.1
picture("f11_nham_lan_F", XR, y, side, side)
bullets(XR + side + 0.35, y + 0.1, CW - side - 0.35, side, [
    [("Ngồi và đứng", {"bold": True}), (" chiếm 444 trên 715 lỗi của F qua ba seed.", {})],
    [("Người 9 và 10", {"bold": True}), (" chiếm 63% số lỗi; khó khăn dồn vào số ít người có tư thế khác.", {})],
    [("Chỉ 1,7%", {"bold": True}), (" cửa sổ tĩnh bị nhận thành di chuyển.", {})]], 24, 14)
y += side + 0.4

RIGHT_END = y

# ====================================================================== kết luận, trải hết bề ngang
y = max(LEFT_END, RIGHT_END) + 0.25
rect(XL + 0.35, y + 0.08, 0.14, 0.72, TEAL)  # để thẳng cột với các mục khác
s.shapes._spTree.remove(s.shapes[-1]._element)
y = section(XL, y, "6", "Kết luận")
cw3 = (W - 2 * MX - 2 * 0.45) / 3
for k, (rq, verdict, col, desc) in enumerate([
        ("RQ1", "Chưa đạt", ORANGE, "F hơn đối chứng nhưng không ổn định qua seed, và chậm hơn M0."),
        ("RQ2a", "Chưa ổn định", GOLD, "Con quay đạt tiêu chí ở đợt chính, chỉ còn +0,005 khi huấn luyện lại."),
        ("RQ2b", "Đạt", TEAL, "Gia tốc toàn phần quan trọng nhất, nhất là để phân biệt ngồi và đứng.")]):
    x = MX + k * (cw3 + 0.45)
    rect(x, y, cw3, 1.65, WHITE, LINE, MSO_SHAPE.ROUNDED_RECTANGLE, 0.08)
    text(x + 0.3, y + 0.12, 1.5, 0.6, rq, 28, TEAL, True, anchor=MSO_ANCHOR.MIDDLE)
    rect(x + 1.8, y + 0.15, 2.7, 0.55, col, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.4)
    text(x + 1.8, y + 0.15, 2.7, 0.55, verdict, 22, WHITE, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    text(x + 0.3, y + 0.8, cw3 - 0.5, 0.8, desc, 21, INK, spacing=1.05)
END = y + 1.65

# ====================================================================== chân poster
assert END < H - 1.25, f"content overflows footer: {END:.2f}"
rect(0.45, H - 1.15, W - 0.45, 1.15, TEAL)
text(MX, H - 1.15, W - 2 * MX, 1.15,
     "Dữ liệu: UCI HAR, doi.org/10.24432/C54S4K     |     Mã nguồn: github.com/PhanDongMinhQuan/Hoc_sau_Repo_Nhom     |     Demo: Streamlit",
     22, WHITE, anchor=MSO_ANCHOR.MIDDLE, align=PP_ALIGN.CENTER)

prs.save(OUT)
WAVE.unlink()
print("saved", OUT.name, f"left {LEFT_END:.2f} right {RIGHT_END:.2f} end {END:.2f} of {H} in")
