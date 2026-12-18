"""Dựng bản nháp slide thuyết trình Nhóm 20 từ hình trong bao_cao/hinh.

Bản trình bày cuối đã dàn lại trong Slide_Nhom20.pptx. Sửa trực tiếp tệp này để giữ bố cục và hiệu ứng.
Chạy lại bản nháp từ thư mục PROJECT_CK:  python trinh_bay/tao_slide.py
"""
import math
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
OUT = ROOT / "trinh_bay" / "Slide_Nhom20_ban_nhap.pptx"
FONT = "Times New Roman"

CREAM = RGBColor(0xF7, 0xF3, 0xEA)
TEAL = RGBColor(0x0F, 0x5E, 0x63)
TEAL_L = RGBColor(0x5F, 0xA8, 0xA4)
TEAL_XL = RGBColor(0xDC, 0xEB, 0xE9)
ORANGE = RGBColor(0xC8, 0x55, 0x3D)
INK = RGBColor(0x1F, 0x29, 0x33)
GREY = RGBColor(0x6B, 0x74, 0x7D)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LINE = RGBColor(0xD9, 0xD3, 0xC4)

W, H = 13.333, 7.5

# Số liệu phần bổ sung đọc từ CSV trong experiments/, không gõ tay
import csv as _csv
def _rows(rel):
    with open(ROOT / "experiments" / rel, encoding="utf-8-sig", newline="") as f_:
        return list(_csv.DictReader(f_))
def num(x, d=3, sign=False):
    x = float(x)
    s_ = f"{abs(x):.{d}f}".replace(".", ",")
    return ("+" if x >= 0 else "−") + s_ if sign else ("−" + s_ if x < 0 else s_)
BL = {r_["model"]: r_ for r_ in _rows("baseline_co_dien/ket_qua_test.csv")}
CMP = {r_["comparison"]: r_ for r_ in _rows("bo_sung_cpu/test/paired_bootstrap.csv")}
SEEDS5 = [k_[5:] for k_ in CMP["F-A1"] if k_.startswith("seed_")]
pos = lambda c_: f"{sum(float(CMP[c_]['seed_' + s_]) > 0 for s_ in SEEDS5)}/{len(SEEDS5)}"
F_MAIN_TEST = 0.9194


# ------------------------------------------------------------------ họa tiết sóng tín hiệu
def make_wave(path, seed=4):
    rng = np.random.default_rng(seed)
    fig = plt.figure(figsize=(13.333, 0.7), dpi=200)
    ax = fig.add_axes([0, 0, 1, 1])
    x = np.linspace(0, 13.333, 1600)
    for k, (amp, alpha, lw) in enumerate(((0.22, 0.55, 1.4), (0.14, 0.35, 1.0), (0.08, 0.25, 0.8))):
        y = 0.35 + amp * (np.sin(x * (2.1 + k * 0.7) + k) * np.exp(-((x - 3 - 4 * k) % 13) / 9)
                          + 0.4 * np.sin(x * 7.3 + k * 2)) + rng.normal(0, 0.008, x.size)
        ax.plot(x, y, color="#5FA8A4", alpha=alpha, lw=lw)
    ax.set_xlim(0, 13.333)
    ax.set_ylim(0, 0.7)
    ax.axis("off")
    fig.savefig(path, transparent=True)
    plt.close(fig)


WAVE = ROOT / "trinh_bay" / "_song.png"
make_wave(WAVE)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
BLANK = prs.slide_layouts[6]
page = 0


def rect(slide, x, y, w, h, fill, line=None, shape=MSO_SHAPE.RECTANGLE, radius=None):
    s = slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid()
    s.fill.fore_color.rgb = fill
    if line is None:
        s.line.fill.background()
    else:
        s.line.color.rgb = line
        s.line.width = Pt(0.75)
    s.shadow.inherit = False
    if radius is not None and shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = radius
    return s


def text(slide, x, y, w, h, runs, size=20, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False, spacing=1.1):
    """runs: chuỗi, hoặc danh sách đoạn; mỗi đoạn là chuỗi hoặc danh sách (chữ, tùy chọn)."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Inches(0.04))
    paras = [runs] if isinstance(runs, str) else runs
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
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
        if i:
            p.space_before = Pt(o.get("before", 8) if parts else 8)
    return tb


def bullets(slide, x, y, w, h, items, size=20, color=INK, gap=10):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_before = Pt(0 if i == 0 else gap)
        p.line_spacing = 1.1
        r = p.add_run()
        r.text = "■  "
        r.font.size = Pt(size - 8)
        r.font.color.rgb = TEAL_L
        r.font.name = FONT
        parts = [it] if isinstance(it, str) else it
        for part in parts:
            t, o = (part, {}) if isinstance(part, str) else part
            r = p.add_run()
            r.text = t
            r.font.name = FONT
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", False)
            r.font.color.rgb = o.get("color", color)
    return tb


def picture(slide, name, x, y, w, h, card=True, pad=0.12):
    path = FIG / f"{name}.png" if not str(name).endswith(".png") else Path(name)
    iw, ih = Image.open(path).size
    if card:
        rect(slide, x, y, w, h, WHITE, LINE, MSO_SHAPE.ROUNDED_RECTANGLE, 0.03)
        x, y, w, h = x + pad, y + pad, w - 2 * pad, h - 2 * pad
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    return slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2),
                                    Inches(pw), Inches(ph))


def notes(slide, s):
    slide.notes_slide.notes_text_frame.text = s


def new_slide(title=None, kicker=None, wave=True, number=True):
    global page
    page += 1
    s = prs.slides.add_slide(BLANK)
    rect(s, 0, 0, W, H, CREAM)
    if wave:
        s.shapes.add_picture(str(WAVE), 0, Inches(H - 0.7), Inches(W), Inches(0.7))
    if title:
        rect(s, 0.6, 0.55, 0.09, 0.62 if kicker is None else 0.95, TEAL)
        y = 0.5
        if kicker:
            text(s, 0.85, 0.45, 9, 0.4, kicker.upper(), 14, ORANGE, True)
            y = 0.78
        text(s, 0.85, y, 11.6, 0.7, title, 32, TEAL, True)
    if number:
        text(s, W - 1.3, H - 0.55, 0.8, 0.35, str(page), 14, GREY, align=PP_ALIGN.RIGHT)
    return s


def stat(slide, x, y, w, value, label, color=TEAL, vsize=44, lsize=16, h=1.55, inline=False):
    rect(slide, x, y, w, h, WHITE, LINE, MSO_SHAPE.ROUNDED_RECTANGLE, 0.06)
    rect(slide, x, y + 0.18, 0.07, h - 0.36, color)
    if inline:
        text(slide, x + 0.25, y, 1.3, h, value, vsize, color, True, anchor=MSO_ANCHOR.MIDDLE)
        text(slide, x + 1.55, y, w - 1.7, h, label, lsize + 2, INK, anchor=MSO_ANCHOR.MIDDLE)
        return
    vh = vsize / 72 * 1.25
    text(slide, x + 0.2, y + 0.1, w - 0.3, vh, value, vsize, color, True)
    text(slide, x + 0.2, y + 0.1 + vh, w - 0.3, h - vh - 0.15, label, lsize, GREY)


def table(slide, x, y, w, rows, col_w, size=18, head_fill=TEAL, highlight=None, row_h=0.5):
    nr, nc = len(rows), len(rows[0])
    shp = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    t = shp.table
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.fill.solid()
            if i == 0:
                c.fill.fore_color.rgb = head_fill
            elif highlight is not None and i == highlight:
                c.fill.fore_color.rgb = TEAL_XL
            else:
                c.fill.fore_color.rgb = WHITE
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.margin_left = c.margin_right = Inches(0.1)
            tf = c.text_frame
            tf.text = ""
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(v)
            r.font.name = FONT
            r.font.size = Pt(size)
            r.font.bold = i == 0 or (highlight is not None and i == highlight)
            r.font.color.rgb = WHITE if i == 0 else INK
    return t


# ====================================================================== 1. Bìa
s = new_slide(wave=False, number=False)
rect(s, 0, 0, 0.35, H, TEAL)
s.shapes.add_picture(str(WAVE), Inches(0.35), Inches(H - 1.2), Inches(W - 0.35), Inches(0.7))
s.shapes.add_picture(str(ROOT / "bao_cao" / "sgu_logo.png"), Inches(1.0), Inches(0.7), Inches(1.15))
text(s, 2.35, 0.78, 8, 1.0, [[("TRƯỜNG ĐẠI HỌC SÀI GÒN", {"bold": True, "color": TEAL})],
                             [("Khoa Toán Ứng dụng  |  Môn Học sâu", {"size": 18, "color": GREY})]], 20)
text(s, 1.0, 2.25, 11.5, 0.5, "ĐỒ ÁN CUỐI KỲ", 18, ORANGE, True)
text(s, 1.0, 2.7, 11.5, 1.9, [["Nhận dạng hoạt động người"], ["từ cảm biến điện thoại bằng CNN-GRU"]],
     44, TEAL, True, spacing=1.0)
text(s, 1.0, 4.45, 11.5, 0.5, "Đánh giá trên người dùng mới và vai trò của từng nhóm tín hiệu", 22, INK, italic=True)
rect(s, 1.0, 5.2, 4.5, 0.03, TEAL_L)
text(s, 1.0, 5.35, 6.5, 1.2, [[("Nhóm 20: ", {"bold": True}), "Phan Đồng Minh Quân, Võ Minh Tiến"],
                              [("GVHD: ", {"bold": True}), "TS. Đỗ Như Tài    ", ("Lớp: ", {"bold": True}), "DDU1231"]], 20)
text(s, 8.6, 5.75, 4.2, 0.5, "TP. Hồ Chí Minh, 12/2026", 18, GREY, align=PP_ALIGN.RIGHT)
notes(s, "Nhóm 20 xin trình bày đề tài nhận dạng hoạt động người từ cảm biến điện thoại bằng CNN-GRU.")

# ====================================================================== 2. Tình huống mở đầu
s = new_slide()
text(s, 1.2, 2.3, 10.9, 1.2, "Đứng hay ngồi?", 44, TEAL, True, PP_ALIGN.CENTER)
text(s, 1.2, 3.5, 10.9, 0.9, "Cặp hoạt động này chiếm 444 trong 715 lỗi của CNN-GRU.", 23, INK, align=PP_ALIGN.CENTER)
rect(s, 6.0, 4.55, 1.33, 0.04, ORANGE)
notes(s, "Điện thoại ở hông có thể ghi được hai tín hiệu rất giống nhau khi người dùng đứng yên hoặc ngồi. Trong 715 lượt dự đoán sai của CNN-GRU gộp ba seed, 444 lượt thuộc cặp này. Nhóm muốn biết liệu thêm GRU hoặc giữ từng nhóm tín hiệu có giúp mô hình nhận ra hoạt động của người mới hay không.")

# ====================================================================== 3. Bài toán
s = new_slide("Nhận dạng hoạt động của người dùng mới", "Bài toán")
picture(s, "f03_tin_hieu_mau", 0.6, 1.75, 8.3, 3.6)
bx = 9.2
for i, (a, b) in enumerate((("Đầu vào", "9 kênh × 128 điểm\n2,56 giây, 50 Hz"), ("Đầu ra", "1 trong 6 hoạt động"))):
    y = 1.8 + i * 1.75
    rect(s, bx, y, 3.55, 1.45, WHITE, LINE, MSO_SHAPE.ROUNDED_RECTANGLE, 0.06)
    text(s, bx + 0.25, y + 0.12, 3.1, 0.4, a.upper(), 14, ORANGE, True)
    text(s, bx + 0.25, y + 0.5, 3.1, 0.9, b, 20, INK)
rect(s, 0.6, 5.65, 12.15, 0.85, TEAL, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.12)
text(s, 0.9, 5.65, 11.6, 0.85, "Người dùng trong tập kiểm tra không xuất hiện khi huấn luyện",
     22, WHITE, True, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Đầu vào là một đoạn tín hiệu dài 2,56 giây từ gia tốc kế và con quay của điện thoại đeo ở hông, gồm 9 kênh, mỗi kênh 128 điểm. "
         "Đầu ra là một trong sáu hoạt động. Nhìn hình có thể thấy ba hoạt động di chuyển dao động rất rõ, còn ngồi, đứng, nằm thì gần như phẳng. "
         "Điểm nhóm đặt trọng tâm là người mới: nếu chia dữ liệu ngẫu nhiên, các đoạn chồng lấp của cùng một người rơi vào cả hai tập và điểm số sẽ cao hơn thực tế. "
         "Vì vậy mọi kết quả nhóm báo cáo đều đo trên những người mà mô hình chưa từng thấy.")

# ====================================================================== 4. Câu hỏi nghiên cứu
s = new_slide("Hai câu hỏi nghiên cứu", "Mục tiêu")
cards = (("RQ1", "Thêm GRU sau CNN có giúp nhận dạng người mới tốt hơn, kể cả khi số tham số gần bằng nhau?", "F so với M0 và M1"),
         ("RQ2a", "Ba kênh con quay đóng góp bao nhiêu?", "F so với A1, mô hình bỏ con quay"),
         ("RQ2b", "Ba kênh gia tốc toàn phần đóng góp bao nhiêu?", "F so với A2, mô hình bỏ gia tốc toàn phần"))
for i, (k, q, c) in enumerate(cards):
    x = 0.6 + i * 4.1
    rect(s, x, 1.85, 3.85, 3.3, WHITE, LINE, MSO_SHAPE.ROUNDED_RECTANGLE, 0.05)
    rect(s, x, 1.85, 3.85, 0.1, TEAL if i == 0 else TEAL_L)
    text(s, x + 0.3, 2.1, 3.3, 0.6, k, 30, TEAL, True)
    text(s, x + 0.3, 2.8, 3.3, 1.6, q, 20, INK)
    text(s, x + 0.3, 4.5, 3.3, 0.5, c, 16, GREY, italic=True)
rect(s, 0.6, 5.45, 12.15, 1.05, TEAL_XL, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
text(s, 0.9, 5.45, 11.6, 1.05, [[("Tiêu chí chốt trước khi huấn luyện:  ", {"bold": True, "color": TEAL}),
                                 "chênh lệch Macro-F1 trung bình ≥ 0,01 và dương ở cả 3 seed"]],
     20, INK, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Nhóm đặt ra hai câu hỏi. Câu thứ nhất: thêm khối GRU sau bộ trích xuất CNN có thật sự giúp ích không, và lợi ích đó còn không khi so với một mô hình có cùng số tham số. "
         "Câu thứ hai tách làm hai: con quay đóng góp bao nhiêu, và gia tốc toàn phần đóng góp bao nhiêu. "
         "Tiêu chí kết luận được chốt trong đề cương trước khi chạy: mô hình phải hơn ít nhất 0,01 Macro-F1 và phải hơn ở cả ba seed, để tránh trường hợp thắng nhờ một lần khởi tạo may mắn.")

# ====================================================================== 5. Dữ liệu
s = new_slide("Mỗi người chỉ thuộc một tập dữ liệu", "Dữ liệu UCI HAR")
picture(s, "f02_cua_so_theo_nguoi", 0.6, 1.75, 8.2, 3.75)
for i, (v, l, c) in enumerate((("16", "người huấn luyện", TEAL), ("5", "người xác thực", TEAL_L), ("9", "người kiểm tra", ORANGE))):
    stat(s, 9.1, 1.75 + i * 1.3, 3.65, v, l, c, 36, 16, 1.15, inline=True)
rect(s, 0.6, 5.75, 12.15, 0.75, WHITE, LINE, MSO_SHAPE.ROUNDED_RECTANGLE, 0.1)
text(s, 0.9, 5.75, 11.6, 0.75, [[("0 cặp", {"bold": True, "color": TEAL}),
                                 " cửa sổ chồng lấp giữa các tập  |  10.299 cửa sổ, 6 lớp gần cân bằng"]],
     20, INK, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Bộ UCI HAR có 30 người. Nhóm giữ nguyên 9 người của tập test chính thức, 21 người còn lại chia thành 16 người huấn luyện và 5 người xác thực, chia theo mã người. "
         "Để chắc không có rò rỉ, nhóm so nửa cuối mỗi cửa sổ với nửa đầu mọi cửa sổ ở tập khác, kết quả là không có cặp nào trùng. "
         "Tập kiểm tra được khóa lại, không dùng để chọn bất cứ thứ gì cho đến khi các checkpoint đã chốt.")

# ====================================================================== 6. Kiến trúc
s = new_slide("Năm cấu hình để so sánh kiến trúc và tín hiệu", "Phương pháp")
picture(s, "f04_kien_truc", 0.6, 1.75, 12.15, 3.95)
rect(s, 0.6, 5.85, 12.15, 0.7, TEAL_XL, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
text(s, 0.9, 5.85, 11.6, 0.7, "M1 có 37.190 tham số, F có 37.318. Hai mô hình chỉ chênh 128 tham số.", 18, INK, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Cả năm cấu hình dùng chung hai lớp tích chập một chiều phía trước và một lớp phân loại phía sau. "
         "M0 chỉ lấy trung bình theo thời gian, rất gọn, khoảng 12 nghìn tham số. F thay bước lấy trung bình bằng một lớp GRU. "
         "Nhưng F nhiều tham số hơn M0 gấp ba lần, nên nếu F thắng thì chưa biết là nhờ GRU hay nhờ to hơn. Vì vậy nhóm thêm M1: không có hồi tiếp nhưng có số tham số gần bằng F, chỉ lệch 128. "
         "Hai biến thể A1 và A2 giữ nguyên kiến trúc F, chỉ đặt ba kênh con quay hoặc ba kênh gia tốc toàn phần về 0.")

# ====================================================================== 7. Thiết kế thí nghiệm
s = new_slide("Chọn siêu tham số trên năm người xác thực", "Thiết kế thí nghiệm")
picture(s, "f05_pilot", 0.6, 1.75, 7.6, 3.4)
bullets(s, 8.55, 1.85, 4.3, 3.6, [
    [("12 lượt dò", {"bold": True}), " chọn lr 0,001, dropout 0,3"],
    [("3 seed", {"bold": True}), ": 38, 53, 91 cho mỗi cấu hình"],
    [("Dừng sớm", {"bold": True}), " theo Macro-F1 xác thực"],
    [("Bootstrap", {"bold": True}), " 2.000 lần theo người"]], 20)
rect(s, 0.6, 5.5, 12.15, 1.0, WHITE, LINE, MSO_SHAPE.ROUNDED_RECTANGLE, 0.08)
text(s, 0.9, 5.5, 11.6, 1.0, [[("15 lượt chính + 12 lượt dò", {"bold": True, "color": TEAL}),
                               ", rồi huấn luyện lại toàn bộ 27 lượt để kiểm tra độ ổn định"]], 20, INK, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Để công bằng, ba kiến trúc nhận cùng ngân sách dò: bốn tổ hợp tốc độ học và dropout, mỗi kiến trúc một lượt. "
         "Tổ hợp tốt nhất là tốc độ học 0,001 và dropout 0,3, nhưng chỉ hơn tổ hợp thứ hai khoảng 0,0005, nên nhóm chỉ dùng nó làm quy tắc chọn chung cho mọi mô hình. "
         "Sau đó mỗi cấu hình chạy ba seed. Ngoài ra nhóm còn huấn luyện lại toàn bộ để xem kết luận có đổi không. Sau đây bạn Tiến sẽ trình bày kết quả.")

# ====================================================================== 8. Huấn luyện
s = new_slide("A2 đạt điểm xác thực cao nhất ở epoch 43–56", "Quá trình huấn luyện")
picture(s, "f06_duong_hoc", 0.6, 1.8, 12.15, 3.4)
stat(s, 0.6, 5.35, 3.9, "Epoch 2 – 3", "M0 và M1 đạt đỉnh xác thực", TEAL, 30, 16, 1.2)
stat(s, 4.72, 5.35, 3.9, "Epoch 2 – 19", "F và A1", TEAL_L, 30, 16, 1.2)
stat(s, 8.85, 5.35, 3.9, "Epoch 43 – 56", "A2, một lượt chạy hết 60 epoch", ORANGE, 30, 16, 1.2)
notes(s, "Đây là đường Macro-F1 trên tập xác thực của 15 lượt chính, chấm đen là epoch được chọn. "
         "M0 và M1 đạt đỉnh rất sớm, chỉ ở epoch hai hoặc ba. F và A1 cần nhiều epoch hơn. "
         "A2, tức là bỏ gia tốc toàn phần, học chậm hẳn, và có một lượt chạy hết trần 60 epoch, nên A2 có thể chưa hội tụ hết. Nhóm kiểm tra lại điểm này ở phần bổ sung với trần 100 epoch.")

# ====================================================================== 9. Kết quả test
s = new_slide("CNN-GRU dẫn đầu đợt chính với Macro-F1 0,919", "Kết quả trên 9 người kiểm tra")
stat(s, 0.6, 1.8, 2.75, "0,919", "F  CNN-GRU", TEAL, 40)
stat(s, 0.6, 3.5, 2.75, "0,911", "M1  cùng quy mô", TEAL_L, 40)
stat(s, 0.6, 5.2, 2.75, "0,905", "M0  CNN gọn", GREY, 40)
picture(s, "f08_ket_qua_test", 3.65, 1.8, 9.1, 4.95)
notes(s, "Trên 2.947 cửa sổ của chín người kiểm tra, F đạt Macro-F1 0,919, cao nhất. M1 đạt 0,911 và M0 đạt 0,905. "
         "Nhưng khoảng cách rất nhỏ. Nhìn từng chấm trên hình là từng seed: ở seed 53, F thua cả M0 lẫn M1. "
         "Cột nhạt bên cạnh là đợt huấn luyện lại, ở đó F còn thấp hơn M1.")

# ====================================================================== 10. Đảo thứ hạng
s = new_slide("M0 và F đổi thứ hạng khi đánh giá trên người mới", "Xác thực và kiểm tra")
table(s, 0.6, 1.95, 7.6, [["Mô hình", "Xác thực, 5 người", "Hạng", "Kiểm tra, 9 người", "Hạng"],
                          ["M0 CNN-GAP", "0,982", "1", "0,905", "3"],
                          ["M1 CNN-MLP-GAP", "0,977", "2", "0,911", "2"],
                          ["F CNN-GRU", "0,955", "3", "0,919", "1"]],
      [2.25, 1.7, 0.95, 1.7, 1.0], 18, row_h=0.75)
rect(s, 8.6, 1.95, 4.15, 3.0, WHITE, LINE, MSO_SHAPE.ROUNDED_RECTANGLE, 0.05)
text(s, 8.85, 2.1, 3.7, 0.5, "MỨC GIẢM", 14, ORANGE, True)
text(s, 8.85, 2.55, 3.7, 2.3, [[("M0  ", {"bold": True}), "−0,077"], [("M1  ", {"bold": True}), "−0,066"],
                               [("F    ", {"bold": True}), "−0,035"]], 26, INK)
rect(s, 0.6, 5.35, 12.15, 1.15, TEAL_XL, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
text(s, 0.9, 5.35, 11.6, 1.15, "Trong ba kiến trúc đủ 9 kênh, M0 giảm 0,077 Macro-F1 từ xác thực sang kiểm tra. F giảm 0,035.",
     20, INK, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Bảng xếp hạng dùng điểm trung bình ba seed của ba kiến trúc đủ chín kênh. Tập xác thực có năm người, tập kiểm tra có chín người khác. Mức giảm cho thấy kết quả phụ thuộc vào nhóm người được đánh giá. Để kiểm tra độ ổn định của xếp hạng, cần thêm các cách chia theo người.")

# ====================================================================== 11. Ablation
s = new_slide("Bỏ gia tốc toàn phần làm Macro-F1 giảm 0,08", "Ablation")
picture(s, "f09_chenh_lech", 0.6, 1.8, 7.9, 4.75)
stat(s, 8.8, 1.8, 3.95, "+0,080", "F − A2, dương cả 3 seed, lặp lại khi huấn luyện lại", ORANGE, 40, 15, 1.55)
stat(s, 8.8, 3.5, 3.95, "+0,021", "F − A1, chỉ còn +0,005 khi huấn luyện lại", TEAL_L, 40, 15, 1.55)
stat(s, 8.8, 5.2, 3.95, "+0,008", "F − M1, khoảng tin cậy chứa 0", GREY, 40, 15, 1.35)
notes(s, "Hình này là chênh lệch của F so với từng đối chứng, kèm khoảng bootstrap 95% theo người, màu xanh đậm là đợt chính, màu cam là đợt huấn luyện lại. "
         "Bỏ gia tốc toàn phần làm Macro-F1 giảm 0,08, dương ở mọi seed và lặp lại gần như y hệt ở đợt thứ hai. Đây là kết quả chắc nhất của nhóm. "
         "Bỏ con quay giảm 0,02 ở đợt chính nhưng chỉ còn 0,005 ở đợt sau. Còn lợi thế của F so với M1 thì khoảng tin cậy chứa 0.")

# ====================================================================== 12. F1 theo lớp
s = new_slide("Gia tốc toàn phần cần cho tư thế tĩnh", "F1 theo hoạt động")
picture(s, "f10_f1_theo_lop", 0.6, 1.8, 8.3, 4.75)
for i, (a, b, c) in enumerate((("Ngồi", "0,83 → 0,58", ORANGE), ("Đứng", "0,86 → 0,73", ORANGE), ("Lên cầu thang", "0,93 → 0,96", TEAL))):
    y = 1.8 + i * 1.3
    rect(s, 9.2, y, 3.55, 1.1, WHITE, LINE, MSO_SHAPE.ROUNDED_RECTANGLE, 0.06)
    text(s, 9.45, y + 0.08, 3.1, 0.4, a, 16, GREY)
    text(s, 9.45, y + 0.42, 3.1, 0.6, b, 26, c, True)
text(s, 9.2, 5.75, 3.6, 0.8, "So sánh F với A2", 16, GREY, italic=True)
notes(s, "Khi che gia tốc toàn phần, F1 của lớp ngồi giảm từ 0,83 xuống 0,58 và lớp đứng từ 0,86 xuống 0,73. Lên cầu thang lại tăng nhẹ. Một giả thuyết là thành phần trọng trường cung cấp thông tin về hướng điện thoại khi người dùng ít chuyển động. Phép che ở đây tác động lên cả nhóm kênh.")

# ====================================================================== 13. Lỗi
s = new_slide("Ngồi và đứng chiếm 62% lỗi của CNN-GRU", "Phân tích lỗi")
picture(s, "f11_nham_lan_F", 0.6, 1.8, 4.9, 4.75)
picture(s, "f14_vi_du_loi", 5.75, 1.8, 7.0, 2.75)
rect(s, 5.75, 4.8, 3.35, 1.75, WHITE, LINE, MSO_SHAPE.ROUNDED_RECTANGLE, 0.06)
text(s, 5.95, 4.9, 3.0, 0.9, "15,7%", 36, ORANGE, True)
text(s, 5.95, 5.75, 3.0, 0.7, "cửa sổ đứng bị nhận là ngồi", 16, GREY)
rect(s, 9.4, 4.8, 3.35, 1.75, WHITE, LINE, MSO_SHAPE.ROUNDED_RECTANGLE, 0.06)
text(s, 9.6, 4.9, 3.0, 0.9, "13,1%", 36, ORANGE, True)
text(s, 9.6, 5.75, 3.0, 0.7, "cửa sổ ngồi bị nhận là đứng", 16, GREY)
notes(s, "Ma trận gộp dự đoán của ba seed. Có 444 lượt nhầm giữa ngồi và đứng. Hai cửa sổ bên phải cùng có nhãn đứng. Dòng 305 bị dự đoán sai ở hai seed, dòng 1 đúng cả ba. Trục y và z có mức khác nhau. Cần dữ liệu bổ sung để xác nhận nguyên nhân.")

# ====================================================================== 14. Theo người
s = new_slide("Hai người chiếm 448 trong 715 lỗi của CNN-GRU", "Kết quả theo từng người")
picture(s, "f17_loi_nguoi_9_10", 0.6, 1.8, 8.6, 4.75)
stat(s, 9.5, 1.8, 3.25, "63%", "số lỗi thuộc người 9 và 10", ORANGE, 48, 16, 1.75)
stat(s, 9.5, 3.75, 3.25, "20%", "số cửa sổ thuộc hai người này", GREY, 48, 16, 1.75)
text(s, 9.5, 5.7, 3.3, 0.9, "Gộp 3 seed của F trên 2.947 cửa sổ.", 16, INK, italic=True)
notes(s, "Hai người đóng góp 582 trong 2.947 cửa sổ kiểm tra. Ở người 9, 120 lượt đứng bị nhận thành ngồi. Ở người 10, ngoài 117 lỗi giữa ngồi và đứng, có 65 lượt lên cầu thang bị nhận thành xuống cầu thang. Mỗi cửa sổ được dự đoán ba lần. Nguồn số liệu là experiments/phan_tich_bo_sung/loi_theo_nguoi.csv.")

# ====================================================================== 15. Chi phí
s = new_slide("CNN-GRU mất gấp 5 lần thời gian của CNN-GAP", "Chất lượng và chi phí")
picture(s, "f13_chat_luong_do_tre", 0.6, 1.8, 7.9, 4.75)
table(s, 8.8, 1.8, 3.95, [["Mô hình", "Trễ p50"], ["M0", "0,42 ms"], ["M1", "0,54 ms"], ["F", "2,14 ms"]],
      [1.75, 2.2], 20, highlight=3, row_h=0.6)
text(s, 8.8, 4.45, 3.95, 2.0, "CPU một luồng, batch 1. GRU phải xử lý 64 bước nối tiếp, còn lấy trung bình thì làm song song.", 18, INK)
notes(s, "Về chi phí, F mất khoảng 2,1 mili giây cho một cửa sổ trên CPU, chậm hơn M0 khoảng 5 lần và hơn M1 khoảng 4 lần, vì GRU phải chạy tuần tự qua 64 bước. "
         "2 mili giây cho một đoạn tín hiệu dài 2,56 giây thì vẫn rất nhanh. Nhưng với mức tăng Macro-F1 chưa ổn định, nếu tài nguyên hạn chế thì M0 vẫn là lựa chọn hợp lý.")

# ====================================================================== 16. Độ ổn định
s = new_slide("Bỏ gia tốc toàn phần làm giảm điểm ở cả hai đợt", "Huấn luyện lại và kiểm chứng")
table(s, 0.6, 1.85, 7.9, [["Chênh lệch", "Đợt chính", "Seed dương", "Huấn luyện lại", "Seed dương"],
                          ["F − M0", "+0,014", "2/3", "+0,004", "3/3"],
                          ["F − M1", "+0,008", "2/3", "−0,002", "1/3"],
                          ["F − A1", "+0,021", "3/3", "+0,005", "1/3"],
                          ["F − A2", "+0,080", "3/3", "+0,089", "3/3"]],
      [1.55, 1.5, 1.45, 1.95, 1.45], 17, highlight=4, row_h=0.68)
for i, (v, l) in enumerate((("45/45", "checkpoint khớp SHA-256. Cả 132.615 dự đoán đều khớp."), ("22/22", "kiểm thử đạt"))):
    stat(s, 8.85, 1.85 + i * 1.8, 3.9, v, l, TEAL, 40, 15, 1.6)
rect(s, 0.6, 5.55, 12.15, 0.95, TEAL_XL, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
text(s, 0.9, 5.55, 11.6, 0.95, "F hơn A2 ở cả 3 seed trong hai đợt GPU. Chênh lệch giữa F và M1 đổi dấu.", 18, INK, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Nhóm chạy lại 12 lượt dò và 15 lượt chính trên GPU. Chỉ F so với A2 đạt tiêu chí đăng ký ở cả hai đợt. Riêng bước kiểm chứng nạp 15 checkpoint chính, 25 checkpoint CPU và 5 checkpoint A3 bằng mô hình cài đặt độc lập. Tất cả 132.615 dự đoán khớp từng dòng. Cả 22 kiểm thử đều đạt.")

# ====================================================================== 16b. Bổ sung CPU
s = new_slide("F và M1 gần như ngang điểm qua 5 seed", "BỔ SUNG TRÊN CPU SAU KHI MỞ TẬP KIỂM TRA")
table(s, 0.6, 1.85, 7.9, [["Chênh lệch", "Δ trung bình", "Bootstrap 95%", "Seed dương"],
                          *[[f"F − {v_}", num(CMP["F-" + v_]["delta"], 3, True),
                             f'[{num(CMP["F-" + v_]["lower95"], 3, True)}; {num(CMP["F-" + v_]["upper95"], 3, True)}]', pos("F-" + v_)]
                            for v_ in ("M0", "M1", "A1", "A2")]],
      [1.6, 1.9, 2.75, 1.65], 18, highlight=4, row_h=0.68)
stat(s, 8.85, 1.85, 3.9, "30/30", "lượt CPU khớp trọng số khi chạy lại, gồm 5 lượt A3", TEAL, 32, 15, 1.6)
stat(s, 8.85, 3.65, 3.9, "+0,0136", "F − A3 khi che gia tốc cơ thể, dương ở cả 5 seed", TEAL, 40, 15, 1.6)
rect(s, 0.6, 5.55, 12.15, 0.95, TEAL_XL, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
text(s, 0.9, 5.55, 11.6, 0.95, "A3 là phân tích khám phá. Khoảng bootstrap 95% theo người của F − A3 từ +0,0020 đến +0,0262.", 18, INK, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Sau khi mở test, nhóm chạy 25 lượt CPU với năm seed và trần 100 epoch. F và M1 chênh −0,0006. Cả A1 và A2 có một seed âm là 91. So sánh trong cùng log A2 cho thấy hai seed đạt đỉnh sau epoch 60. Khác biệt giữa các đợt còn liên quan đến môi trường và tập seed. Nhóm huấn luyện thêm A3, che gia tốc cơ thể, trên cùng năm seed. F đạt 0,9112 và A3 đạt 0,8976. F1 giảm nhiều nhất khi đi bộ, khoảng 0,0413. Cả 30 lượt CPU đã được chạy lại với mã băm trùng khớp. Xem experiments/ablation_a3/test/paired_bootstrap.csv.")

# ====================================================================== 17. Demo
s = new_slide("Cùng một cửa sổ, hai mô hình dự đoán khác nhau", undefined)
picture(s, "f15_demo", 0.6, 1.75, 7.8, 4.85)
text(s, 8.66, 1.74, 4.1, 3.7, ["Tám mẫu xác thực và tùy chọn tải CSV 128 × 9.","Mẫu 4838 có nhãn thật là lên cầu thang.","CNN-GAP nhận đúng với điểm 49,7%. CNN-GRU chọn đi bộ với điểm 99,6%."], 18, INK)
rect(s, 8.7, 5.5, 4.05, 1.1, WHITE, LINE, MSO_SHAPE.ROUNDED_RECTANGLE, 0.06)
text(s, 8.82, 5.53, 3.8, 1.04, "Điểm softmax cao vẫn có thể đi kèm dự đoán sai.", 17, TEAL, True, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Chọn dòng 4838 của người 23 trong tập xác thực. M0 seed 91 đã được chọn trước khi mở test. F seed 38 có điểm xác thực cao nhất trong các lượt F chính. Hai mô hình dùng cùng thống kê chuẩn hóa train. Thử tiếp dòng 4695, cả hai cùng đoán ngồi khi nhãn là đứng. Mẫu CSV riêng chỉ chứa tín hiệu. Video dự phòng nằm tại demo/Demo_Nhom20.mp4.")

# ====================================================================== 17b. Baseline cổ điển
s = new_slide("SVM trên 561 đặc trưng vẫn cao hơn F", "Bổ sung: baseline học máy cổ điển")
table(s, 0.6, 1.85, 7.6, [["Mô hình", "Macro-F1 test", "Lỗi ngồi, đứng"],
                          *[[n_, num(BL[m_]["test_macro_f1"]), BL[m_]["sit_stand_errors"]] for m_, n_ in
                            (("LogReg", "Logistic Regression"), ("LinearSVM", "SVM tuyến tính"), ("RBF-SVM", "SVM RBF"))],
                          ["F CNN-GRU, 3 seed", num(F_MAIN_TEST), "148"]],
      [3.2, 2.3, 2.1], 19, highlight=2, row_h=0.66)
stat(s, 8.6, 1.85, 4.15, num(float(BL["LinearSVM"]["test_macro_f1"]) - F_MAIN_TEST, 3, True), "SVM tuyến tính hơn F, cùng cách chia theo người", ORANGE, 44, 16, 1.6)
text(s, 8.6, 3.65, 4.15, 1.75, "UCI cung cấp sẵn 561 đặc trưng, gồm cả góc giữa trọng trường và các trục điện thoại.", 17, INK)
rect(s, 0.6, 5.55, 12.15, 0.95, TEAL_XL, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
text(s, 0.9, 5.55, 11.6, 0.95, [[("Chưa tính chi phí tạo đặc trưng: ", {"bold": True, "color": TEAL}),
                                 "lọc tín hiệu và biến đổi Fourier do tác giả bộ dữ liệu làm sẵn"]], 19, INK, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Cùng chia theo người, ba phương pháp cổ điển sử dụng 561 đặc trưng UCI tính sẵn. SVM tuyến tính đạt 0,9566, cao hơn F khoảng 0,0372. Có 74 lỗi ngồi và đứng so với trung bình 148 lỗi mỗi seed của F. Hai quy trình dùng đầu vào khác nhau. Độ trễ SVM chỉ tính bước phân loại. Xem experiments/baseline_co_dien/ket_qua_test.csv.")

# ====================================================================== 17c. Saliency
s = new_slide("Gia tốc toàn phần nổi bật ở ba tư thế tĩnh", "ĐỘ NHẠY CỦA CNN-GRU")
picture(s, "f16_saliency", 0.6, 1.8, 8.7, 3.55)
for i, (v, l, color) in enumerate((("87%", "saliency ở gia tốc toàn phần khi ngồi và khi đứng", TEAL),
                                   ("54% và 53%", "ở 0,5 giây cuối khi ngồi và đứng, riêng gia tốc toàn phần", ORANGE))):
    stat(s, 9.55, 1.8 + i * 1.85, 3.2, v, l, color, 28 if i else 40, 14, 1.7)
text(s, 0.6, 5.6, 12.15, 0.9, "Tỷ trọng tính từ |gradient × đầu vào| của logit lớp thật. Với tư thế nằm, gia tốc toàn phần chiếm 97% tổng độ lớn này.",
     18, INK)
notes(s, "Nhóm dùng trị tuyệt đối của tích gradient và đầu vào cho logit lớp thật trên ba checkpoint F. Với ngồi, đứng và nằm, gia tốc toàn phần chiếm lần lượt 87%, 87% và 97% tổng saliency. Riêng trong nhóm kênh này, nửa giây cuối chiếm 54% khi ngồi và 53% khi đứng. Đây là chỉ báo độ nhạy cục bộ, chưa đủ để kết luận về quan hệ nhân quả hay độ dài bộ nhớ của GRU.")

# ====================================================================== 18. Trả lời RQ
s = new_slide("Trả lời các câu hỏi nghiên cứu", "Kết luận")
ans = (("RQ1", "Chưa được ủng hộ", "F hơn M1 trung bình 0,0083 ở đợt chính. Chênh lệch dương ở 2 trong 3 seed.", GREY),
       ("RQ2b", "Đạt ở hai đợt GPU", "Che gia tốc toàn phần làm giảm 0,064 đến 0,089 Macro-F1 qua ba đợt. Trên CPU, F hơn A2 ở 4/5 seed.", TEAL),
       ("RQ2a", "Đạt ở đợt chính", "Che con quay làm giảm 0,0205 ở đợt chính và 0,0049 khi huấn luyện lại trên GPU.", ORANGE))
for i, (k, v, d, c) in enumerate(ans):
    y = 1.85 + i * 1.5
    rect(s, 0.6, y, 12.15, 1.3, WHITE, LINE, MSO_SHAPE.ROUNDED_RECTANGLE, 0.06)
    rect(s, 0.6, y, 0.12, 1.3, c)
    text(s, 0.95, y, 1.4, 1.3, k, 28, TEAL, True, anchor=MSO_ANCHOR.MIDDLE)
    rect(s, 2.35, y + 0.38, 3.75, 0.55, c, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.4)
    text(s, 2.35, y + 0.38, 3.75, 0.55, v, 16, WHITE, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    text(s, 6.35, y, 6.25, 1.3, d, 19, INK, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "RQ1 cần chênh lệch trung bình ít nhất 0,01 và dương cả ba seed ở cả hai đối chứng. Nhóm chưa đạt điều kiện đó. RQ2b cho mức giảm trung bình lớn nhất qua ba đợt. RQ2a đạt ở đợt chính nhưng dao động khi chạy lại. A3 chỉ có giá trị khám phá.")

# ====================================================================== 19. Hạn chế và kế hoạch
s = new_slide("Hạn chế và hướng phát triển", "Hướng phát triển")
for i, (h_, items, c) in enumerate((("HẠN CHẾ", ["Chỉ một cách chia, 5 người xác thực", "A2 không ổn định giữa các seed",
                                                 "Chưa vượt SVM trên đặc trưng thủ công"], ORANGE),
                                    ("HƯỚNG PHÁT TRIỂN", ["Đưa góc trọng trường vào CNN", "Thay trạng thái cuối GRU bằng attention",
                                                          "Thử TCN, Transformer cùng quy mô"], TEAL))):
    x = 0.6 + i * 6.2
    rect(s, x, 1.85, 5.95, 3.5, WHITE, LINE, MSO_SHAPE.ROUNDED_RECTANGLE, 0.04)
    rect(s, x, 1.85, 5.95, 0.1, c)
    text(s, x + 0.35, 2.15, 5.3, 0.5, h_, 18, c, True)
    bullets(s, x + 0.35, 2.85, 5.3, 2.4, items, 22, gap=20)
text(s, 0.6, 5.8, 12.15, 0.6, "Nhóm dùng các thí nghiệm bổ sung để kiểm tra độ ổn định sau khi đã mở tập kiểm tra.",
     18, GREY, italic=True)
notes(s, "Tập xác thực chỉ có năm người. Cần đánh giá trên nhiều cách chia theo người và thử nghiệm ngoài vị trí đeo ở hông. Có thể bổ sung góc trọng trường, so sánh các cách tổng hợp chuỗi và thử TCN hoặc Transformer ở quy mô tương đương. Tham khảo báo cáo, mục 2.4 và 5.4.")

# ====================================================================== 20. Cảm ơn
s = new_slide(wave=False, number=False)
rect(s, 0, 0, W, H, TEAL)
s.shapes.add_picture(str(WAVE), 0, Inches(H - 1.4), Inches(W), Inches(0.7))
text(s, 1.0, 2.35, 11.33, 1.2, "Cảm ơn thầy và các bạn đã lắng nghe", 44, WHITE, True, PP_ALIGN.CENTER)
rect(s, 6.0, 3.65, 1.33, 0.04, ORANGE)
text(s, 1.0, 3.9, 11.33, 0.7, "Nhóm 20 rất mong nhận được câu hỏi và góp ý", 24, TEAL_XL, align=PP_ALIGN.CENTER)
notes(s, "Phần trình bày của nhóm đến đây là hết. Nhóm cảm ơn thầy và các bạn đã lắng nghe, và rất mong nhận được câu hỏi và góp ý.")

prs.save(OUT)
WAVE.unlink()
print("saved", OUT, "slides", page)
