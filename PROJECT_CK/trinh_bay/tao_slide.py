"""Dựng slide thuyết trình Nhóm 20 từ hình trong bao_cao/hinh.

Chạy từ thư mục PROJECT_CK:  python trinh_bay/tao_slide.py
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
OUT = ROOT / "trinh_bay" / "Slide_Nhom20.pptx"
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

# ====================================================================== 2. Lời chào
s = new_slide()
text(s, 1.2, 2.3, 10.9, 1.2, "Kính chào thầy và các bạn", 44, TEAL, True, PP_ALIGN.CENTER)
text(s, 1.2, 3.5, 10.9, 0.9, "Nhóm 20 xin trình bày đồ án môn Học sâu", 26, INK, align=PP_ALIGN.CENTER)
rect(s, 6.0, 4.55, 1.33, 0.04, ORANGE)
notes(s, "Em xin chào thầy và các bạn. Nhóm em gồm hai thành viên là Quân và Tiến. "
         "Hôm nay nhóm xin trình bày đồ án về nhận dạng hoạt động từ cảm biến điện thoại. "
         "Phần đầu em sẽ nói về bài toán và cách nhóm thiết kế thí nghiệm, sau đó bạn Tiến sẽ trình bày kết quả.")

# ====================================================================== 3. Bài toán
s = new_slide("Đoán hoạt động của một người mới", "Bài toán")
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
s = new_slide("Chia theo người, không rò rỉ", "Dữ liệu UCI HAR")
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
s = new_slide("Năm cấu hình, mỗi lần chỉ đổi một thứ", "Phương pháp")
picture(s, "f04_kien_truc", 0.6, 1.75, 12.15, 3.95)
rect(s, 0.6, 5.85, 12.15, 0.7, TEAL_XL, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
text(s, 0.9, 5.85, 11.6, 0.7, [[("M1 có 37.190 tham số, F có 37.318: ", {"bold": True, "color": TEAL}),
                                "chênh lệch không đến từ quy mô mô hình"]], 20, INK, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Cả năm cấu hình dùng chung hai lớp tích chập một chiều phía trước và một lớp phân loại phía sau. "
         "M0 chỉ lấy trung bình theo thời gian, rất gọn, khoảng 12 nghìn tham số. F thay bước lấy trung bình bằng một lớp GRU. "
         "Nhưng F nhiều tham số hơn M0 gấp ba lần, nên nếu F thắng thì chưa biết là nhờ GRU hay nhờ to hơn. Vì vậy nhóm thêm M1: không có hồi tiếp nhưng có số tham số gần bằng F, chỉ lệch 128. "
         "Hai biến thể A1 và A2 giữ nguyên kiến trúc F, chỉ đặt ba kênh con quay hoặc ba kênh gia tốc toàn phần về 0.")

# ====================================================================== 7. Thiết kế thí nghiệm
s = new_slide("Mọi mô hình nhận cùng một cấu hình", "Thiết kế thí nghiệm")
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
s = new_slide("M0 chốt rất sớm, A2 học rất chậm", "Quá trình huấn luyện")
picture(s, "f06_duong_hoc", 0.6, 1.8, 12.15, 3.4)
stat(s, 0.6, 5.35, 3.9, "Epoch 2 – 3", "M0 và M1 đạt đỉnh xác thực", TEAL, 30, 16, 1.2)
stat(s, 4.72, 5.35, 3.9, "Epoch 5 – 19", "F và A1", TEAL_L, 30, 16, 1.2)
stat(s, 8.85, 5.35, 3.9, "Epoch 43 – 56", "A2, một lượt chạy hết 60 epoch", ORANGE, 30, 16, 1.2)
notes(s, "Đây là đường Macro-F1 trên tập xác thực của 15 lượt chính, chấm đen là epoch được chọn. "
         "M0 và M1 đạt đỉnh rất sớm, chỉ ở epoch hai hoặc ba. F và A1 cần nhiều epoch hơn. "
         "A2, tức là bỏ gia tốc toàn phần, học chậm hẳn, và có một lượt chạy hết trần 60 epoch, nên A2 có thể chưa hội tụ hết. Điểm này nhóm sẽ kiểm tra thêm.")

# ====================================================================== 9. Kết quả test
s = new_slide("CNN-GRU cao nhất, nhưng chỉ hơn một chút", "Kết quả trên 9 người kiểm tra")
stat(s, 0.6, 1.8, 2.75, "0,919", "F  CNN-GRU", TEAL, 40)
stat(s, 0.6, 3.5, 2.75, "0,911", "M1  cùng quy mô", TEAL_L, 40)
stat(s, 0.6, 5.2, 2.75, "0,905", "M0  CNN gọn", GREY, 40)
picture(s, "f08_ket_qua_test", 3.65, 1.8, 9.1, 4.95)
notes(s, "Trên 2.947 cửa sổ của chín người kiểm tra, F đạt Macro-F1 0,919, cao nhất. M1 đạt 0,911 và M0 đạt 0,905. "
         "Nhưng khoảng cách rất nhỏ. Nhìn từng chấm trên hình là từng seed: ở seed 53, F thua cả M0 lẫn M1. "
         "Cột nhạt bên cạnh là đợt huấn luyện lại, ở đó F còn thấp hơn M1.")

# ====================================================================== 10. Đảo thứ hạng
s = new_slide("Tốt nhất trên xác thực, kém nhất trên kiểm tra", "Xác thực và kiểm tra")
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
text(s, 0.9, 5.35, 11.6, 1.15, "5 người xác thực là mẫu nhỏ; chọn checkpoint ở epoch 2 – 3 khớp tốt với 5 người đó nhưng chưa tổng quát sang 9 người khác",
     20, INK, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Trên tập xác thực, M0 đứng đầu và F đứng cuối, ở cả ba seed. Sang tập kiểm tra thì thứ tự đảo ngược hoàn toàn. "
         "M0 giảm gần 0,08, còn F chỉ giảm 0,035. Cách giải thích của nhóm là tập xác thực chỉ có năm người, M0 được chọn ở epoch rất sớm, khớp tốt với năm người đó nhưng chưa học đủ để tổng quát. "
         "Đây là một hạn chế của thiết kế mà nhóm ghi lại trong báo cáo.")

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
notes(s, "Nhìn theo từng hoạt động thì thấy rõ vì sao. Khi bỏ gia tốc toàn phần, lớp ngồi giảm từ 0,83 xuống 0,58, lớp đứng và lớp nằm cũng giảm mạnh. "
         "Ngược lại, lên cầu thang còn tăng nhẹ. Lý do là gia tốc toàn phần chứa thành phần trọng trường, cho biết điện thoại đang nghiêng theo hướng nào. "
         "Khi người dùng đứng yên hay ngồi yên, đó gần như là thông tin duy nhất để phân biệt. Còn khi di chuyển, gia tốc cơ thể và con quay đã đủ.")

# ====================================================================== 13. Lỗi
s = new_slide("Ngồi và đứng là cặp khó nhất", "Phân tích lỗi")
picture(s, "f11_nham_lan_F", 0.6, 1.8, 4.9, 4.75)
picture(s, "f14_vi_du_loi", 5.75, 1.8, 7.0, 2.75)
rect(s, 5.75, 4.8, 3.35, 1.75, WHITE, LINE, MSO_SHAPE.ROUNDED_RECTANGLE, 0.06)
text(s, 5.95, 4.9, 3.0, 0.9, "15,7%", 36, ORANGE, True)
text(s, 5.95, 5.75, 3.0, 0.7, "cửa sổ đứng bị nhận là ngồi", 16, GREY)
rect(s, 9.4, 4.8, 3.35, 1.75, WHITE, LINE, MSO_SHAPE.ROUNDED_RECTANGLE, 0.06)
text(s, 9.6, 4.9, 3.0, 0.9, "13,1%", 36, ORANGE, True)
text(s, 9.6, 5.75, 3.0, 0.7, "cửa sổ ngồi bị nhận là đứng", 16, GREY)
notes(s, "Ma trận nhầm lẫn của F, gộp ba seed, cho thấy cặp ngồi và đứng chiếm khoảng sáu phần mười số lỗi. Gần 16% cửa sổ đứng bị nhận là ngồi, và 13% theo chiều ngược lại. "
         "Bên phải là một ví dụ cụ thể: hai cửa sổ đều có nhãn đứng. Cửa sổ bên trái bị hai trong ba seed nhận nhầm, cửa sổ bên phải được nhận đúng. "
         "Cả hai gần như phẳng, chỉ khác mức của trục y và z. Nghĩa là khi người dùng đứng với điện thoại hơi nghiêng, tín hiệu trông rất giống lúc ngồi.")

# ====================================================================== 14. Theo người
s = new_slide("Phần lớn lỗi đến từ 2 trong 9 người", "Kết quả theo từng người")
picture(s, "f12_theo_nguoi", 0.6, 1.8, 8.6, 4.75)
stat(s, 9.5, 1.8, 3.25, "63%", "lỗi của F thuộc người 9 và 10", ORANGE, 48, 16, 1.75)
stat(s, 9.5, 3.75, 3.25, "20%", "số cửa sổ của hai người này", GREY, 48, 16, 1.75)
text(s, 9.5, 5.7, 3.3, 0.9, "Người 10: F đạt 0,689, thấp hơn cả M1", 16, INK, italic=True)
notes(s, "Điểm trung bình che đi một sự chênh lệch rất lớn giữa các người. F đạt gần tuyệt đối với người 12 và người 24, nhưng chỉ khoảng 0,7 với người 9 và người 10. "
         "Hai người này chỉ chiếm 20% số cửa sổ nhưng chiếm 63% lỗi. Với người 10, M1 và thậm chí A2 còn cao hơn F. "
         "Lỗi dồn vào một số ít người có cách đứng, ngồi khác với 16 người huấn luyện.")

# ====================================================================== 15. Chi phí
s = new_slide("GRU chậm gấp 5 lần khi suy luận", "Chất lượng và chi phí")
picture(s, "f13_chat_luong_do_tre", 0.6, 1.8, 7.9, 4.75)
table(s, 8.8, 1.8, 3.95, [["Mô hình", "Trễ p50"], ["M0", "0,42 ms"], ["M1", "0,54 ms"], ["F", "2,14 ms"]],
      [1.75, 2.2], 20, highlight=3, row_h=0.6)
text(s, 8.8, 4.45, 3.95, 2.0, "CPU một luồng, batch 1. GRU phải xử lý 64 bước nối tiếp, còn lấy trung bình thì làm song song.", 18, INK)
notes(s, "Về chi phí, F mất khoảng 2,1 mili giây cho một cửa sổ trên CPU, chậm hơn M0 khoảng 5 lần và hơn M1 khoảng 4 lần, vì GRU phải chạy tuần tự qua 64 bước. "
         "2 mili giây cho một đoạn tín hiệu dài 2,56 giây thì vẫn rất nhanh. Nhưng với mức tăng Macro-F1 chưa ổn định, nếu tài nguyên hạn chế thì M0 vẫn là lựa chọn hợp lý.")

# ====================================================================== 16. Độ ổn định
s = new_slide("Kết quả có đứng vững không?", "Huấn luyện lại và kiểm chứng")
table(s, 0.6, 1.85, 7.9, [["Chênh lệch", "Đợt chính", "Seed dương", "Huấn luyện lại", "Seed dương"],
                          ["F − M0", "+0,014", "2/3", "+0,004", "3/3"],
                          ["F − M1", "+0,008", "2/3", "−0,002", "1/3"],
                          ["F − A1", "+0,021", "3/3", "+0,005", "1/3"],
                          ["F − A2", "+0,080", "3/3", "+0,089", "3/3"]],
      [1.55, 1.5, 1.45, 1.95, 1.45], 17, highlight=4, row_h=0.68)
for i, (v, l) in enumerate((("15/15", "checkpoint khớp mã SHA-256 và cho lại đúng kết quả"), ("18/18", "unit test đạt"))):
    stat(s, 8.85, 1.85 + i * 1.8, 3.9, v, l, TEAL, 40, 15, 1.6)
rect(s, 0.6, 5.55, 12.15, 0.95, TEAL_XL, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.1)
text(s, 0.9, 5.55, 11.6, 0.95, [[("Chỉ kết luận về gia tốc toàn phần giữ nguyên ", {"bold": True, "color": TEAL}),
                                 "qua cả hai đợt"]], 20, INK, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Lượt huấn luyện chính chạy trên GPU nên không tất định hoàn toàn. Nhóm huấn luyện lại toàn bộ 27 lượt từ đầu để xem kết luận có đổi không. "
         "Kết quả: chênh lệch với A2 giữ nguyên, khoảng 0,08 đến 0,09. Còn lợi thế so với M1 đổi dấu, và đóng góp của con quay gần như biến mất. "
         "Ngoài ra, bạn Quân viết lại năm mô hình trong một tệp riêng theo đúng đề cương, nạp 15 checkpoint và tính lại kết quả, khớp hoàn toàn.")

# ====================================================================== 17. Demo
s = new_slide("Ứng dụng minh họa", "Demo Streamlit")
picture(s, "f15_demo", 0.6, 1.75, 5.2, 4.85)
bullets(s, 6.3, 1.9, 6.4, 3.2, [
    "Nhận một tệp CSV 128 dòng × 9 cột",
    "Chuẩn hóa bằng tham số của tập huấn luyện",
    "Trả về hoạt động dự đoán và điểm của 6 lớp",
    [("Checkpoint M0 seed 91", {"bold": True}), ", chọn trước khi mở tập kiểm tra"]], 20)
rect(s, 6.3, 5.2, 6.45, 1.4, WHITE, LINE, MSO_SHAPE.ROUNDED_RECTANGLE, 0.06)
text(s, 6.55, 5.3, 6.0, 1.2, [[("Ví dụ: ", {"bold": True, "color": ORANGE}),
                               "nhãn thật là đứng, mô hình đoán ngồi 0,61, đứng 0,35"]], 19, INK, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Nhóm làm một ứng dụng Streamlit nhỏ: người dùng tải lên một tệp CSV gồm một cửa sổ tín hiệu, ứng dụng chuẩn hóa, chạy mô hình và hiển thị hoạt động dự đoán cùng điểm của sáu lớp. "
         "Ví dụ trên màn hình nhóm cố ý chọn một lỗi thật: nhãn là đứng nhưng mô hình đoán ngồi, đúng cặp nhầm lẫn phổ biến nhất mà nhóm vừa trình bày.")

# ====================================================================== 18. Trả lời RQ
s = new_slide("Trả lời các câu hỏi nghiên cứu", "Kết luận")
ans = (("RQ1", "Chưa được ủng hộ", "F cao nhất nhưng thua ở seed 53, đổi dấu với M1 khi huấn luyện lại, chậm gấp 5 lần", GREY),
       ("RQ2b", "Được ủng hộ", "Bỏ gia tốc toàn phần giảm 0,080 và 0,089 ở hai đợt, chủ yếu ở ngồi, đứng, nằm", TEAL),
       ("RQ2a", "Đạt ở đợt chính, chưa ổn định", "Bỏ con quay giảm 0,021 ở đợt chính, chỉ còn 0,005 khi huấn luyện lại", ORANGE))
for i, (k, v, d, c) in enumerate(ans):
    y = 1.85 + i * 1.5
    rect(s, 0.6, y, 12.15, 1.3, WHITE, LINE, MSO_SHAPE.ROUNDED_RECTANGLE, 0.06)
    rect(s, 0.6, y, 0.12, 1.3, c)
    text(s, 0.95, y, 1.4, 1.3, k, 28, TEAL, True, anchor=MSO_ANCHOR.MIDDLE)
    rect(s, 2.35, y + 0.38, 3.75, 0.55, c, shape=MSO_SHAPE.ROUNDED_RECTANGLE, radius=0.4)
    text(s, 2.35, y + 0.38, 3.75, 0.55, v, 16, WHITE, True, PP_ALIGN.CENTER, MSO_ANCHOR.MIDDLE)
    text(s, 6.35, y, 6.25, 1.3, d, 19, INK, anchor=MSO_ANCHOR.MIDDLE)
notes(s, "Tóm lại: câu hỏi về GRU chưa được ủng hộ. F có điểm trung bình cao nhất nhưng lợi thế không ổn định, trong khi chi phí tăng khoảng 5 lần. "
         "Câu hỏi về gia tốc toàn phần được ủng hộ rõ, và có lời giải thích vật lý hợp lý. Con quay có dấu hiệu giúp nhận dạng đi bộ và lên cầu thang, nhưng mức đóng góp chưa xác định được với ba seed. "
         "Phần cuối bạn Quân sẽ nói về hạn chế và kế hoạch đến hạn nộp.")

# ====================================================================== 19. Hạn chế và kế hoạch
s = new_slide("Hạn chế và việc đến 18/12", "Hướng phát triển")
for i, (h_, items, c) in enumerate((("HẠN CHẾ", ["Chỉ một cách chia, 5 người xác thực", "Huấn luyện GPU chưa tất định, 3 seed",
                                                 "A2 có lượt chạm trần 60 epoch"], ORANGE),
                                    ("SẼ LÀM THÊM", ["Huấn luyện lại tất định trên CPU", "Nới trần epoch cho A2",
                                                     "Phân tích sâu các ca đứng bị nhận là ngồi"], TEAL))):
    x = 0.6 + i * 6.2
    rect(s, x, 1.85, 5.95, 3.5, WHITE, LINE, MSO_SHAPE.ROUNDED_RECTANGLE, 0.04)
    rect(s, x, 1.85, 5.95, 0.1, c)
    text(s, x + 0.35, 2.15, 5.3, 0.5, h_, 18, c, True)
    bullets(s, x + 0.35, 2.85, 5.3, 2.4, items, 22, gap=20)
text(s, 0.6, 5.8, 12.15, 0.6, "Các thí nghiệm bổ sung được ghi rõ là chạy sau khi đã mở tập kiểm tra, không thay kết quả chính.",
     18, GREY, italic=True)
notes(s, "Đồ án còn một số hạn chế. Nhóm chỉ có một cách chia với năm người xác thực, nên việc chọn checkpoint còn nhiễu. Huấn luyện trên GPU chưa tất định. Và A2 có lượt chưa hội tụ hết. "
         "Đến hạn 18/12, nhóm sẽ huấn luyện lại ở chế độ tất định trên CPU, chạy lại A2 với nhiều epoch hơn, và phân tích sâu các ca đứng bị nhận thành ngồi. "
         "Những thí nghiệm này được ghi rõ là bổ sung, không thay thế kết quả đã chốt.")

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
