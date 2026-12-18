"""Dựng poster A1 dọc của Nhóm 20, nền trắng để in.

Bố cục ba cột kiểu poster hội nghị: tiêu đề, đường kẻ mảnh, hình lấy từ bao_cao/hinh.
Bảng kết quả đọc từ experiments/phase3/test_summary.csv.

Chạy từ thư mục PROJECT_CK:  python trinh_bay/tao_poster.py
Xuất PDF bằng PowerPoint: mở Poster_Nhom20.pptx, lưu thành PDF.
"""
import csv
import io
import re
import sys
from pathlib import Path

import numpy as np
from lxml import etree
from PIL import Image, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "bao_cao" / "hinh"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "trinh_bay" / "Poster_Nhom20.pptx"

SANS, SEMI, BOLD = "Segoe UI", "Segoe UI Semibold", "Segoe UI Bold"
NAVY, TEAL, ORANGE = "123E4C", "0F6B6E", "C8552B"
INK, GREY, RULE, TINT = "222B33", "5E6A73", "C9D2D6", "EAF3F2"

W, H = 23.39, 33.11
MX, GAP = 1.0, 0.75
CW = (W - 2 * MX - 2 * GAP) / 3
COL = [MX + i * (CW + GAP) for i in range(3)]


def rgb(h):
    return RGBColor.from_string(h)


def num(x, d):
    return f"{float(x):.{d}f}".replace(".", ",")


with open(ROOT / "experiments/phase3/test_summary.csv", encoding="utf-8-sig") as f:
    MAIN = {r["variant"]: r for r in csv.DictReader(f)}

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(W), Inches(H)
s = prs.slides.add_slide(prs.slide_layouts[6])


def line(x1, y1, x2, y2, color=RULE, w=1.0):
    c = s.shapes.add_connector(1, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(w)
    return c


FONT_FILE = {SANS: "segoeui.ttf", SEMI: "seguisb.ttf", BOLD: "segoeuib.ttf"}
_cache = {}


def _font(name, size):
    key = (name, size)
    if key not in _cache:
        _cache[key] = ImageFont.truetype("C:/Windows/Fonts/" + FONT_FILE[name], int(size * 10))
    return _cache[key]


def measure(paras, w, size=22, font=SANS, spacing=1.15, gap=10):
    """Ước lượng chiều cao (inch) khi PowerPoint ngắt dòng trong bề rộng w."""
    total = 0.0
    for i, para in enumerate([paras] if isinstance(paras, str) else paras):
        words = []
        for part in ([para] if isinstance(para, str) else para):
            t, o = (part, {}) if isinstance(part, str) else part
            f = _font(o.get("font", font), o.get("size", size))
            words += [(wd, f) for wd in re.findall(r"\S+\s*", t)]
        lines, cur = 1, 0.0
        for wd, f in words:
            ww = f.getlength(wd) / 10 / 72
            if cur + f.getlength(wd.rstrip()) / 10 / 72 > w and cur > 0:
                lines, cur = lines + 1, ww
            else:
                cur += ww
        total += lines * size * 1.33 * spacing / 72 + (0 if i == 0 else gap / 72)
    return total


def text(x, y, w, h, paras, size=22, color=INK, font=SANS, align=PP_ALIGN.LEFT, spacing=1.15, gap=10,
         anchor=MSO_ANCHOR.TOP):
    """paras: chuỗi hoặc list đoạn; mỗi đoạn là chuỗi hoặc list (chuỗi, {font, color, size})."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, para in enumerate([paras] if isinstance(paras, str) else paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        p.space_before = Pt(0 if i == 0 else gap)
        for part in ([para] if isinstance(para, str) else para):
            t, o = (part, {}) if isinstance(part, str) else part
            r = p.add_run()
            r.text = t
            r.font.name = o.get("font", font)
            r.font.size = Pt(o.get("size", size))
            r.font.color.rgb = rgb(o.get("color", color))
    return measure(paras, w, size, font, spacing, gap)


def picture(name, x, y, w):
    """Chèn hình; các điểm gần trắng có ánh kem được đổi thành trắng tinh để khớp nền giấy."""
    im = Image.open(FIG / name).convert("RGB")
    a = np.asarray(im).astype(int)
    near = (a.min(axis=2) >= 238) & (a.max(axis=2) - a.min(axis=2) <= 12)
    a[near] = 255
    buf = io.BytesIO()
    Image.fromarray(a.astype("uint8")).save(buf, "PNG")
    buf.seek(0)
    s.shapes.add_picture(buf, Inches(x), Inches(y), Inches(w))
    return w * im.size[1] / im.size[0]


def heading(col, y, n, title):
    x = COL[col]
    text(x, y, CW, 0.75, [[(f"{n}   ", {"color": ORANGE}), title]], 31, NAVY, SEMI)
    line(x, y + 0.76, x + CW, y + 0.76, NAVY, 2.25)
    return y + 1.05


def caption(x, y, w, t, h=0.6):
    text(x, y, w, h, t, 17, GREY, spacing=1.08)


def _border(cell, top=None, bottom=None):
    """Kẻ bảng kiểu ba đường: chỉ có đường ngang, không có đường dọc."""
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        for e in tcPr.findall(qn(tag)):
            tcPr.remove(e)
    for i, (tag, spec) in enumerate((("a:lnL", None), ("a:lnR", None), ("a:lnT", top), ("a:lnB", bottom))):
        ln = etree.Element(qn(tag), w=str(int((spec[0] if spec else 0) * 12700)))
        if spec:
            fill = etree.SubElement(ln, qn("a:solidFill"))
            etree.SubElement(fill, qn("a:srgbClr"), val=spec[1])
        else:
            etree.SubElement(ln, qn("a:noFill"))
        tcPr.insert(i, ln)


def table(x, y, data, col_w, size=20, row_h=0.56, highlight=None, center_from=1):
    nr = len(data)
    gt = s.shapes.add_table(nr, len(data[0]), Inches(x), Inches(y), Inches(sum(col_w)), Inches(row_h * nr))
    t = gt.table
    t.first_row = t.horz_banding = False
    for j, cw in enumerate(col_w):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(data):
        t.rows[i].height = Inches(row_h)
        for j, v in enumerate(row):
            c = t.cell(i, j)
            c.fill.solid()
            c.fill.fore_color.rgb = rgb(TINT if i == highlight else "FFFFFF")
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.margin_left = c.margin_right = Inches(0.08)
            c.margin_top = c.margin_bottom = Inches(0.02)
            p = c.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j < center_from else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(v)
            r.font.name = SEMI if i in (0, highlight) else SANS
            r.font.size = Pt(size)
            r.font.color.rgb = rgb(NAVY if i == 0 else INK)
            _border(c, top=(2.25, NAVY) if i == 0 else None,
                    bottom=(2.25, NAVY) if i in (0, nr - 1) else (0.75, RULE))
    return y + row_h * nr


# ================================================================ tiêu đề
s.shapes.add_picture(str(ROOT / "bao_cao" / "sgu_logo.png"), Inches(MX), Inches(0.75), Inches(1.6))
text(MX + 1.9, 0.92, 9, 0.55, "TRƯỜNG ĐẠI HỌC SÀI GÒN", 25, NAVY, SEMI)
text(MX + 1.9, 1.5, 9, 0.5, "Khoa Toán Ứng dụng", 21, GREY)
text(W - MX - 9, 0.92, 9, 0.55, "Đồ án cuối kỳ môn Học sâu", 25, NAVY, SEMI, PP_ALIGN.RIGHT)
text(W - MX - 9, 1.5, 9, 0.5, "Lớp DDU1231, Nhóm 20", 21, GREY, align=PP_ALIGN.RIGHT)

text(MX, 2.85, W - 2 * MX, 2.6, [["NHẬN DẠNG HOẠT ĐỘNG NGƯỜI"],
                                  ["TỪ CẢM BIẾN ĐIỆN THOẠI BẰNG ", ("CNN-GRU", {"color": ORANGE})]],
     72, NAVY, BOLD, PP_ALIGN.CENTER, spacing=1.0, gap=0)
text(MX, 5.6, W - 2 * MX, 0.55,
     [["Phan Đồng Minh Quân", ("  3123580038", {"font": SANS, "color": GREY}), "          Võ Minh Tiến",
       ("  3123580053", {"font": SANS, "color": GREY})]], 26, INK, SEMI, PP_ALIGN.CENTER)
text(MX, 6.22, W - 2 * MX, 0.5, [["Giảng viên hướng dẫn  ", ("TS. Đỗ Như Tài", {"font": SEMI, "color": INK})]],
     22, GREY, align=PP_ALIGN.CENTER)
line(MX, 7.05, W - MX, 7.05, NAVY, 3)
line(W / 2 - 1.2, 7.05, W / 2 + 1.2, 7.05, ORANGE, 6)

TOP, BOTTOM = 7.65, 31.75
for x in (COL[1] - GAP / 2, COL[2] - GAP / 2):
    line(x, TOP + 0.1, x, BOTTOM - 0.2, RULE, 1)

# ================================================================ ba cột
# Mỗi cột dựng hai lần: lần đầu đo chỗ trống còn lại, lần sau chia đều chỗ trống vào các khoảng cách.
names = {"M0": "CNN-GAP", "M1": "CNN-MLP-GAP", "F": "CNN-GRU", "A1": "Bỏ con quay", "A2": "Bỏ gia tốc toàn phần"}


def figure(x, y, name, cap, w=None):
    w = w or CW
    y += picture(name, x + (CW - w) / 2, y, w) + 0.12
    return y + text(x, y, CW, 0.5, cap, 17, GREY, spacing=1.08)


def col1(g):
    x = COL[0]
    y = heading(0, TOP, "1", "Bài toán và dữ liệu")
    y += text(x, y, CW, 1, "Từ 2,56 giây tín hiệu điện thoại đeo ở hông, mô hình dự đoán một trong sáu hoạt động "
              "của người dùng mới.") + 0.3 + g
    y = figure(x, y, "f03_tin_hieu_mau.png", "Hình 1. Tín hiệu mẫu của sáu hoạt động.") + 0.35 + g
    y += text(x, y, CW, 1, "Mỗi cửa sổ có 128 thời điểm và 9 kênh tín hiệu. UCI HAR có 10.299 cửa sổ của 30 người, "
              "chia theo người để không ai xuất hiện ở hai tập.") + 0.3 + g
    y = table(x, y, [["Tập dữ liệu", "Số người", "Số cửa sổ"], ["Huấn luyện", "16", "5.606"],
                     ["Xác thực", "5", "1.746"], ["Kiểm tra", "9", "2.947"]], [2.9, 1.8, CW - 4.7]) + 0.7 + g
    y = heading(0, y, "2", "Mô hình và cách so sánh")
    y = figure(x, y, "f04_kien_truc.png", "Hình 2. Ba mô hình dùng chung khối CNN, chỉ khác phần tổng hợp "
               "theo thời gian.") + 0.35 + g
    for q, a in (("GRU có giúp ích khi số tham số gần bằng nhau?",
                  "Nhóm so sánh CNN-GRU (F) với CNN-GAP (M0) và CNN có thêm hai lớp tích chập 1 × 1 (M1). "
                  "M1 và F chỉ chênh 128 tham số."),
                 ("Nhóm tín hiệu nào đóng góp nhiều nhất?",
                  "Nhóm che ba kênh con quay (A1) hoặc gia tốc toàn phần (A2) rồi huấn luyện lại bằng PyTorch "
                  "với lr 0,001, dropout 0,3 và ba seed 38, 53, 91.")):
        y += text(x, y, CW, 0.5, q, 23, TEAL, SEMI) + 0.12
        y += text(x, y, CW, 1, a) + 0.35 + g
    line(x, y, x + CW, y, ORANGE, 2)
    y += 0.2
    y += text(x, y, CW, 1, "Tiêu chí đặt trước là chênh lệch Macro-F1 trung bình từ 0,01 và dương ở cả ba seed.",
              22, NAVY, SEMI) + 0.2
    line(x, y, x + CW, y, ORANGE, 2)
    return y, 8


def col2(g):
    x = COL[1]
    y = heading(1, TOP, "3", "Kết quả trên 9 người kiểm tra")
    y = figure(x, y, "f08_ket_qua_test.png", "Hình 3. Macro-F1 của từng mô hình, cột là trung bình, "
               "mỗi chấm là một seed.") + 0.35 + g
    y = table(x, y, [["Mô hình", "Macro-F1 ± SD", "Độ trễ"]] + [
        [f"{v}   {names[v]}", f"{num(MAIN[v]['macro_f1'], 4)} ± {num(MAIN[v]['sd'], 4)}",
         f"{num(MAIN[v]['median_ms'], 2)} ms"] for v in ("M0", "M1", "F", "A1", "A2")],
        [3.15, 2.25, CW - 5.4], 19, 0.56, highlight=3) + 0.12
    y += text(x, y, CW, 0.6, "Điểm trung bình và độ lệch chuẩn qua ba seed. Độ trễ trung vị đo trên CPU một luồng, "
              "từng cửa sổ.", 17, GREY, spacing=1.08) + 0.35 + g
    y += text(x, y, CW, 1, [[("F hơn M1 trung bình 0,0083 và chỉ thắng ở 2/3 seed. ", {"color": NAVY}),
                             ("Lợi ích của GRU chưa đạt tiêu chí đặt trước.", {"color": ORANGE})]], 24,
              font=SEMI) + 0.35 + g
    y += text(x, y, CW, 1, "Che con quay làm giảm 0,0205 Macro-F1 ở đợt chính và 0,0049 khi chạy lại. "
              "Che gia tốc toàn phần làm giảm lần lượt 0,0799 và 0,0887.") + 0.3 + g
    y = figure(x, y, "f18_ablation_cpu.png", "Hình 4. F1 của F trừ F1 của biến thể theo từng hoạt động, năm seed "
               "trên CPU. Cột càng cao thì nhóm kênh bị che càng quan trọng.") + 0.35 + g
    y = figure(x, y, "f10_f1_theo_lop.png", "Hình 5. F1 theo hoạt động trên tập kiểm tra.")
    return y, 6


def col3(g):
    x = COL[2]
    y = heading(2, TOP, "4", "Mô hình thường nhầm ở đâu?")
    y = figure(x, y, "f11_nham_lan_F.png", "Hình 6. Ma trận nhầm lẫn của CNN-GRU, gộp ba seed.", CW * 0.85) + 0.3 + g
    text(x, y - 0.12, 2.6, 1.0, "444", 80, ORANGE, BOLD, spacing=0.95)
    y += max(1.3, text(x + 2.55, y + 0.1, CW - 2.55, 1, [[("trong 715 lỗi ", {"font": SEMI, "color": NAVY}),
                       "là lượt nhầm giữa ngồi và đứng khi gộp ba seed của CNN-GRU."]]) + 0.1) + 0.3 + g
    y = figure(x, y, "f12_theo_nguoi.png", "Hình 7. Macro-F1 theo từng người kiểm tra.") + 0.3 + g
    y += text(x, y, CW, 1, [["Hai người số 9 và 10 chiếm ", ("20%", {"font": SEMI, "color": ORANGE}),
                            " số cửa sổ và ", ("63%", {"font": SEMI, "color": ORANGE}), " số lỗi."]]) + 0.25 + g
    y = figure(x, y, "f17_loi_nguoi_9_10.png", "Hình 8. Ma trận nhầm lẫn của người 9 và người 10.") + 0.7 + g
    y = heading(2, y, "5", "Kết luận")
    y += text(x, y, CW, 3, [
        [("Gia tốc toàn phần có ảnh hưởng lớn nhất ", {"font": SEMI, "color": NAVY}),
         "đến việc nhận dạng tư thế tĩnh. Khi che nhóm kênh này, F1 của lớp ngồi giảm từ 0,83 xuống 0,58."],
        [("Trong phân tích bổ sung trên CPU với năm seed, ", {"font": SEMI, "color": NAVY}),
         "F và M1 chỉ chênh 0,0006. Che gia tốc cơ thể (A3) làm Macro-F1 giảm trung bình 0,0136."]],
        23, spacing=1.18, gap=18)
    return y, 7


ends = []
for build in (col1, col2, col3):
    tree = s.shapes._spTree
    before = len(tree)
    end, n_gaps = build(0)
    for e in list(tree)[before:]:
        tree.remove(e)
    g = (BOTTOM - 0.25 - end) / n_gaps
    assert g > -0.05, (build.__name__, end)
    ends.append(round(build(max(g, 0))[0], 2))
print("col ends", ends, "limit", BOTTOM)

# ================================================================ chân trang
line(MX, BOTTOM + 0.15, W - MX, BOTTOM + 0.15, NAVY, 1.5)
text(MX, BOTTOM + 0.45, W - 2 * MX, 0.5,
     [[("Nguồn dữ liệu:  ", {"font": SEMI, "color": NAVY}), "UCI HAR Dataset, doi.org/10.24432/C54S4K", "                ",
       ("Mã nguồn:  ", {"font": SEMI, "color": NAVY}), "github.com/PhanDongMinhQuan/Hoc_sau_Repo_Nhom"]],
     19, GREY, align=PP_ALIGN.CENTER)

prs.save(OUT)
print("saved", OUT)
