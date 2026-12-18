"""Dựng báo cáo Nhóm 20 (DOCX) từ nội dung soạn sẵn và hình trong fig/out."""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

PROJECT = Path(sys.argv[1])
FIG = Path(sys.argv[2])
OUT = Path(sys.argv[3])

# Số liệu phần bổ sung đọc thẳng từ CSV/JSON trong experiments/, không gõ tay
import csv as _csv, json as _json
def _rows(rel):
    with open(PROJECT / "experiments" / rel, encoding="utf-8-sig", newline="") as f_:
        return list(_csv.DictReader(f_))
def num(x, d=4, sign=False):
    x = float(x)
    s_ = f"{abs(x):.{d}f}".replace(".", ",")
    return ("+" if x >= 0 else "−") + s_ if sign else ("−" + s_ if x < 0 else s_)
def ci(lo, hi, sign=False):
    return f"[{num(lo, 4, sign)}; {num(hi, 4, sign)}]"
BL = {r_["model"]: r_ for r_ in _rows("baseline_co_dien/ket_qua_test.csv")}
CPU = {r_["variant"]: r_ for r_ in _rows("bo_sung_cpu/test/test_summary.csv")}
CMP = {r_["comparison"]: r_ for r_ in _rows("bo_sung_cpu/test/paired_bootstrap.csv")}
CPUV = {r_["variant"]: r_ for r_ in _rows("bo_sung_cpu/validation_summary.csv")}
CPUR = _rows("bo_sung_cpu/main_runs.csv")
DET = _json.loads((PROJECT / "experiments/bo_sung_cpu/kiem_tra_tat_dinh.json").read_text())
SAL = _json.loads((PROJECT / "experiments/saliency/tom_tat.json").read_text())
SALC = _rows("saliency/ty_le_theo_kenh.csv")
A3 = _rows("ablation_a3/test/paired_bootstrap.csv")[0]
CAP = _rows("phan_tich_bo_sung/a2_tran_epoch.csv")
ERRORS = {int(r["person"]): r for r in _rows("phan_tich_bo_sung/loi_theo_nguoi.csv")}
ACTIVITY = _rows("phan_tich_bo_sung/f1_theo_hoat_dong_cpu.csv")
CHECK = _json.loads((PROJECT / "experiments/kiem_chung_doc_lap/tom_tat.json").read_text())
assert CHECK["so_checkpoint"] == 45 and CHECK["so_du_doan_sai_khac"] == 0
assert CHECK["tat_ca_sha256_khop"] and CHECK["chenh_lech_macro_f1_lon_nhat"] < 1e-10
SEEDS5 = [k_[5:] for k_ in CMP["F-A1"] if k_.startswith("seed_")]
def pos(c_):
    return sum(float(CMP[c_]["seed_" + s_]) > 0 for s_ in SEEDS5)
def neg_seeds(c_):
    return [s_ for s_ in SEEDS5 if float(CMP[c_]["seed_" + s_]) <= 0]
F_MAIN_TEST, F_MAIN_VAL, F_SITSTAND = 0.9194, 0.9545, 148  # đợt chính, Bảng 4.2, 4.3 và mục 4.7.1 (444/3)
bl_par = {"LogReg": "C = {C}", "LinearSVM": "C = {C}", "RBF-SVM": "C = {C}, γ = {gamma}"}
def par(m_):
    d_ = _json.loads(BL[m_]["params"])
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    out = {"C": f"{d_['C']:g}".replace(".", ",")}
    if "gamma" in d_:
        out["gamma"] = "10" + str(round(__import__("math").log10(d_["gamma"]))).translate(sup)
    return bl_par[m_].format(**out)
BN = {"LogReg": "Logistic Regression", "LinearSVM": "SVM tuyến tính", "RBF-SVM": "SVM RBF"}
best_bl = max(BL, key=lambda m_: float(BL[m_]["test_macro_f1"]))
lin = BL["LinearSVM"]
FONT = "Times New Roman"
NAVY = RGBColor(0x17, 0x32, 0x4D)

doc = Document()


# ------------------------------------------------------------------ định dạng chung
def set_font(style, size, bold=False, color=None, italic=False):
    style.font.name = FONT
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.italic = italic
    if color is not None:
        style.font.color.rgb = color
    rpr = style.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = OxmlElement("w:rFonts")
        rpr.append(rf)
    for a in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rf.set(qn(a), FONT)
    for a in ("w:asciiTheme", "w:hAnsiTheme", "w:cstheme", "w:eastAsiaTheme"):
        if rf.get(qn(a)) is not None:
            del rf.attrib[qn(a)]


normal = doc.styles["Normal"]
set_font(normal, 13)
normal.paragraph_format.space_after = Pt(6)
normal.paragraph_format.line_spacing = 1.3
for name, size, before, after in (("Heading 1", 16, 0, 12), ("Heading 2", 14, 12, 6), ("Heading 3", 13, 8, 4)):
    st = doc.styles[name]
    set_font(st, size, bold=True, color=NAVY, italic=False)
    st.paragraph_format.space_before = Pt(before)
    st.paragraph_format.space_after = Pt(after)
    st.paragraph_format.keep_with_next = True
    st.paragraph_format.line_spacing = 1.15
doc.styles["Heading 1"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
cap = doc.styles.add_style("Chu thich", 1)
set_font(cap, 12, italic=True)
cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
cap.paragraph_format.space_after = Pt(10)
cap.paragraph_format.line_spacing = 1.1
for _n in ("Chu thich hinh", "Chu thich bang"):
    _st = doc.styles.add_style(_n, 1)
    _st.base_style = cap
for lvl in (1, 2, 3):
    try:
        set_font(doc.styles[f"TOC {lvl}"], 13)
    except KeyError:
        pass

sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21), Cm(29.7)
sec.left_margin, sec.right_margin, sec.top_margin, sec.bottom_margin = Cm(3), Cm(2), Cm(2.5), Cm(2.5)


def field(paragraph, code):
    r = paragraph.add_run()
    b = OxmlElement("w:fldChar"); b.set(qn("w:fldCharType"), "begin")
    i = OxmlElement("w:instrText"); i.set(qn("xml:space"), "preserve"); i.text = code
    s = OxmlElement("w:fldChar"); s.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t"); t.text = "Nhấn F9 để cập nhật"
    e = OxmlElement("w:fldChar"); e.set(qn("w:fldCharType"), "end")
    r._r.append(b); r._r.append(i); r._r.append(s); r._r.append(t); r._r.append(e)


def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), color)
    tcPr.append(sh)


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# ------------------------------------------------------------------ khối nội dung
chap = 0
fig_n = tab_n = 0
FIGS, TABS = [], []

# Các câu sửa sau rà soát 05/12: áp dụng trên chuỗi hoàn chỉnh, mỗi cặp phải được dùng ít nhất một lần.
FIX = [
    ("sáu hoạt động thường ngày (đi bộ, lên cầu thang, xuống cầu thang, ngồi, đứng, nằm) từ tín hiệu",
     "sáu hoạt động thường ngày gồm đi bộ, lên cầu thang, xuống cầu thang, ngồi, đứng và nằm, từ tín hiệu"),
    ("so với CNN lấy trung bình theo thời gian (M0, 12.358 tham số) và so với một CNN có số tham số gần bằng (M1, 37.190 tham số) hay không",
     "so với M0, mạng CNN lấy trung bình theo thời gian có 12.358 tham số, và so với M1, mạng CNN không hồi tiếp có 37.190 tham số, gần bằng mô hình đầy đủ"),
    ("cao hơn M0 (0,9051) và M1 (0,9111),", "cao hơn M0 đạt 0,9051 và M1 đạt 0,9111,"),
    ("Đóng góp của con quay đạt tiêu chí ở đợt chính (+0,0205) nhưng chỉ còn +0,0049 ở đợt huấn luyện lại, nên được xem là còn bất định.",
     "Bỏ con quay làm Macro-F1 giảm 0,0205 ở đợt chính, đạt tiêu chí, nhưng chỉ còn 0,0049 ở đợt huấn luyện lại nên kết luận này chưa ổn định."),
    ("Khó khăn chính không nằm ở việc đạt điểm cao trên dữ liệu đã thấy, mà ở việc mô hình hoạt động tốt với một người mới.",
     "Khó khăn chính là nhận dạng đúng một người mới."),
    ("Đề tài không đề xuất kiến trúc mới. CNN 1D và GRU là các khối đã có; phần của nhóm nằm ở cách đặt câu hỏi, thiết kế đối chứng và phân tích kết quả.",
     "Đề tài dùng lại CNN 1D và GRU, hai khối đã có. Phần việc của nhóm là đặt câu hỏi, thiết kế đối chứng và phân tích kết quả."),
    ("số tham số (37.318 so với 12.358).", "số tham số, tăng từ 12.358 lên 37.318."),
    ("30 (21 người thuộc tập train chính thức, 9 người thuộc tập test chính thức)",
     "30; 21 người ở tập train chính thức, 9 người ở tập test chính thức"),
    ("10.299 (7.352 train chính thức, 2.947 test chính thức)", "10.299; 7.352 ở tập train chính thức, 2.947 ở tập test chính thức"),
    (" Để chắc chắn bộ kiểm tra hoạt động, nhóm cố ý đưa vào ba lỗi (thiếu một dòng mã người, sai nhãn, chèn NaN) và cả ba đều bị phát hiện.", ""),
    ("gia tốc toàn phần (hàng trên) và con quay (hàng dưới)", "hàng trên là gia tốc toàn phần, hàng dưới là con quay"),
    ("tập test không được dùng để chọn", "tập kiểm tra không được dùng để chọn"),
    ("Mười lăm checkpoint chính được khóa bằng mã băm SHA-256 và quyết định chọn checkpoint demo được commit trước khi chấm test.",
     "Mười lăm checkpoint chính được khóa bằng mã băm SHA-256, và checkpoint cho ứng dụng minh họa được chọn theo Macro-F1 xác thực trước khi chấm tập kiểm tra."),
    ("Chúng chỉ khác nhau ở khối tổng hợp đặt giữa hai phần này, hoặc ở dữ liệu đầu vào (với hai biến thể ablation).",
     "Chúng chỉ khác nhau ở khối tổng hợp đặt giữa hai phần này; riêng A1 và A2 khác F ở dữ liệu đầu vào."),
    ("B × 64 × 64 (thời gian × đặc trưng)", "B × 64 thời điểm × 64 đặc trưng"),
    ("Dò cấu hình (12 lượt)", "12 lượt dò"),
    ("Huấn luyện lại (27 lượt)", "Huấn luyện lại 27 lượt"),
    ("Macro-F1 test, độ trễ", "Macro-F1 kiểm tra, độ trễ"),
    ("Tổ hợp đứng thứ hai (lr 0,001, dropout 0,1) đạt 0,96899,", "Đứng thứ hai là lr 0,001 với dropout 0,1, đạt 0,96899,"),
    ("Hình 4.1 còn cho thấy một hiện tượng", "Hình 4.1 có một hiện tượng"),
    ("Như vậy A2 có thể chưa hội tụ hoàn toàn", "A2 vì thế có thể chưa hội tụ hoàn toàn"),
    ("loss xác thực của F (0,16 và 0,18) cao hơn loss huấn luyện (0,11 và 0,12), cho thấy mô hình bắt đầu khớp riêng",
     "loss xác thực của F là 0,16 và 0,18, cao hơn loss huấn luyện 0,11 và 0,12; mô hình đã bắt đầu khớp riêng"),
    ("Macro-F1 trên 5 người xác thực (trung bình ± độ lệch chuẩn, 3 seed)", "Macro-F1 trên 5 người xác thực, trung bình ± độ lệch chuẩn qua 3 seed"),
    ("Epoch chọn (3 seed)", "Epoch chọn ở seed 38, 53, 91"),
    (" Nếu dừng ở đây, nhóm sẽ kết luận GRU không giúp ích. Tuy nhiên tập xác thực chỉ có 5 người",
     " Tập xác thực chỉ có 5 người"),
    ("Kết quả trên tập kiểm tra (2.947 cửa sổ, 3 seed)", "Kết quả trên tập kiểm tra gồm 2.947 cửa sổ, trung bình 3 seed"),
    ("F cũng có độ lệch chuẩn lớn nhất trong ba kiến trúc (0,0182 so với 0,0052 của M0).",
     "F cũng có độ lệch chuẩn lớn nhất trong ba kiến trúc, 0,0182, trong khi M0 chỉ 0,0052."),
    ("Các lượt chọn checkpoint sớm đều cho điểm test thấp hơn.",
     "Ở F và A1, lượt chọn checkpoint sớm nhất cũng là lượt có điểm kiểm tra thấp nhất."),
    ("Chênh lệch Macro-F1 ghép theo seed (đợt chính)", "Chênh lệch Macro-F1 ghép theo seed ở đợt chính"),
    ("Bỏ gia tốc toàn phần (A2) gây mức giảm lớn nhất, +0,0799,", "Bỏ gia tốc toàn phần gây mức giảm lớn nhất, 0,0799,"),
    ("Bỏ con quay (A1) gây mức giảm +0,0205,", "Bỏ con quay làm Macro-F1 giảm 0,0205,"),
    ("F1 theo hoạt động trên tập kiểm tra (trung bình 3 seed)", "F1 theo hoạt động trên tập kiểm tra, trung bình 3 seed"),
    ("Phân tích theo lớp cho thấy tác động không đồng đều.", "Tác động không đồng đều giữa các lớp."),
    ("Khi bỏ con quay, mức giảm tập trung ở đi bộ (0,968 xuống 0,915) và lên cầu thang (0,926 xuống 0,872), là các hoạt động có chuyển động xoay rõ.",
     "Khi bỏ con quay, F1 của đi bộ giảm từ 0,968 xuống 0,915 và của lên cầu thang từ 0,926 xuống 0,872, hai hoạt động có chuyển động xoay rõ."),
    ("Lỗi của F tập trung gần như hoàn toàn ở cặp ngồi và đứng:", "Cặp ngồi và đứng chiếm 444 trong 715 lỗi của F:"),
    ("Nhóm di chuyển có nhầm lẫn nhỏ giữa lên và xuống cầu thang (5,1% lên cầu thang bị nhận thành xuống).",
     "Trong nhóm di chuyển, 5,1% cửa sổ lên cầu thang bị nhận thành xuống cầu thang."),
    ("Nhầm lẫn giữa nhóm di chuyển và nhóm tĩnh ít (khoảng 2,6% cửa sổ tĩnh bị nhận thành lên cầu thang), cho thấy mô hình tách tốt hai nhóm hoạt động lớn.",
     "Chỉ 1,7% cửa sổ tĩnh bị nhận thành hoạt động di chuyển, nên mô hình tách tốt hai nhóm hoạt động lớn."),
    ("Macro-F1 theo từng người kiểm tra (trung bình 3 seed)", "Macro-F1 theo từng người kiểm tra, trung bình 3 seed"),
    ("Kết quả theo người cho thấy điểm trung bình che giấu sự chênh lệch lớn.", "Điểm trung bình che giấu sự chênh lệch lớn giữa các người."),
    ("Hai người này đóng góp 582 trong 2.947 cửa sổ (20%) nhưng chiếm 448 trong 715 lỗi của F qua ba seed (63%).",
     "Hai người này có 582 trong 2.947 cửa sổ, tức 20%, nhưng chiếm 448 trong 715 lỗi của F qua ba seed, tức 63%."),
    ("Ở người 10, M1 (0,709) và cả A2 (0,737) cao hơn F.", "Ở người 10, M1 đạt 0,709 và A2 đạt 0,737, đều cao hơn F."),
    ("đã khóa trước khi mở test,", "đã khóa trước khi mở tập kiểm tra,"),
    ("Macro-F1 test tính lại so với bảng kết quả", "Macro-F1 kiểm tra tính lại so với bảng kết quả"),
    ("Unit test (số tham số, kích thước, che kênh, chia tập)", "Unit test về số tham số, kích thước, che kênh, chia tập"),
    ("**RQ2a. Đạt tiêu chí ở đợt chính nhưng chưa ổn định.**", "**RQ2a. Đạt ở đợt chính, chưa ổn định.**"),
    ("nên câu hỏi về kiến trúc (RQ1) chưa được ủng hộ.", "nên RQ1 chưa được ủng hộ."),
    ("Lỗi còn lại của mọi mô hình tập trung", "Lỗi còn lại của F tập trung"),
    ("Thứ hạng đảo ngược giữa hai tập cho thấy kết quả", "Thứ hạng đảo ngược giữa hai tập nghĩa là kết quả"),
]
USED = set()


def fx(text):
    for i, (a, b) in enumerate(FIX):
        if a in text:
            text = text.replace(a, b)
            USED.add(i)
    return text


def H1(text):
    global chap, fig_n, tab_n
    chap += 1
    fig_n = tab_n = 0
    title = doc.add_heading(f"CHƯƠNG {chap}. {text.upper()}", 1)
    title.paragraph_format.page_break_before = True


def H(text, level=2):
    doc.add_heading(text, level)


def math_text(parent, value):
    """Các chỉ số trong công thức là phần tử toán học có thể sửa trong Word."""
    matches = re.finditer(r"([A-Za-zΣμσ]′?|F1)_(?:\{([^{}]+)\}|([a-zA-Z0-9]+))", value)
    def literal(chunk):
        if chunk:
            r = OxmlElement("m:r")
            t = OxmlElement("m:t")
            t.set(qn("xml:space"), "preserve")
            t.text = chunk
            r.append(t)
            parent.append(r)
    cursor = 0
    for match in matches:
        literal(value[cursor:match.start()])
        sub = OxmlElement("m:sSub")
        base, suffix = OxmlElement("m:e"), OxmlElement("m:sub")
        math_text(base, match[1])
        math_text(suffix, match[2] or match[3])
        sub.extend([base, suffix])
        parent.append(sub)
        cursor = match.end()
    literal(value[cursor:])


def P(text, indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    text = fx(text)
    p = doc.add_paragraph()
    p.paragraph_format.alignment = align
    if indent:
        p.paragraph_format.first_line_indent = Cm(1)
    # **đậm**
    parts = text.split("**")
    for k, part in enumerate(parts):
        if part:
            for bit in re.split(r"(?<!\w)([hrnzPRμσ]_(?:t|c|64))(?!\w)", part):
                if re.fullmatch(r"[hrnzPRμσ]_(?:t|c|64)", bit):
                    eq = OxmlElement("m:oMath")
                    math_text(eq, bit)
                    p._p.append(eq)
                elif bit:
                    p.add_run(bit).bold = k % 2 == 1
    return p


def B(items):
    for t in items:
        t = fx(t)
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        parts = t.split("**")
        for k, part in enumerate(parts):
            if part:
                p.add_run(part).bold = k % 2 == 1


def EQ(text, num=""):
    from docx.enum.text import WD_TAB_ALIGNMENT
    p = doc.add_paragraph()
    ts = p.paragraph_format.tab_stops
    ts.add_tab_stop(Cm(8), WD_TAB_ALIGNMENT.CENTER)
    ts.add_tab_stop(Cm(16), WD_TAB_ALIGNMENT.RIGHT)
    p.add_run("\t")
    eq = OxmlElement("m:oMath")
    math_text(eq, text)
    p._p.append(eq)
    if num:
        p.add_run("\t" + num)


def FIGURE(name, caption, width=15.5):
    global fig_n
    fig_n += 1
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(FIG / f"{name}.png"), width=Cm(width))
    label = f"Hình {chap}.{fig_n}. {fx(caption)}"
    doc.add_paragraph(label, style="Chu thich hinh")
    FIGS.append(label)


def TABLE(caption, head, data, widths=None, align=None, bold_row=None):
    global tab_n
    tab_n += 1
    label = f"Bảng {chap}.{tab_n}. {fx(caption)}"
    head = [fx(h) for h in head]
    data = [[fx(str(v)) for v in row] for row in data]
    c = doc.add_paragraph(label, style="Chu thich bang")
    c.paragraph_format.keep_with_next = True
    c.paragraph_format.space_after = Pt(4)
    TABS.append(label)
    t = doc.add_table(rows=1 + len(data), cols=len(head))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for j, h in enumerate(head):
        cell = t.rows[0].cells[j]
        cell.text = ""
        r = cell.paragraphs[0].add_run(h)
        r.bold = True
        r.font.color.rgb = RGBColor(255, 255, 255)
        r.font.size = Pt(12)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        shade(cell, "1F4E5F")
        cell.paragraphs[0].paragraph_format.keep_with_next = True
    for i, row in enumerate(data, 1):
        for j, v in enumerate(row):
            cell = t.rows[i].cells[j]
            cell.text = ""
            r = cell.paragraphs[0].add_run(str(v))
            r.font.size = Pt(12)
            if bold_row is not None and i - 1 == bold_row:
                r.bold = True
            a = (align or "l" * len(head))[j]
            cell.paragraphs[0].alignment = {"l": WD_ALIGN_PARAGRAPH.LEFT, "c": WD_ALIGN_PARAGRAPH.CENTER,
                                            "r": WD_ALIGN_PARAGRAPH.RIGHT}[a]
            if i % 2 == 0:
                shade(cell, "F2F6F6")
    for row_i, row in enumerate(t.rows):
        row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
        for cell in row.cells:
            for p in cell.paragraphs:
                if len(data) <= 6 and row_i < len(data):
                    p.paragraph_format.keep_with_next = True
                if chap == "C":
                    for run in p.runs:
                        run.font.size = Pt(10.5)
                p.paragraph_format.space_after = Pt(1)
                p.paragraph_format.line_spacing = 1.1
                p.paragraph_format.first_line_indent = None
    # lặp lại hàng tiêu đề khi sang trang
    trPr = t.rows[0]._tr.get_or_add_trPr()
    th = OxmlElement("w:tblHeader"); th.set(qn("w:val"), "true"); trPr.append(th)
    if widths:
        t.autofit = False
        widths = [w * min(1, 16 / sum(widths)) for w in widths]
        for j, w in enumerate(widths):
            t.columns[j].width = Cm(w)
            for cell in t.columns[j].cells:
                cell.width = Cm(w)
    gap = doc.add_paragraph()
    gap.paragraph_format.line_spacing = Pt(3)
    gap.paragraph_format.space_after = Pt(0)


# ====================================================================== BÌA
def page_border(section):
    sectPr = section._sectPr
    pg = OxmlElement("w:pgBorders")
    pg.set(qn("w:offsetFrom"), "page")
    for side in ("top", "left", "bottom", "right"):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:val"), "double"); e.set(qn("w:sz"), "12"); e.set(qn("w:space"), "24"); e.set(qn("w:color"), "17324D")
        pg.append(e)
    sectPr.append(pg)


page_border(sec)


def C(text, size=13, bold=False, after=0, italic=False):
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.15
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.bold = bold
    r.italic = italic
    return p


C("ỦY BAN NHÂN DÂN THÀNH PHỐ HỒ CHÍ MINH", 13)
C("TRƯỜNG ĐẠI HỌC SÀI GÒN", 14, True)
C("KHOA TOÁN ỨNG DỤNG", 13, True)
C("-----oOo-----", 13, after=14)
p = doc.add_paragraph(); p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.add_run().add_picture(str(PROJECT / "bao_cao/sgu_logo.png"), width=Cm(3.6))
C("", after=10)
C("BÁO CÁO ĐỒ ÁN CUỐI KỲ", 18, True, after=4)
C("MÔN HỌC SÂU", 16, True, after=18)
C("NHẬN DẠNG HOẠT ĐỘNG NGƯỜI", 20, True)
C("TỪ CẢM BIẾN ĐIỆN THOẠI BẰNG CNN-GRU", 20, True, after=6)
C("Đánh giá trên người dùng mới và vai trò của từng nhóm tín hiệu", 14, italic=True, after=30)

info = doc.add_table(rows=5, cols=2)
info.alignment = WD_TABLE_ALIGNMENT.CENTER
rows_info = [("Giảng viên hướng dẫn:", "TS. Đỗ Như Tài"), ("Lớp:", "DDU1231"), ("Nhóm:", "20"),
             ("Sinh viên thực hiện:", "Phan Đồng Minh Quân (3123580038)"), ("", "Võ Minh Tiến (3123580053)")]
for i, (a, b) in enumerate(rows_info):
    for j, v in enumerate((a, b)):
        c = info.rows[i].cells[j]
        c.text = ""
        r = c.paragraphs[0].add_run(v)
        r.font.size = Pt(14)
        r.bold = j == 0
        c.width = Cm(5.5) if j == 0 else Cm(9)
C("", after=60)
C("TP. Hồ Chí Minh, tháng 12 năm 2026", 13, italic=True)

# phần thân: section mới, có số trang
body_sec = doc.add_section(WD_SECTION.NEW_PAGE)
body_sec.footer.is_linked_to_previous = False
fp = body_sec.footer.paragraphs[0]
fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
field(fp, "PAGE")
pgNum = OxmlElement("w:pgNumType"); pgNum.set(qn("w:start"), "1"); body_sec._sectPr.append(pgNum)
for s in body_sec._sectPr.findall(qn("w:pgBorders")):
    body_sec._sectPr.remove(s)

# ====================================================================== LỜI CAM ĐOAN
doc.add_heading("LỜI CAM ĐOAN", 1)
P("Nhóm 20 chịu trách nhiệm về thiết kế thí nghiệm, mã nguồn và nội dung trình bày. "
  "Các bảng kết quả đi kèm cấu hình huấn luyện, dự đoán và hướng dẫn tái lập trong Phụ lục C. "
  "Nhóm ghi nguồn dữ liệu, tài liệu tham khảo và phạm vi hỗ trợ của công cụ AI ở Phụ lục B.")
P("Tập kiểm tra không được dùng để chọn mô hình, siêu tham số hay checkpoint. Các thí nghiệm chạy thêm sau khi đã mở tập kiểm tra "
  "được ghi rõ là bổ sung ở mục 4.11 và không thay thế kết quả chính.")
_p = P("TP. Hồ Chí Minh, ngày 18 tháng 12 năm 2026", indent=False, align=WD_ALIGN_PARAGRAPH.RIGHT)
_p.paragraph_format.space_before = Pt(18)
P("**Nhóm 20**", indent=False, align=WD_ALIGN_PARAGRAPH.RIGHT)
page_break()

# ====================================================================== LỜI CẢM ƠN
doc.add_heading("LỜI CẢM ƠN", 1)
P("Nhóm 20 xin chân thành cảm ơn thầy TS. Đỗ Như Tài, giảng viên môn Học sâu, đã hướng dẫn nhóm trong suốt học phần. "
  "Những buổi học và góp ý của thầy giúp nhóm biết cách đặt câu hỏi nghiên cứu, thiết kế thí nghiệm có đối chứng "
  "và đánh giá mô hình một cách cẩn thận.")
P("Nhóm cũng cảm ơn Khoa Toán Ứng dụng, Trường Đại học Sài Gòn đã tạo điều kiện học tập, và nhóm tác giả bộ dữ liệu UCI HAR "
  "đã công bố dữ liệu để sinh viên có thể thực hành.")
P("Do thời gian và kiến thức còn hạn chế, báo cáo khó tránh khỏi thiếu sót. Nhóm rất mong nhận được góp ý của thầy để hoàn thiện đồ án.")
_p = P("TP. Hồ Chí Minh, ngày 18 tháng 12 năm 2026", indent=False, align=WD_ALIGN_PARAGRAPH.RIGHT)
_p.paragraph_format.space_before = Pt(18)
P("**Nhóm 20**", indent=False, align=WD_ALIGN_PARAGRAPH.RIGHT)
page_break()

# ====================================================================== TÓM TẮT, MỤC LỤC
doc.add_heading("TÓM TẮT", 1)
P("Đề tài xây dựng mô hình nhận dạng sáu hoạt động thường ngày (đi bộ, lên cầu thang, xuống cầu thang, ngồi, đứng, nằm) "
  "từ tín hiệu gia tốc kế và con quay của điện thoại đặt ở hông, sử dụng bộ dữ liệu công khai UCI HAR. "
  "Trọng tâm của đề tài là khả năng nhận dạng **người chưa xuất hiện khi huấn luyện**, vì vậy dữ liệu được chia theo người: "
  "16 người huấn luyện, 5 người xác thực và 9 người kiểm tra được khóa đến khi chốt checkpoint.")
P("Nhóm trả lời hai câu hỏi nghiên cứu. RQ1 hỏi khối GRU đặt sau bộ trích xuất CNN 1D có cải thiện Macro-F1 so với CNN lấy trung bình "
  "theo thời gian (M0, 12.358 tham số) và so với một CNN có số tham số gần bằng (M1, 37.190 tham số) hay không. "
  "RQ2 đo đóng góp của ba kênh con quay và ba kênh gia tốc toàn phần bằng hai biến thể ablation của mô hình đầy đủ. "
  "Năm cấu hình được huấn luyện từ đầu bằng PyTorch, mỗi cấu hình ba seed, cùng siêu tham số chọn qua 12 lượt dò trên tập xác thực.")
P("Trên 2.947 cửa sổ của 9 người kiểm tra, CNN-GRU đạt Macro-F1 0,9194 ± 0,0182, cao hơn M0 (0,9051) và M1 (0,9111), "
  "nhưng thua cả hai ở seed 53 và chậm hơn M0 khoảng 5 lần khi suy luận trên CPU. Kết quả chưa đạt tiêu chí đã đăng ký cho RQ1. "
  "Bỏ gia tốc toàn phần làm Macro-F1 giảm 0,0799, rõ nhất ở hai tư thế ngồi và đứng, và mức giảm lặp lại khi huấn luyện lại toàn bộ thí nghiệm. "
  "Đóng góp của con quay đạt tiêu chí ở đợt chính (+0,0205) nhưng chỉ còn +0,0049 ở đợt huấn luyện lại, nên được xem là còn bất định.")
P(f"Trong phân tích khám phá với năm seed trên CPU, việc che gia tốc cơ thể làm Macro-F1 giảm trung bình {num(A3['delta'])}. "
  "Cả năm lần so sánh đều cho chênh lệch dương. Mức giảm tập trung ở ba hoạt động di chuyển.")
P("**Từ khóa:** nhận dạng hoạt động, CNN 1D, GRU, ablation, UCI HAR.", indent=False)

page_break()
doc.add_heading("MỤC LỤC", 1)
field(doc.add_paragraph(), 'TOC \\o "1-3" \\h \\z \\u')
page_break()
doc.add_heading("DANH MỤC HÌNH", 1)
field(doc.add_paragraph(), 'TOC \\h \\z \\t "Chu thich hinh,1"')
doc.add_heading("DANH MỤC BẢNG", 1)
field(doc.add_paragraph(), 'TOC \\h \\z \\t "Chu thich bang,1"')
doc.add_heading("DANH MỤC TỪ VIẾT TẮT", 1)
abbr = [("CNN", "Convolutional Neural Network, mạng nơ-ron tích chập"),
        ("GRU", "Gated Recurrent Unit, đơn vị hồi tiếp có cổng"),
        ("GAP", "Global Average Pooling, lấy trung bình toàn cục theo trục thời gian"),
        ("BN", "Batch Normalization, chuẩn hóa theo lô"),
        ("HAR", "Human Activity Recognition, nhận dạng hoạt động người"),
        ("RQ", "Research Question, câu hỏi nghiên cứu"),
        ("F1, Macro-F1", "Trung bình điều hòa của precision và recall; Macro-F1 là trung bình F1 của 6 lớp"),
        ("M0, M1, F, A1, A2", "Năm cấu hình thí nghiệm chính, xem mục 3.4"),
        ("A3", "Biến thể khám phá che ba kênh gia tốc cơ thể, xem mục 4.11.4")]
TABLE_ABBR = abbr

# ====================================================================== LỜI MỞ ĐẦU
page_break()
doc.add_heading("LỜI MỞ ĐẦU", 1)
H("Lý do chọn đề tài")
P("Điện thoại thông minh ngày nay gần như ai cũng mang theo bên mình, và mỗi chiếc máy đều có sẵn gia tốc kế và con quay. "
  "Nếu nhận ra được người dùng đang đi, đứng, ngồi hay nằm chỉ từ hai cảm biến này, có thể làm các ứng dụng theo dõi vận động, "
  "nhắc người ngồi lâu đứng dậy hoặc hỗ trợ chăm sóc người cao tuổi mà không cần thêm thiết bị đeo nào.")
P("Nhóm chọn đề tài này vì ba lý do. Thứ nhất, tín hiệu cảm biến là chuỗi thời gian nhiều kênh, phù hợp để áp dụng CNN 1D "
  "và mạng hồi tiếp đã học trong môn Học sâu. Thứ hai, bộ dữ liệu UCI HAR được công bố rộng rãi, có nhãn rõ ràng và có mã người tham gia, "
  "nên nhóm có thể chia tập theo người và kiểm tra mô hình trên những người chưa từng thấy khi huấn luyện. "
  "Thứ ba, CNN-GRU thường được dùng cho bài toán này, nhưng thêm GRU cũng làm mô hình lớn hơn. Nhóm muốn tự kiểm tra xem khi giữ số tham số "
  "gần bằng nhau, khối GRU có còn giúp nhận dạng tốt hơn hay không, và mỗi nhóm cảm biến đóng góp bao nhiêu.")
H("Mục tiêu")
P("Xây dựng quy trình huấn luyện và đánh giá bằng PyTorch có thể chạy lại; so sánh CNN-GRU với hai mô hình CNN đối chứng; "
  "đo đóng góp của tín hiệu con quay và gia tốc toàn phần; làm ứng dụng minh họa bằng Streamlit.")
H("Đối tượng và phạm vi")
P("Đối tượng là sáu hoạt động thường ngày trong UCI HAR, đo bằng điện thoại đặt ở hông của 30 người. Đề tài dùng các cửa sổ tín hiệu "
  "2,56 giây do bộ dữ liệu cắt sẵn, không xét vị trí đặt máy khác và không xét thời điểm chuyển tư thế.")
H("Phương pháp thực hiện")
P("Dữ liệu được chia theo người thành 16 người huấn luyện, 5 người xác thực và 9 người kiểm tra. Năm cấu hình mô hình được huấn luyện từ đầu "
  "với cùng siêu tham số, mỗi cấu hình ba seed. Nhóm chốt cấu hình và checkpoint trên tập xác thực trước khi đánh giá trên tập kiểm tra. "
  "Các phân tích sau đó được ghi riêng. Nhóm báo cáo Macro-F1, khoảng tin cậy bootstrap theo người và độ trễ suy luận trên CPU.")
P("Nội dung chi tiết được trình bày trong năm chương, bố cục từng chương ghi ở mục 1.5.")

# ====================================================================== CHƯƠNG 1
H1("Giới thiệu")
H("1.1. Bối cảnh và ý nghĩa")
P("Điện thoại thông minh mang sẵn gia tốc kế và con quay. Khi người dùng mang máy theo người, hai cảm biến này ghi lại chuyển động "
  "của cơ thể với tần số vài chục mẫu mỗi giây. Từ tín hiệu đó có thể suy ra người dùng đang đi bộ, leo cầu thang hay đang ngồi yên. "
  "Ứng dụng nhật ký vận động, theo dõi mức độ hoạt động của người cao tuổi hoặc tự động chuyển chế độ của thiết bị đều cần một bộ phân loại "
  "như vậy chạy trực tiếp trên máy.")
P("Khó khăn chính không nằm ở việc đạt điểm cao trên dữ liệu đã thấy, mà ở việc mô hình hoạt động tốt với một người mới. "
  "Mỗi người có dáng đi, chiều cao, cách đặt máy khác nhau. Nếu chia dữ liệu ngẫu nhiên theo từng cửa sổ, các cửa sổ chồng lấp của cùng một người "
  "rơi vào cả tập huấn luyện lẫn tập kiểm tra, khiến điểm số cao hơn thực tế. Đề tài vì vậy đặt toàn bộ phép đánh giá trên những người "
  "không tham gia huấn luyện.")
H("1.2. Phát biểu bài toán")
TABLE("Đầu vào, đầu ra và phạm vi bài toán", ["Thành phần", "Mô tả"], [
    ("Đầu vào", "Một cửa sổ 2,56 giây gồm 128 thời điểm (50 Hz) của 9 kênh: gia tốc cơ thể x, y, z; gia tốc toàn phần x, y, z; vận tốc góc x, y, z"),
    ("Đầu ra", "Một nhãn trong 6 hoạt động: đi bộ, lên cầu thang, xuống cầu thang, ngồi, đứng, nằm"),
    ("Loại bài toán", "Phân lớp đa lớp chuỗi thời gian đa biến"),
    ("Người dùng mục tiêu", "Người phát triển ứng dụng nhật ký vận động; người dùng muốn xem lại hoạt động cơ bản trong ngày"),
    ("Phạm vi", "Điện thoại đặt ở hông, 6 hoạt động có trong UCI HAR; không xét phát hiện thời điểm chuyển tư thế, không xét vị trí đeo khác"),
], widths=[4, 12])
H("1.3. Mục tiêu và câu hỏi nghiên cứu")
P("Mục tiêu của đề tài là xây dựng một quy trình PyTorch tái lập được, so sánh CNN 1D với CNN-GRU trong điều kiện đối chứng công bằng, "
  "định lượng đóng góp của từng nhóm tín hiệu và minh họa suy luận bằng một ứng dụng Streamlit. Hai câu hỏi nghiên cứu và giả thuyết "
  "được chốt trong đề cương trước khi huấn luyện.")
TABLE("Câu hỏi nghiên cứu, giả thuyết và tiêu chí kết luận", ["RQ", "Câu hỏi", "Giả thuyết", "Đối chứng", "Tiêu chí kết luận"], [
    ("RQ1", "Khối GRU có cải thiện Macro-F1 trên người mới so với CNN không có hồi tiếp?",
     "H1: lợi ích vẫn xuất hiện khi số tham số được giữ gần bằng nhau", "F − M0, F − M1",
     "Δ trung bình ≥ 0,01 và dương ở cả 3 seed, với cả hai đối chứng"),
    ("RQ2a", "Ba kênh con quay đóng góp bao nhiêu?", "H2a: bỏ con quay làm Macro-F1 giảm", "F − A1", "Như trên"),
    ("RQ2b", "Ba kênh gia tốc toàn phần đóng góp bao nhiêu?", "H2b: bỏ gia tốc toàn phần làm Macro-F1 giảm", "F − A2", "Như trên"),
], widths=[1.4, 4.2, 4.2, 2.4, 4])
P("Ngưỡng 0,01 là mức chênh lệch nhóm xem là có ý nghĩa thực tiễn. Yêu cầu dương ở cả ba seed nhằm loại trừ trường hợp lợi thế chỉ đến từ "
  "một lần khởi tạo may mắn. Ngoài hai điều kiện này, nhóm báo cáo khoảng bootstrap 95% theo người để thể hiện mức biến thiên giữa chín người kiểm tra.")
H("1.4. Đóng góp của đề tài")
B(["Một thiết kế đối chứng tách được tác động của khối hồi tiếp khỏi tác động của việc tăng số tham số, nhờ đối chứng M1 lệch F chỉ 128 tham số.",
   "Hai biến thể ablation chỉ đổi một nhóm tín hiệu, giữ nguyên kiến trúc, số tham số, khởi tạo và thứ tự mini-batch.",
   "Đánh giá trên người mới với 3 seed, khoảng bootstrap theo người và một đợt huấn luyện lại toàn bộ để đo độ ổn định của kết luận.",
   "Kiểm chứng độc lập trên 45 checkpoint, bao gồm 15 lượt chính, 25 lượt CPU và 5 lượt khám phá A3.",
   "Ứng dụng Streamlit nhận một cửa sổ CSV và trả về hoạt động dự đoán cùng điểm của sáu lớp."])
P("Đề tài không đề xuất kiến trúc mới. CNN 1D và GRU là các khối đã có; phần của nhóm nằm ở cách đặt câu hỏi, thiết kế đối chứng và phân tích kết quả.")
H("1.5. Bố cục báo cáo")
P("Chương 2 trình bày cơ sở lý thuyết của CNN 1D, GRU và các nghiên cứu liên quan. Chương 3 mô tả dữ liệu, tiền xử lý, kiến trúc năm cấu hình, "
  "cấu hình huấn luyện và ma trận thí nghiệm. Chương 4 trình bày kết quả, ablation, phân tích lỗi và trả lời từng câu hỏi. "
  "Chương 5 tổng kết, nêu hạn chế và hướng phát triển.")

# ====================================================================== CHƯƠNG 2
H1("Cơ sở lý thuyết và nghiên cứu liên quan")
H("2.1. Tín hiệu cảm biến quán tính")
P("Gia tốc kế đo gia tốc tuyến tính theo ba trục của thiết bị, gồm cả thành phần trọng trường. Khi điện thoại đứng yên, gia tốc kế vẫn đo được "
  "khoảng 1 g hướng theo phương thẳng đứng, nên tín hiệu này cho biết hướng đặt máy. Con quay đo vận tốc góc quanh ba trục, phản ánh chuyển động "
  "xoay của cơ thể. Bộ UCI HAR tách gia tốc toàn phần thành phần trọng trường và phần gia tốc cơ thể bằng bộ lọc thông thấp [1, 2].")
P("Từ đặc điểm vật lý này có thể dự đoán hai nhóm hoạt động cần thông tin khác nhau. Các hoạt động di chuyển tạo dao động lặp lại rõ ở cả gia tốc "
  "và con quay. Các tư thế tĩnh gần như không có dao động; khác biệt giữa ngồi, đứng và nằm chủ yếu nằm ở hướng của trọng trường so với thân máy, "
  "tức là ở gia tốc toàn phần. Giả thuyết H2b dựa trên nhận xét này.")
H("2.2. Mạng tích chập một chiều")
P("Lớp Conv1d trượt một bộ lọc dọc trục thời gian. Với đầu vào có C kênh, đầu ra tại vị trí t của bộ lọc thứ k là:")
EQ("y_k(t) = b_k + Σ_c Σ_{i=0,…,K−1} w_{k,c,i} · x_c(t + i − ⌊K/2⌋)", "(2.1)")
P("Mỗi bộ lọc học một mẫu biến thiên ngắn, chẳng hạn một nhịp bước chân. Với nhân K = 5 và đệm 2 ở mỗi phía, độ dài chuỗi được giữ nguyên. "
  "Hai lớp tích chập liên tiếp cho trường tiếp nhận 9 thời điểm; sau phép MaxPool kích thước 2, mỗi vị trí đầu ra tóm tắt khoảng 0,2 giây tín hiệu. "
  "Chuẩn hóa theo lô (BN) ổn định phân bố kích hoạt giữa các lô, ReLU tạo phi tuyến và Dropout giảm phụ thuộc vào từng đặc trưng riêng lẻ.")
P("Sau bộ trích xuất, cần một bước tổng hợp 64 vị trí thời gian thành một vectơ. Cách đơn giản nhất là lấy trung bình toàn cục (GAP). "
  "GAP bất biến với vị trí: mô hình chỉ biết một mẫu xuất hiện nhiều hay ít trong cửa sổ, không biết mẫu đó xuất hiện trước hay sau mẫu khác.")
H("2.3. Mạng hồi tiếp GRU")
P("GRU [4] xử lý chuỗi đặc trưng theo thứ tự và giữ một trạng thái ẩn h_t. Hai cổng học được quyết định bao nhiêu thông tin cũ được giữ lại. "
  "Theo cách cài đặt của PyTorch [5], tại bước t:")
EQ("r_t = σ(W_ir x_t + b_ir + W_hr h_{t−1} + b_hr)", "(2.2)")
EQ("z_t = σ(W_iz x_t + b_iz + W_hz h_{t−1} + b_hz)", "(2.3)")
EQ("n_t = tanh(W_in x_t + b_in + r_t ⊙ (W_hn h_{t−1} + b_hn))", "(2.4)")
EQ("h_t = (1 − z_t) ⊙ n_t + z_t ⊙ h_{t−1}", "(2.5)")
P("Cổng đặt lại r_t quyết định phần trạng thái cũ dùng để tạo ứng viên n_t; cổng cập nhật z_t quyết định trạng thái mới nghiêng về ứng viên hay "
  "về trạng thái cũ. Với đầu vào và trạng thái ẩn cùng 64 chiều, một tầng GRU có 3 × (64 × 64 + 64 × 64 + 64 + 64) = 24.960 tham số. "
  "So với LSTM, GRU có ít cổng hơn nên gọn hơn khoảng một phần tư ở cùng kích thước, phù hợp với mục tiêu giữ mô hình nhỏ.")
P("Khác với GAP, trạng thái cuối h_64 phụ thuộc vào thứ tự các đặc trưng. Nếu thứ tự xuất hiện của các mẫu ngắn mang thông tin phân biệt hoạt động, "
  "GRU có thể khai thác được, còn GAP thì không. Đây là cơ sở của giả thuyết H1.")
H("2.4. Nghiên cứu liên quan")
P("Anguita và cộng sự [2] giới thiệu bộ UCI HAR cùng 561 đặc trưng thủ công trích từ miền thời gian và tần số, dùng cho bộ phân loại SVM. "
  "Ordóñez và Roggen [3] đề xuất DeepConvLSTM, ghép các lớp tích chập với LSTM để học trực tiếp từ tín hiệu thô của cảm biến đeo, "
  "và cho thấy lớp hồi tiếp có ích trên các bộ dữ liệu hoạt động nhiều lớp. Hướng ghép CNN với mạng hồi tiếp của đề tài kế thừa ý tưởng này, "
  "thay LSTM bằng GRU một tầng để giữ quy mô dưới 40.000 tham số.")
P("Một điểm khiến các kết quả công bố khó so sánh trực tiếp là cách chia dữ liệu. Nhiều thí nghiệm chia ngẫu nhiên theo cửa sổ, trong khi đề tài này "
  "chia theo người và chọn mọi siêu tham số trên một tập xác thực gồm người riêng. Vì vậy nhóm không so sánh con số của mình với các công bố khác, "
  "mà so sánh các cấu hình của nhóm với nhau trong cùng điều kiện.")
P("Sau DeepConvLSTM, nhiều nghiên cứu tiếp tục học đặc trưng trực tiếp từ tín hiệu thô. Yang và cộng sự [8] dùng CNN trên chuỗi thời gian "
  "nhiều kênh, cho thấy các lớp tích chập tự học được đặc trưng cục bộ mà không cần thiết kế thủ công. Ignatov [9] kết hợp CNN trên gia tốc kế "
  "với một số đặc trưng thống kê đơn giản và đánh giá trên chính UCI HAR, hướng tới suy luận thời gian thực trên thiết bị. Hammerla và cộng sự [10] "
  "so sánh có hệ thống mạng truyền thẳng, CNN và LSTM trên ba bộ dữ liệu cảm biến đeo, và nhận thấy kết quả của mạng hồi tiếp rất nhạy với siêu tham số. "
  "Nhận xét này gần với điều nhóm gặp ở mục 4.9: lợi thế của khối GRU thay đổi theo seed và theo lần huấn luyện.")
P("Ngoài mạng hồi tiếp, hai hướng hiện đại để mô hình hóa chuỗi là mạng tích chập thời gian TCN [11], dùng tích chập nhân quả có độ giãn để mở rộng "
  "trường tiếp nhận, và Transformer [12], dùng cơ chế tự chú ý giữa mọi cặp thời điểm. Cả hai xử lý song song nên tránh được độ trễ tuần tự của GRU, "
  "nhưng Transformer thường cần nhiều dữ liệu hơn mức 16 người huấn luyện của đề tài. Nhóm chưa cài đặt hai hướng này và để lại cho phần phát triển. "
  "Thay vào đó, nhóm bổ sung một mốc so sánh cổ điển: SVM và Logistic Regression trên 561 đặc trưng thủ công mà Anguita và cộng sự [2] công bố cùng "
  "bộ dữ liệu, chạy trên cùng cách chia theo người (mục 4.11.1).")
H("2.5. Phương pháp đối chứng và ablation")
P("Khi so mô hình có GRU với mô hình không có GRU, hai yếu tố thay đổi cùng lúc: cơ chế xử lý tuần tự và số tham số (37.318 so với 12.358). "
  "Nếu F tốt hơn M0, chưa thể nói lợi ích đến từ hồi tiếp hay chỉ từ việc có nhiều tham số hơn. Đối chứng M1 giải quyết điều này: M1 thay GRU bằng "
  "hai lớp tích chập 1×1 xử lý từng vị trí độc lập rồi lấy trung bình, có 37.190 tham số, lệch F 0,34%. Nếu F vượt cả M0 lẫn M1, lợi ích "
  "khó giải thích bằng quy mô.")
P("Ablation trong đề tài bỏ thông tin của một nhóm kênh bằng cách đặt ba kênh đó bằng 0 sau chuẩn hóa, tương đương thay tín hiệu bằng giá trị trung bình "
  "của tập huấn luyện. Cách này giữ nguyên 9 kênh đầu vào, kiến trúc và số tham số, nên chênh lệch giữa F và A1, A2 chỉ phản ánh thông tin bị bỏ đi. "
  "Vì gia tốc toàn phần và gia tốc cơ thể có liên hệ vật lý, ablation đo phần thông tin bổ sung của một nhóm kênh khi các kênh còn lại vẫn hiện diện, "
  "không đo giá trị tuyệt đối của cảm biến đó.")
H("2.6. Lý do chọn giải pháp")
P("Dữ liệu là chuỗi ngắn cố định 128 điểm, nên hai lớp CNN 1D đủ để trích đặc trưng cục bộ và một tầng GRU đủ để xử lý 64 bước. "
  "Mô hình nhỏ chỉ mất vài giây mỗi lượt huấn luyện, nhờ đó nhóm chạy được ba seed và lặp lại toàn bộ thí nghiệm. "
  "Tín hiệu thô của UCI HAR không có mô hình pretrained phổ biến, nên mọi mô hình được huấn luyện từ đầu trong cùng điều kiện. "
  "Vì ứng dụng mục tiêu chạy trên điện thoại, nhóm đo thêm độ trễ suy luận để so chi phí.")

# ====================================================================== CHƯƠNG 3
H1("Dữ liệu và phương pháp")
H("3.1. Bộ dữ liệu UCI HAR")
P("Bộ Human Activity Recognition Using Smartphones [1] được công bố trên kho UCI Machine Learning Repository theo giấy phép CC BY 4.0. "
  "Ba mươi tình nguyện viên đeo điện thoại ở hông và thực hiện sáu hoạt động. Tín hiệu được lấy mẫu 50 Hz, chia thành cửa sổ 2,56 giây "
  "chồng lấp 50%, tổng cộng 10.299 cửa sổ có nhãn [2]. Các mô hình học sâu dùng 9 kênh tín hiệu trong thư mục Inertial Signals; bảng 561 đặc trưng thủ công chỉ dùng cho baseline cổ điển ở mục 4.11.1.")
TABLE("Thông tin bộ dữ liệu", ["Thuộc tính", "Giá trị"], [
    ("Nguồn", "UCI Machine Learning Repository, DOI 10.24432/C54S4K"),
    ("Giấy phép", "CC BY 4.0"),
    ("Số người", "30 (21 người thuộc tập train chính thức, 9 người thuộc tập test chính thức)"),
    ("Số cửa sổ", "10.299 (7.352 train chính thức, 2.947 test chính thức)"),
    ("Kích thước một mẫu", "9 kênh × 128 thời điểm, float32"),
    ("Đơn vị", "Gia tốc theo g, vận tốc góc theo rad/s"),
    ("Nhãn", "6 hoạt động, mã 1 đến 6"),
], widths=[4.5, 11.5])
H("3.2. Khám phá dữ liệu")
H("3.2.1. Chất lượng dữ liệu", 3)
P("Bộ đọc dữ liệu kiểm tra số dòng của tín hiệu, nhãn và mã người phải khớp nhau, nhãn nằm trong khoảng 1 đến 6 và không có giá trị NaN hay vô hạn. "
  "Toàn bộ dữ liệu vượt qua các kiểm tra này; không có cửa sổ trùng lặp trong từng tập. Để chắc chắn bộ kiểm tra hoạt động, nhóm cố ý đưa vào "
  "ba lỗi (thiếu một dòng mã người, sai nhãn, chèn NaN) và cả ba đều bị phát hiện.")
H("3.2.2. Phân bố lớp và phân bố theo người", 3)
P("Phân bố lớp tương đối cân bằng. Trên tập huấn luyện, lớp ít nhất là xuống cầu thang với 750 cửa sổ, lớp nhiều nhất là đứng với 1.069 cửa sổ, "
  "tỷ lệ chênh khoảng 1,4 lần. Mức mất cân bằng này không cần trọng số lớp, nhưng nhóm vẫn chọn Macro-F1 làm độ đo chính để mỗi lớp có trọng số như nhau.")
FIGURE("f01_phan_bo_lop", "Số cửa sổ theo hoạt động ở ba tập sau khi chia theo người")
P("Mỗi người đóng góp từ 281 đến 409 cửa sổ. Vì số cửa sổ của mỗi người không đều, một người có nhiều lỗi có thể kéo điểm trung bình xuống đáng kể. "
  "Nhóm do đó báo cáo thêm kết quả theo từng người ở Chương 4.")
FIGURE("f02_cua_so_theo_nguoi", "Số cửa sổ của từng người và tập mà người đó được xếp vào")
H("3.2.3. Đặc trưng tín hiệu của sáu hoạt động", 3)
P("Hình 3.3 cho thấy sự khác biệt mà mô hình cần học. Ba hoạt động di chuyển có dao động lặp lại với biên độ khoảng 1 g ở gia tốc toàn phần và "
  "khoảng 1 đến 2 rad/s ở con quay. Ba tư thế tĩnh gần như phẳng; điểm khác nhau nằm ở mức trung bình của từng trục gia tốc toàn phần. "
  "Ở tư thế nằm, trọng trường chuyển sang trục khác so với ngồi và đứng, nên hai tư thế ngồi và đứng là cặp khó tách nhất.")
FIGURE("f03_tin_hieu_mau", "Một cửa sổ ngẫu nhiên của mỗi hoạt động: gia tốc toàn phần (hàng trên) và con quay (hàng dưới)", 16)
P("Trên tập huấn luyện, 98% giá trị gia tốc cơ thể trên trục x nằm trong khoảng −0,47 g đến 0,71 g, còn gia tốc toàn phần trục x có trung vị 0,95 g và con quay trục x nằm trong khoảng −1,28 đến 1,18 rad/s. "
  "Thang đo giữa các nhóm kênh khác nhau rõ rệt, nên cần chuẩn hóa từng kênh trước khi đưa vào mạng.")
H("3.3. Tiền xử lý và chia tập")
H("3.3.1. Chia theo người", 3)
P("Nhóm giữ nguyên 9 người của tập test chính thức. Hai mươi mốt người còn lại được chia thành 16 người huấn luyện và 5 người xác thực bằng "
  "GroupShuffleSplit với test_size = 5 và random_state = 38, dùng mã người làm nhóm. Kết quả chia được lưu trong split_manifest.json cùng mã băm SHA-256.")
TABLE("Kết quả chia tập theo người", ["Tập", "Mã người", "Số người", "Số cửa sổ", "Vai trò"], [
    ("Huấn luyện", "1, 3, 5, 6, 7, 8, 14, 16, 17, 19, 21, 26, 27, 28, 29, 30", "16", "5.606", "Học trọng số, tính mean và std"),
    ("Xác thực", "11, 15, 22, 23, 25", "5", "1.746", "Chọn lr, dropout, epoch"),
    ("Kiểm tra", "2, 4, 9, 10, 12, 13, 18, 20, 24", "9", "2.947", "Đánh giá sau khi khóa checkpoint"),
], widths=[2.6, 6.2, 1.8, 2, 3.4], align="llccl")
H("3.3.2. Kiểm soát rò rỉ dữ liệu", 3)
P("Hai cửa sổ liên tiếp của cùng một người chia sẻ 64 trên 128 thời điểm. Chia theo người loại bỏ nguồn rò rỉ này. Để kiểm tra thêm, nhóm so khớp "
  "nửa cuối của mỗi cửa sổ ở một tập với nửa đầu của mọi cửa sổ ở tập khác trên cả chín kênh. Cả sáu chiều so sánh giữa ba tập đều cho 0 cặp trùng. "
  "Phép thử với một cặp chồng lấp đã biết trong cùng tập phát hiện đúng cặp đó, cho thấy phép so khớp hoạt động.")
P("Quy tắc sử dụng tập kiểm tra được cố định trước: tập test không được dùng để chọn epoch, siêu tham số, biến thể ablation hay checkpoint cho demo. "
  "Mười lăm checkpoint chính được khóa bằng mã băm SHA-256 và quyết định chọn checkpoint demo được commit trước khi chấm test.")
H("3.3.3. Chuẩn hóa", 3)
P("Mỗi kênh c được chuẩn hóa bằng trung bình μ_c và độ lệch chuẩn σ_c tính trên toàn bộ cửa sổ của 16 người huấn luyện:")
EQ("x′_c(t) = (x_c(t) − μ_c) / max(σ_c, 10⁻⁸)", "(3.1)")
P("Cùng bộ tham số được áp dụng cho tập xác thực và tập kiểm tra. Sau chuẩn hóa, trung bình và độ lệch chuẩn của từng kênh trên tập huấn luyện "
  "được kiểm tra lại với sai số tuyệt đối tối đa 10⁻⁶. Nhóm không dùng tăng cường dữ liệu để các cấu hình chỉ khác nhau ở thành phần đang được kiểm tra.")
H("3.4. Kiến trúc mô hình")
P("Cả năm cấu hình dùng chung bộ trích xuất CNN 1D và lớp phân loại tuyến tính. Chúng chỉ khác nhau ở khối tổng hợp đặt giữa hai phần này, "
  "hoặc ở dữ liệu đầu vào (với hai biến thể ablation). Hình 3.4 mô tả toàn bộ luồng xử lý.")
FIGURE("f04_kien_truc", "Kiến trúc chung và năm cấu hình thí nghiệm", 16)
TABLE("Kích thước tensor và số tham số qua từng lớp của F", ["Lớp", "Kích thước đầu ra", "Số tham số"], [
    ("Đầu vào", "B × 9 × 128", "0"),
    ("Conv1d(9, 32, k=5, pad=2)", "B × 32 × 128", "1.472"),
    ("BatchNorm1d(32), ReLU", "B × 32 × 128", "64"),
    ("Conv1d(32, 64, k=5, pad=2)", "B × 64 × 128", "10.304"),
    ("BatchNorm1d(64), ReLU", "B × 64 × 128", "128"),
    ("MaxPool1d(2), Dropout(0,3)", "B × 64 × 64", "0"),
    ("Chuyển trục", "B × 64 × 64 (thời gian × đặc trưng)", "0"),
    ("GRU(64, 64), lấy h cuối", "B × 64", "24.960"),
    ("Linear(64, 6)", "B × 6", "390"),
    ("Tổng", "", "37.318"),
], widths=[6, 6, 3], align="lcr", bold_row=9)
TABLE("Năm cấu hình thí nghiệm", ["Mã", "Khối tổng hợp", "Đầu vào", "Số tham số", "Vai trò"], [
    ("M0", "Trung bình theo thời gian (GAP)", "9 kênh", "12.358", "Baseline"),
    ("M1", "Conv1d 64→192→64 (k=1), ReLU, rồi GAP", "9 kênh", "37.190", "Đối chứng cùng quy mô, không hồi tiếp"),
    ("F", "GRU 1 tầng, 64 đơn vị, trạng thái cuối", "9 kênh", "37.318", "Mô hình đầy đủ"),
    ("A1", "Như F", "Con quay đặt 0", "37.318", "Ablation RQ2a"),
    ("A2", "Như F", "Gia tốc toàn phần đặt 0", "37.318", "Ablation RQ2b"),
], widths=[1.3, 5.6, 3.3, 2.2, 4], align="clccl")
H("3.5. Cấu hình huấn luyện")
P("Mọi mô hình được huấn luyện từ đầu, không dùng trọng số pretrained. Hàm mất mát là entropy chéo không trọng số trên 6 logits:")
EQ("L = −(1/N) Σ_n log [ exp(z_{n,y_n}) / Σ_k exp(z_{n,k}) ]", "(3.2)")
TABLE("Cấu hình huấn luyện dùng chung", ["Thành phần", "Giá trị"], [
    ("Bộ tối ưu", "AdamW, weight decay 10⁻⁴"),
    ("Tốc độ học, dropout", "Chọn qua 12 lượt dò: lr 0,001, dropout 0,3"),
    ("Kích thước lô", "128, chỉ xáo trộn tập huấn luyện"),
    ("Bộ lập lịch", "ReduceLROnPlateau theo Macro-F1 xác thực, mode max, factor 0,5, patience 3"),
    ("Dừng sớm", "Sau 8 epoch không cải thiện Macro-F1 xác thực"),
    ("Trần epoch", "60 cho lượt chính, 20 cho lượt dò, 100 cho đợt bổ sung"),
    ("Giới hạn gradient", "Chuẩn L2 không vượt quá 1"),
    ("Chọn checkpoint", "Epoch có Macro-F1 xác thực cao nhất; nếu bằng nhau chọn epoch sớm hơn"),
    ("Seed", "17 cho lượt dò; 38, 53, 91 cho lượt chính; thêm 64, 77 ở đợt bổ sung"),
    ("Lưu trữ", "Trọng số, trạng thái optimizer, scheduler, RNG và log mỗi epoch, cho phép tiếp tục khi bị ngắt"),
], widths=[4.5, 11.5])
P("Với cùng một seed, F, A1 và A2 dùng cùng trọng số khởi tạo và cùng thứ tự mini-batch. Nhờ vậy, chênh lệch giữa chúng không đến từ khởi tạo. "
  "Unit test xác nhận điều này: với cùng seed và đầu vào đã che kênh tương ứng, đầu ra của A1 và A2 trùng với đầu ra của F.")
H("3.6. Dò siêu tham số")
P("Ngân sách dò được giới hạn để các kiến trúc nhận cùng mức tinh chỉnh. Bốn tổ hợp tốc độ học {0,001; 0,0003} × dropout {0,1; 0,3} được thử "
  "trên M0, M1 và F với seed 17, tối đa 20 epoch, tổng 12 lượt. Mỗi tổ hợp nhận điểm là trung bình Macro-F1 xác thực tốt nhất của ba kiến trúc. "
  "Tổ hợp có điểm cao nhất được dùng cho cả năm cấu hình, kể cả A1 và A2, không tinh chỉnh riêng.")
H("3.7. Độ đo đánh giá")
P("Với mỗi lớp c, precision P_c là tỷ lệ dự đoán đúng trong số cửa sổ được dự đoán là c, recall R_c là tỷ lệ cửa sổ của lớp c được nhận đúng:")
EQ("F1_c = 2 · P_c · R_c / (P_c + R_c)", "(3.3)")
EQ("Macro-F1 = (1/6) Σ_c F1_c,     Balanced accuracy = (1/6) Σ_c R_c", "(3.4)")
P("Macro-F1 là độ đo chính. Kết quả mỗi cấu hình là trung bình ± độ lệch chuẩn mẫu qua 3 seed, hoặc 5 seed ở đợt bổ sung. Chênh lệch giữa hai cấu hình được ghép theo seed: "
  "Δ_s = F1(F, s) − F1(đối chứng, s), sau đó lấy trung bình ba giá trị Δ_s.")
P("Để mô tả mức biến thiên do chọn người kiểm tra, nhóm dùng bootstrap ghép cặp theo người: rút có hoàn lại 9 mã người từ 9 người kiểm tra, giữ toàn bộ "
  "cửa sổ của người được rút, tính Δ trung bình trên mẫu đó cho cả hai mô hình, lặp 2.000 lần với seed 38 và lấy phân vị 2,5% và 97,5%. "
  "Khoảng này phản ánh biến thiên giữa các người với trọng số đã cố định, không bao gồm biến thiên của quá trình huấn luyện.")
P("Chi phí được đo bằng số tham số, thời gian huấn luyện và độ trễ suy luận. Độ trễ đo trên CPU một luồng, batch 1, mô hình ở chế độ eval và "
  "inference_mode, làm nóng 50 lượt rồi đo 1.000 lượt; báo cáo trung vị và phân vị 95.")
H("3.8. Ma trận thí nghiệm")
TABLE("Ma trận RQ và thí nghiệm", ["Thí nghiệm", "Thay đổi", "Giữ cố định", "Độ đo", "RQ"], [
    ("Dò cấu hình (12 lượt)", "lr và dropout", "Split, scaler, seed 17, trần 20 epoch", "Macro-F1 xác thực", "Chọn cấu hình"),
    ("M0 × 3 seed", "Khối tổng hợp: GAP", "Split, scaler, lr, dropout, trần 60, seed", "Macro-F1 test, độ trễ", "RQ1"),
    ("M1 × 3 seed", "Khối tổng hợp: Conv 1×1 + GAP", "Như trên", "Macro-F1 test, độ trễ", "RQ1"),
    ("F × 3 seed", "Mô hình đầy đủ", "Như trên", "Macro-F1 test, độ trễ", "RQ1, RQ2"),
    ("A1 × 3 seed", "Bỏ 3 kênh con quay", "Kiến trúc F, khởi tạo, thứ tự lô", "Macro-F1, F1 theo lớp", "RQ2a"),
    ("A2 × 3 seed", "Bỏ 3 kênh gia tốc toàn phần", "Kiến trúc F, khởi tạo, thứ tự lô", "Macro-F1, F1 theo lớp", "RQ2b"),
    ("Huấn luyện lại (27 lượt)", "Không đổi, chạy lại từ đầu", "Toàn bộ quy trình", "Độ ổn định của Δ", "RQ1, RQ2"),
    ("Bổ sung: 25 lượt CPU tất định", "Thêm seed 64, 77; trần 100 epoch", "lr, dropout, quy tắc chọn checkpoint", "Δ, bootstrap", "RQ1, RQ2"),
    ("A3 × 5 seed", "Che 3 kênh gia tốc cơ thể", "Cùng thiết lập với F trên CPU", "Δ, F1 theo lớp", "Khám phá"),
    ("Bổ sung: baseline cổ điển", "561 đặc trưng thay tín hiệu thô", "Cách chia theo người", "Macro-F1 kiểm tra", "Mốc so sánh"),
    ("Bổ sung: saliency", "Không huấn luyện thêm", "3 checkpoint F đợt chính", "Tỷ lệ theo kênh", "RQ2"),
], widths=[3.6, 3.8, 4.4, 3, 1.8], align="llllc")

# ====================================================================== CHƯƠNG 4
H1("Thực nghiệm, kết quả và thảo luận")
H("4.1. Môi trường thực nghiệm")
TABLE("Môi trường thực nghiệm", ["Thành phần", "Cấu hình"], [
    ("Phần cứng huấn luyện", "Laptop có GPU NVIDIA GeForce RTX 3050 6 GB"),
    ("Phần mềm", "Python 3.12.16, PyTorch 2.8.0, CUDA 12.8, scikit-learn, NumPy"),
    ("Đo độ trễ", "CPU của cùng máy, 1 luồng, batch 1"),
    ("Số lượt huấn luyện", "54 lượt: 2 đợt × (12 lượt dò + 15 lượt chính)"),
    ("Thời gian một lượt chính", "Khoảng 2 đến 13 giây tùy cấu hình"),
    ("Đợt bổ sung CPU", f"25 lượt trên CPU 4 luồng, Python 3.14, PyTorch 2.14, bật chế độ tất định. Mỗi lượt mất {min(float(r['epoch_seconds']) for r in CPUR):.0f} đến {max(float(r['epoch_seconds']) for r in CPUR):.0f} giây."),
    ("Khám phá A3", "5 lượt che gia tốc cơ thể, cùng cấu hình với F của đợt CPU."),
], widths=[5, 11])
H("4.2. Kết quả dò siêu tham số")
P("Tổ hợp lr 0,001 và dropout 0,3 đạt điểm trung bình cao nhất, 0,96950. Tổ hợp đứng thứ hai (lr 0,001, dropout 0,1) đạt 0,96899, "
  "chỉ kém 0,00051. Khoảng cách này quá nhỏ để kết luận dropout 0,3 tốt hơn; lượt dò chỉ đóng vai trò một quy tắc chọn cấu hình chung, "
  "được áp dụng nhất quán cho mọi mô hình. Khi huấn luyện lại toàn bộ, lượt dò chọn lại đúng tổ hợp này.")
FIGURE("f05_pilot", "Macro-F1 xác thực của 12 lượt dò; vùng tô xám là tổ hợp được chọn", 14)
P("Hình 4.1 còn cho thấy một hiện tượng sẽ lặp lại ở các lượt chính: trên tập xác thực, M0 luôn cao nhất và F luôn thấp nhất, ở mọi tổ hợp siêu tham số.")
H("4.3. Quá trình huấn luyện")
FIGURE("f06_duong_hoc", "Macro-F1 xác thực theo epoch của 15 lượt chính; chấm đen là epoch được chọn", 16)
P("M0 và M1 đạt Macro-F1 xác thực cao nhất rất sớm, ở epoch 2 hoặc 3, rồi dừng sau 10 đến 11 epoch. F chọn epoch 5 đến 12, A1 từ 2 đến 19. "
  "A2 học chậm hơn hẳn: epoch được chọn là 43, 56 và 49, và lượt seed 53 chạy hết trần 60 epoch. Như vậy A2 có thể chưa hội tụ hoàn toàn, "
  "nên nhóm đối chiếu thêm điểm xác thực trước và sau epoch 60 trên cùng lịch sử học ở mục 4.11.2.")
FIGURE("f07_loss_F38", "Loss và Macro-F1 xác thực của lượt F seed 38", 13)
P("Ở lượt F seed 38, loss huấn luyện tiếp tục giảm sau epoch 11, trong khi Macro-F1 xác thực giảm từ 0,9608 xuống 0,9506 ở epoch 19. "
  "Quy tắc dừng sớm giữ checkpoint epoch 11. Tại epoch được chọn của seed 38 và 91, loss xác thực của F (0,16 và 0,18) cao hơn loss huấn luyện (0,11 và 0,12), "
  "cho thấy mô hình bắt đầu khớp riêng với 16 người huấn luyện. Với M0, loss xác thực tại epoch chọn lại thấp hơn loss huấn luyện, vì checkpoint "
  "được lấy khi mô hình còn ở giai đoạn đầu và dropout chỉ tác động lúc huấn luyện.")
H("4.4. Kết quả trên tập xác thực")
TABLE("Macro-F1 trên 5 người xác thực (trung bình ± độ lệch chuẩn, 3 seed)", ["Mô hình", "Macro-F1 xác thực", "Epoch chọn (3 seed)"], [
    ("M0 CNN-GAP", "0,9821 ± 0,0084", "2, 2, 3"),
    ("M1 CNN-MLP-GAP", "0,9770 ± 0,0082", "3, 2, 2"),
    ("F CNN-GRU", "0,9545 ± 0,0084", "11, 5, 12"),
    ("A1 bỏ con quay", "0,9538 ± 0,0052", "11, 2, 19"),
    ("A2 bỏ gia tốc toàn phần", "0,8280 ± 0,0340", "43, 56, 49"),
], widths=[5, 5, 4], align="lcc")
P("Trên tập xác thực, F thua M0 ở cả 3 seed, với mức chênh từ −0,012 đến −0,044. Nếu dừng ở đây, nhóm sẽ kết luận GRU không giúp ích. "
  "Tuy nhiên tập xác thực chỉ có 5 người, và quy tắc đã đăng ký yêu cầu trả lời RQ trên tập kiểm tra. Toàn bộ 15 checkpoint được khóa "
  "trước khi mở tập kiểm tra.")
H("4.5. Kết quả trên 9 người kiểm tra")
TABLE("Kết quả trên tập kiểm tra (2.947 cửa sổ, 3 seed)", ["Mô hình", "Tham số", "Macro-F1", "Accuracy", "Balanced acc.", "Trễ p50 / p95 (ms)"], [
    ("M0 CNN-GAP", "12.358", "0,9051 ± 0,0052", "0,9042", "0,9061", "0,42 / 0,58"),
    ("M1 CNN-MLP-GAP", "37.190", "0,9111 ± 0,0040", "0,9109", "0,9126", "0,54 / 0,89"),
    ("F CNN-GRU", "37.318", "0,9194 ± 0,0182", "0,9191", "0,9204", "2,14 / 3,75"),
    ("A1 bỏ con quay", "37.318", "0,8989 ± 0,0284", "0,8996", "0,9005", "1,96 / 2,59"),
    ("A2 bỏ gia tốc toàn phần", "37.318", "0,8395 ± 0,0366", "0,8384", "0,8425", "1,97 / 2,49"),
], widths=[4.3, 1.8, 3.1, 2, 2.3, 3], align="lrcccc", bold_row=2)
FIGURE("f08_ket_qua_test", "Macro-F1 trên tập kiểm tra theo cấu hình, đợt chính và đợt huấn luyện lại", 15)
P("Thứ tự trên tập kiểm tra đảo ngược so với tập xác thực: F cao nhất, tiếp theo là M1 rồi M0. Mức giảm từ xác thực sang kiểm tra cũng khác nhau: "
  "M0 giảm 0,077, M1 giảm 0,066, còn F chỉ giảm 0,035. Một cách giải thích là M0 và M1 được chọn ở epoch 2 đến 3, khi mô hình phù hợp tốt với 5 người "
  "xác thực nhưng chưa học đủ để tổng quát sang 9 người khác. Năm người là một mẫu nhỏ, nên việc chọn epoch theo tập xác thực có độ nhiễu đáng kể. "
  "Đây là một hạn chế của thiết kế, được kiểm tra thêm bằng 5 seed ở mục 4.11.2.")
P("F cũng có độ lệch chuẩn lớn nhất trong ba kiến trúc (0,0182 so với 0,0052 của M0). Seed 53 của F chọn checkpoint ở epoch 5 và đạt 0,8984, "
  "thấp hơn hai seed còn lại khoảng 0,03. Tương tự, A1 seed 53 chọn epoch 2 và đạt 0,8661. Các lượt chọn checkpoint sớm đều cho điểm test thấp hơn.")
H("4.6. Ablation và chênh lệch ghép cặp")
TABLE("Chênh lệch Macro-F1 ghép theo seed (đợt chính)", ["So sánh", "Seed 38", "Seed 53", "Seed 91", "Δ trung bình", "Bootstrap 95%", "Tiêu chí"], [
    ("F − M0", "+0,0238", "−0,0008", "+0,0200", "+0,0143", "[+0,0051; +0,0261]", "Chưa đạt"),
    ("F − M1", "+0,0149", "−0,0092", "+0,0192", "+0,0083", "[−0,0028; +0,0207]", "Chưa đạt"),
    ("F − A1", "+0,0142", "+0,0324", "+0,0150", "+0,0205", "[+0,0003; +0,0468]", "Đạt"),
    ("F − A2", "+0,1031", "+0,0178", "+0,1188", "+0,0799", "[+0,0425; +0,1169]", "Đạt"),
], widths=[2, 1.9, 1.9, 1.9, 2.2, 3.6, 2], align="lrrrrcc")
FIGURE("f09_chenh_lech", "Chênh lệch Macro-F1 và khoảng bootstrap 95% ở hai đợt huấn luyện", 14)
P("Bỏ gia tốc toàn phần (A2) gây mức giảm lớn nhất, +0,0799, dương ở cả ba seed và khoảng bootstrap nằm hoàn toàn trên 0,04. "
  "Bỏ con quay (A1) gây mức giảm +0,0205, dương ở cả ba seed, nhưng cận dưới của khoảng bootstrap chỉ là +0,0003.")
FIGURE("f10_f1_theo_lop", "F1 theo hoạt động trên tập kiểm tra (trung bình 3 seed)", 14)
P("Phân tích theo lớp cho thấy tác động không đồng đều. Khi bỏ gia tốc toàn phần, F1 của lớp ngồi giảm từ 0,828 xuống 0,579, lớp đứng từ 0,858 "
  "xuống 0,731 và lớp nằm từ 0,988 xuống 0,873. Ngược lại, lớp lên cầu thang tăng từ 0,926 lên 0,962. Kết quả này khớp với nhận xét ở mục 2.1: "
  "gia tốc toàn phần mang thông tin về hướng của trọng trường, cần cho các tư thế tĩnh, còn các hoạt động di chuyển vẫn nhận dạng được từ "
  "gia tốc cơ thể và con quay. Khi bỏ con quay, mức giảm tập trung ở đi bộ (0,968 xuống 0,915) và lên cầu thang (0,926 xuống 0,872), "
  "là các hoạt động có chuyển động xoay rõ.")
H("4.7. Phân tích lỗi")
H("4.7.1. Ma trận nhầm lẫn", 3)
FIGURE("f11_nham_lan_F", "Ma trận nhầm lẫn của F, gộp 3 seed, chuẩn hóa theo hàng", 11)
P("Lỗi của F tập trung gần như hoàn toàn ở cặp ngồi và đứng: 15,7% cửa sổ đứng bị nhận thành ngồi và 13,1% cửa sổ ngồi bị nhận thành đứng. "
  "Nhóm di chuyển có nhầm lẫn nhỏ giữa lên và xuống cầu thang (5,1% lên cầu thang bị nhận thành xuống). Lớp nằm gần như không bị nhầm. "
  "Nhầm lẫn giữa nhóm di chuyển và nhóm tĩnh ít (khoảng 2,6% cửa sổ tĩnh bị nhận thành lên cầu thang), cho thấy mô hình tách tốt hai nhóm hoạt động lớn.")
H("4.7.2. Lỗi theo người", 3)
FIGURE("f12_theo_nguoi", "Macro-F1 theo từng người kiểm tra (trung bình 3 seed)", 15)
P("Kết quả theo người cho thấy điểm trung bình che giấu sự chênh lệch lớn. F đạt Macro-F1 1,000 với người 24 và 0,994 với người 12, nhưng chỉ "
  "0,751 với người 9 và 0,689 với người 10. Hai người này đóng góp 582 trong 2.947 cửa sổ (20%) nhưng chiếm 448 trong 715 lỗi của F qua ba seed (63%). "
  "Ở người 10, M1 (0,709) và cả A2 (0,737) cao hơn F.")
FIGURE("f17_loi_nguoi_9_10", "Số dự đoán của F qua 3 seed. Màu đậm hơn khi tỷ lệ trong hàng cao hơn", 16)
p9, p10 = ERRORS[9], ERRORS[10]
P(f"Ở người 9, trong {p9['errors']} lỗi có {p9['sit_stand']} lần nhầm giữa ngồi và đứng. "
  f"Đáng chú ý, {p9['standing_as_sitting']} trong 135 dự đoán cho nhãn đứng chuyển thành ngồi. "
  f"Ở người 10, cặp này chiếm {p10['sit_stand']} trong {p10['errors']} lỗi. Trong {p10['other_errors']} lỗi còn lại, "
  f"riêng chiều lên cầu thang thành xuống cầu thang chiếm {p10['upstairs_as_downstairs']} lần. "
  "Vì vậy, cải thiện phân biệt tư thế chỉ giải quyết được một phần sai số ở người 10.")
P("Mỗi cửa sổ được dự đoán ba lần, mỗi seed một lần. Các số đếm mô tả lỗi trên hai người được chọn sau khi xem kết quả. "
  "Bộ dữ liệu thiếu phép đo độc lập về tư thế và độ nghiêng khi đeo máy nên nhóm chỉ xem đó là các giả thuyết cần kiểm tra.")
H("4.7.3. Một ví dụ cụ thể", 3)
FIGURE("f14_vi_du_loi", "Gia tốc toàn phần của hai cửa sổ cùng nhãn đứng: một bị nhầm, một được nhận đúng", 16)
P("Dòng 305 của tập kiểm tra thuộc người 4, nhãn đứng. F seed 38 và 53 nhận thành ngồi, seed 91 nhận đúng. Dòng 1 thuộc người 2, cùng nhãn đứng, "
  "được cả ba seed nhận đúng. Cả hai cửa sổ đều gần như phẳng, khác nhau chủ yếu ở mức của trục y và z. "
  "Hướng đặt máy có thể ảnh hưởng đến thành phần trọng trường trên từng trục. Cần đo hướng đặt máy để kiểm tra giả thuyết này.")
H("4.8. Chất lượng và chi phí")
FIGURE("f13_chat_luong_do_tre", "Macro-F1 và độ trễ trung vị trên CPU; kích thước điểm tỷ lệ với số tham số", 13)
P("F chậm hơn M0 5,05 lần và chậm hơn M1 3,94 lần khi suy luận một cửa sổ, vì GRU phải xử lý tuần tự 64 bước, còn GAP và tích chập 1×1 "
  "xử lý song song. Thời gian huấn luyện trung bình mỗi lượt của F là 4,1 giây so với 1,9 giây của M0; A2 cần 12,8 giây vì chạy nhiều epoch hơn. "
  "Ở mức tuyệt đối, 2,14 ms cho một cửa sổ 2,56 giây vẫn nhỏ hơn nhiều so với thời gian thu tín hiệu, nên chi phí này chưa phải trở ngại "
  "cho ứng dụng thời gian thực. Tuy vậy, với mức tăng Macro-F1 chưa ổn định, M0 vẫn là lựa chọn hợp lý khi tài nguyên bị giới hạn.")
H("4.9. Độ ổn định khi huấn luyện lại")
P("Các lượt chính được huấn luyện trên GPU mà chưa bật chế độ tất định của PyTorch. Để biết kết luận có phụ thuộc vào một lần chạy cụ thể hay không, "
  "nhóm huấn luyện lại toàn bộ 27 lượt từ đầu với cùng dữ liệu, seed và quy tắc lựa chọn.")
TABLE("So sánh hai đợt huấn luyện", ["Chỉ số", "Đợt chính", "Seed dương", "Huấn luyện lại", "Seed dương"], [
    ("Macro-F1 của F", "0,9194", "", "0,9092", ""),
    ("Macro-F1 của M1", "0,9111", "", "0,9111", ""),
    ("Δ F − M0", "+0,0143", "2/3", "+0,0040", "3/3"),
    ("Δ F − M1", "+0,0083", "2/3", "−0,0019", "1/3"),
    ("Δ F − A1", "+0,0205", "3/3", "+0,0049", "1/3"),
    ("Δ F − A2", "+0,0799", "3/3", "+0,0887", "3/3"),
], widths=[4.4, 2.8, 2.4, 3.2, 2.4], align="lcccc")
P("Kết luận về gia tốc toàn phần giữ nguyên ở cả hai đợt. Ngược lại, lợi thế của F so với M1 đổi dấu, và đóng góp của con quay giảm từ +0,0205 "
  "xuống +0,0049 với khoảng bootstrap [−0,0162; +0,0285] chứa 0. Hai đợt dùng cùng chín người kiểm tra, nên sự khác biệt phản ánh độ nhạy của "
  "quá trình huấn luyện chứ không phải của dữ liệu. Nhóm giữ kết quả đợt chính làm kết quả báo cáo vì đó là các checkpoint đã khóa trước khi mở test, "
  "và dùng đợt huấn luyện lại để đánh giá độ tin cậy của từng kết luận.")
H("4.10. Kiểm chứng độc lập")
P("Nhóm dựng lại mô hình trong verify_checkpoints.py, đọc dữ liệu gốc và chia lại theo người. "
  "Bộ kiểm chứng tự tính thống kê chuẩn hóa, nạp trọng số theo tên và kích thước từng lớp, "
  "rồi đối chiếu nhãn dự đoán ở từng dòng và Macro-F1. Phạm vi gồm 15 checkpoint chính, 25 checkpoint CPU và 5 checkpoint A3.")
TABLE("Kết quả kiểm chứng độc lập", ["Hạng mục kiểm tra", "Kết quả"], [
    ("Chia tập theo người so với split_manifest.json", "Khớp"),
    ("Mean và std chuẩn hóa", "Sai lệch lớn nhất 0"),
    ("Mã SHA-256 so với từng bảng khóa", "45/45 khớp"),
    ("Số tham số theo cấu hình", "45/45 khớp"),
    ("Dự đoán trên 2.947 cửa sổ mỗi lượt", f"{CHECK['so_du_doan']:,} dự đoán khớp".replace(",", ".")),
    ("Macro-F1 test tính lại so với bảng kết quả", "Sai lệch lớn nhất 0"),
    ("Unit test (số tham số, kích thước, che kênh, chia tập)", "22/22 đạt"),
], widths=[9, 6], align="lc")
H("4.11. Thực nghiệm bổ sung")
P("Sau khi đánh giá bộ mô hình đã khóa, nhóm kiểm tra thêm ba mô hình cổ điển, độ ổn định trên CPU, phân bố saliency "
  "và tác động của gia tốc cơ thể. Các phân tích này giữ nguyên tiêu chí và kết quả chính đã trình bày ở mục 4.5 và 4.6.")
H("4.11.1. Baseline học máy cổ điển", 3)
P("Bộ UCI HAR công bố sẵn 561 đặc trưng tính từ cùng các cửa sổ, gồm thống kê miền thời gian, miền tần số và góc giữa trọng trường với các trục [2]. "
  "Nhóm huấn luyện ba bộ phân loại trên các đặc trưng này: Logistic Regression, SVM tuyến tính và SVM nhân RBF. Đặc trưng được chuẩn hóa bằng thống kê "
  "của 16 người huấn luyện; siêu tham số C, và gamma với SVM RBF, được chọn bằng Macro-F1 trên 5 người xác thực, giống cách chọn của mô hình học sâu.")
TABLE("Baseline cổ điển trên 561 đặc trưng, so với F CNN-GRU", ["Mô hình", "Siêu tham số", "Macro-F1 xác thực", "Macro-F1 kiểm tra", "Bootstrap 95%", "Lỗi ngồi, đứng"], [
    *[(BN[m_], par(m_), num(BL[m_]["val_macro_f1"]), num(BL[m_]["test_macro_f1"]), ci(BL[m_]["lower95"], BL[m_]["upper95"]),
       BL[m_]["sit_stand_errors"]) for m_ in ("LogReg", "LinearSVM", "RBF-SVM")],
    ("F CNN-GRU, trung bình 3 seed", "lr 0,001, dropout 0,3", num(F_MAIN_VAL), num(F_MAIN_TEST), "", str(F_SITSTAND)),
], widths=[3.6, 3.3, 2.2, 2.2, 3.7, 1.8], align="llcccc", bold_row=list(BL).index(best_bl))
assert all(float(r_["test_macro_f1"]) > F_MAIN_TEST for r_ in BL.values())
P(f"{BN[best_bl]} đạt Macro-F1 {num(BL[best_bl]['test_macro_f1'])}, cao hơn F "
  f"{num(float(BL[best_bl]['test_macro_f1']) - F_MAIN_TEST, 3)}. Mô hình nhầm ngồi và đứng "
  f"{BL[best_bl]['sit_stand_errors']} lần, so với trung bình {F_SITSTAND} lần mỗi seed của F. "
  "Các góc liên quan đến trọng trường trong bộ đặc trưng có thể giúp phân biệt tư thế. "
  "Để kiểm tra giả thuyết này, cần giữ cố định bộ phân loại và so sánh khi có và khi bỏ các đặc trưng góc.")
P(f"Độ trễ trung vị của SVM tuyến tính là {num(lin['median_ms'], 2)} ms trên mỗi cửa sổ đã có sẵn 561 đặc trưng. "
  "So sánh này dùng cùng tập người nhưng khác biểu diễn đầu vào. Chi phí lọc tín hiệu và biến đổi Fourier để tạo "
  "đặc trưng nằm ngoài phép đo, nên chưa thể kết luận về tốc độ toàn bộ quy trình trên điện thoại.")
H("4.11.2. Huấn luyện tất định trên CPU với 5 seed", 3)
assert DET["same_weights"] and DET["same_best_epoch"]
det_ep = next(r_["best_epoch"] for r_ in CPUR if r_["variant"] == "F" and r_["seed"] == "38")
hit = sum(int(r_["epochs"]) >= 100 for r_ in CPUR)
P("Đợt chính chạy trên GPU chưa tất định, và hai lượt A2 có epoch tốt nhất gần trần 60. Nhóm chạy thêm 25 lượt trên CPU với "
  "torch.use_deterministic_algorithms bật: năm cấu hình, năm seed gồm 38, 53, 91 và hai seed mới 64, 77, trần 100 epoch, giữ nguyên lr 0,001, "
  "dropout 0,3, quy tắc dừng sớm và quy tắc chọn checkpoint. Để kiểm tra tính tất định, nhóm huấn luyện lại F seed 38 lần thứ hai: trọng số "
  f"trùng khớp từng giá trị và cùng chọn epoch {det_ep}. " + ("Không lượt nào chạm trần 100 epoch." if hit == 0 else f"{hit} lượt chạm trần 100 epoch."))
VN = {"M0": "M0 CNN-GAP", "M1": "M1 CNN-MLP-GAP", "F": "F CNN-GRU", "A1": "A1 bỏ con quay", "A2": "A2 bỏ gia tốc toàn phần"}
TABLE("Kết quả 25 lượt tất định trên CPU, 5 seed", ["Mô hình", "Macro-F1 kiểm tra", "So sánh", "Δ trung bình", "Bootstrap 95%", "Seed dương"], [
    (VN[v_], f"{num(CPU[v_]['macro_f1'])} ± {num(CPU[v_]['sd'])}",
     *(("", "", "", "") if v_ == "F" else (f"F − {v_}", num(CMP['F-' + v_]['delta'], 4, True),
       ci(CMP['F-' + v_]['lower95'], CMP['F-' + v_]['upper95'], True), f"{pos('F-' + v_)}/{len(SEEDS5)}")))
    for v_ in ("M0", "M1", "F", "A1", "A2")
], widths=[4.2, 3.2, 1.9, 2.2, 3.6, 1.9], align="lccrcc", bold_row=2)
d1, d2, dm1 = (float(CMP[k_]["delta"]) for k_ in ("F-A1", "F-A2", "F-M1"))
neg = sorted(set(neg_seeds("F-A1")) | set(neg_seeds("F-A2")))
assert float(CMP["F-A1"]["lower95"]) > 0 and float(CMP["F-A2"]["lower95"]) > 0 and abs(dm1) < 0.005
P(f"Với năm seed, chênh lệch F so với M1 là {num(dm1, 4, True)}, khoảng bootstrap chứa 0. "
  f"Che con quay làm Macro-F1 giảm trung bình {num(d1)}, còn che gia tốc toàn phần làm giảm {num(d2)}. "
  f"Cả hai khoảng bootstrap nằm trên 0. Dù vậy, ở seed {', '.join(neg)}, cả hai chênh lệch đều âm. "
  "Khoảng bootstrap mô tả biến thiên theo người tham gia, còn dấu của từng chênh lệch phản ánh biến thiên theo khởi tạo.")
assert float(CPUV["M0"]["mean"]) > float(CPUV["F"]["mean"]) and min(float(CPU[v_]["macro_f1"]) for v_ in ("M0", "M1", "F")) == float(CPU["M0"]["macro_f1"])
P(f"Hiện tượng đảo thứ hạng giữa hai tập ở mục 4.5 lặp lại: trên 5 người xác thực, M0 đạt {num(CPUV['M0']['mean'])} và F {num(CPUV['F']['mean'])}, "
  "nhưng trên 9 người kiểm tra M0 thấp nhất trong ba kiến trúc. Vì vậy hạn chế của việc chọn epoch bằng 5 người xác thực không phải do một lần chạy cụ thể.")
P("Để đánh giá trần epoch, nhóm dùng cùng lịch sử huấn luyện A2 trên CPU. Với mỗi seed, nhóm lấy điểm xác thực "
  "tốt nhất đến epoch 60 và so với điểm tốt nhất đến khi dừng sớm hoặc đạt epoch 100. "
  "Cách làm này giữ cố định môi trường, thứ tự mẫu và khởi tạo trong mỗi cặp.")
TABLE("A2 trên CPU, Macro-F1 xác thực tốt nhất theo trần epoch",
      ["Seed", "Epoch chọn đến 60", "F1 đến 60", "Epoch chọn đến 100", "F1 đến 100", "Chênh lệch"],
      [(r["seed"], r["best_epoch_60"], num(r["val_60"]), r["best_epoch_100"],
        num(r["val_100"]), num(r["gain"], 4, True)) for r in CAP],
      widths=[1.6, 3.2, 2.5, 3.2, 2.5, 2.5], align="cccccc")
P(f"Hai trong năm seed có điểm xác thực tăng sau epoch 60. Seed 38 tăng {num(CAP[0]['gain'])} và seed 53 tăng "
  f"{num(CAP[1]['gain'])}. Ba lượt còn lại đạt đỉnh sớm hơn. Chênh lệch F − A2 trên tập kiểm tra là 0,0799 ở đợt chính "
  f"và {num(d2)} ở đợt CPU. Hai đợt còn khác thiết bị, phiên bản phần mềm, chế độ tất định và số seed nên chưa thể quy "
  "mức chênh giữa hai đợt cho riêng trần epoch.")
P("Nhóm huấn luyện lại 25 lượt trong một thư mục trống. Cả 25 mã băm checkpoint, epoch được chọn, "
  "73.675 dự đoán và bốn phép so sánh bootstrap đều khớp trong cùng môi trường CPU. "
  "Các lần chạy được đối chiếu trong tệp doi_chieu_cpu.csv.")
H("4.11.3. Mô hình dựa vào tín hiệu nào", 3)
P("Để xem F dựa vào kênh nào, nhóm tính saliency kiểu gradient nhân đầu vào: với mỗi cửa sổ kiểm tra, lấy gradient của điểm lớp đúng theo đầu vào, "
  "nhân với chính đầu vào, lấy trị tuyệt đối rồi cộng theo thời gian. Tỷ lệ của từng kênh được trung bình theo hoạt động và qua ba checkpoint F của đợt chính.")
FIGURE("f16_saliency", "Tỷ trọng saliency theo kênh và độ lớn theo thời gian của CNN-GRU", 16)
g = {int(k_): v_ for k_, v_ in SAL["group_share"].items()}
pc = lambda x_: f"{round(float(x_) * 100)}%"
ch = {(int(r_["activity"]), r_["channel"]): float(r_["share"]) for r_ in SALC}
mov = [g[k_] for k_ in (1, 2, 3)]
rng = lambda key_: f"{round(min(m_[key_] for m_ in mov) * 100)}% đến {round(max(m_[key_] for m_ in mov) * 100)}%"
P(f"Với ngồi, đứng và nằm, ba kênh gia tốc toàn phần chiếm lần lượt {pc(g[4]['total_acc'])}, "
  f"{pc(g[5]['total_acc'])} và {pc(g[6]['total_acc'])} tổng độ lớn saliency. Với ba hoạt động di chuyển, "
  f"gia tốc cơ thể chiếm {rng('body_acc')}, con quay chiếm {rng('body_gyro')}. "
  "Các tỷ lệ mô tả độ nhạy của điểm lớp thật quanh đầu vào đã chuẩn hóa.")
lh = SAL["last_half_second_share"]
P(f"Xét riêng ba kênh gia tốc toàn phần, 25 mẫu cuối (0,5 giây) chiếm {pc(lh['sitting'])} tổng độ lớn saliency "
  f"trung bình khi ngồi và {pc(lh['standing'])} khi đứng. Cần tính cùng đại lượng trên M0 hoặc che từng đoạn thời gian "
  "để so sánh phạm vi sử dụng tín hiệu của hai kiến trúc.")
H("4.11.4. A3 và vai trò của gia tốc cơ thể", 3)
P("Đây là phân tích khám phá bổ sung sau khi đã xem tập kiểm tra. Nhóm đặt ba kênh gia tốc cơ thể về 0 sau chuẩn hóa "
  "trong cả huấn luyện, xác thực và kiểm tra. A3 giữ nguyên 37.318 tham số, năm seed và quy trình của F trên CPU. "
  "Nhóm khóa năm checkpoint theo điểm xác thực trước khi tính chênh lệch với F trên cùng chín người.")
P(f"A3 đạt Macro-F1 {num(A3['macro_f1'])} ± {num(A3['sd'])}, so với {num(CPU['F']['macro_f1'])} của F. "
  f"Chênh lệch F − A3 trung bình là {num(A3['delta'])}, khoảng bootstrap ghép cặp 95% "
  f"{ci(A3['lower95'], A3['upper95'], True)}. Cả năm chênh lệch đều dương, nhỏ nhất ở seed 64 "
  f"({num(A3['seed_64'])}). Khi huấn luyện lại A3 từ đầu, cả năm mã SHA-256 và 14.735 dự đoán đều khớp. Kết quả cần được xác nhận trên một tập người khác.")
FIGURE("f18_ablation_cpu", "Chênh lệch F1 theo hoạt động khi che từng nhóm kênh, trung bình năm seed CPU", 16)
P(f"Che gia tốc cơ thể làm F1 giảm {num(ACTIVITY[0]['F-A3'])} khi đi bộ, {num(ACTIVITY[1]['F-A3'])} khi lên cầu thang "
  f"và {num(ACTIVITY[2]['F-A3'])} khi xuống cầu thang. Với ngồi và đứng, F1 tăng nhẹ. "
  "Trong ba nhóm kênh đã xét, che gia tốc toàn phần làm giảm Macro-F1 trung bình nhiều nhất. "
  "Do hai nhóm gia tốc chứa thông tin chung, các mức giảm đo phần thông tin bổ sung khi vẫn còn sáu kênh khác.")
H("4.12. Trả lời các câu hỏi nghiên cứu")
P("**RQ1. Chưa được ủng hộ.** F có Macro-F1 trung bình cao nhất ở đợt chính, hơn M0 0,0143 và hơn M1 0,0083. Tuy nhiên F thua cả hai đối chứng ở seed 53, "
  "chênh lệch với M1 có khoảng bootstrap chứa 0, khi huấn luyện lại thì F thấp hơn M1, và ở đợt tất định 5 seed F với M1 gần như bằng nhau, chênh −0,0006. "
  "Kết quả không đủ để khẳng định khối GRU cải thiện nhận dạng người mới khi đã kiểm soát số tham số, trong khi chi phí suy luận tăng nhiều lần. "
  "Baseline SVM tuyến tính trên đặc trưng thủ công còn cao hơn F 0,037.")
P("**RQ2b. Được ủng hộ.** Bỏ gia tốc toàn phần làm Macro-F1 giảm 0,0799 ở đợt chính và 0,0887 khi huấn luyện lại, dương ở mọi seed. Ở đợt tất định "
  "với trần 100 epoch, mức giảm còn 0,0637, khoảng bootstrap nằm trên 0 nhưng có một seed âm nhẹ, −0,0016. Mức giảm tập trung ở ngồi, đứng và nằm, "
  "phù hợp với tỷ trọng saliency cao của ba kênh gia tốc toàn phần ở các tư thế tĩnh.")
P("**RQ2a. Đạt tiêu chí ở đợt chính nhưng chưa ổn định.** Bỏ con quay làm Macro-F1 giảm 0,0205 ở đợt chính, chỉ còn 0,0049 khi huấn luyện lại trên GPU, "
  "và 0,0203 ở đợt tất định 5 seed với khoảng bootstrap [+0,0084; +0,0360] nhưng một seed âm. Nhóm kết luận con quay có đóng góp khoảng 0,02 Macro-F1, "
  "chủ yếu cho các hoạt động di chuyển, nhưng chưa đạt trọn tiêu chí dương ở mọi seed.")
H("4.13. Ứng dụng minh họa")
P("Ứng dụng Streamlit nhận một cửa sổ 128 dòng × 9 kênh theo định dạng UCI HAR, chuẩn hóa bằng thống kê tập huấn luyện "
  "và chạy đồng thời hai mô hình trên CPU. M0 seed 91 đạt Macro-F1 xác thực cao nhất trong 15 lượt chính (0,9890). "
  "F seed 38 là checkpoint CNN-GRU dùng trong ví dụ phân tích lỗi. Các biểu đồ hiển thị tín hiệu gốc trước chuẩn hóa.")
FIGURE("f15_demo", "Hai dự đoán khác nhau cho cùng cửa sổ lên cầu thang của người 23, dòng 4838", 16)
P("Ở dòng 4838, M0 nhận đúng hoạt động lên cầu thang với điểm 49,7%. F dự đoán đi bộ với điểm 99,6%. "
  "Điểm softmax cao vẫn có thể đi kèm dự đoán sai. Ở dòng 4695, cả hai mô hình đều nhận đứng thành ngồi.")
P("Tám ví dụ xác thực được chọn để minh họa sáu hoạt động và hai kiểu lỗi. Khi người dùng tải CSV riêng chỉ chứa tín hiệu, "
  "ứng dụng hiển thị dự đoán và điểm của từng lớp. Việc chấm đúng sai cần nhãn tham chiếu. Muốn dùng trực tiếp trên điện thoại "
  "cần bổ sung thu nhận và xử lý tín hiệu tương ứng với UCI HAR.")

# ====================================================================== CHƯƠNG 5
H1("Kết luận và hướng phát triển")
H("5.1. Kết luận")
P("Đề tài xây dựng và đánh giá năm cấu hình CNN 1D trên bài toán nhận dạng sáu hoạt động từ cảm biến điện thoại, với toàn bộ đánh giá đặt trên "
  "người chưa xuất hiện khi huấn luyện. Trên 9 người kiểm tra, mô hình CNN-GRU đạt Macro-F1 0,9194, cao nhất trong ba kiến trúc, nhưng lợi thế "
  "không ổn định qua các seed và qua lần huấn luyện lại, nên câu hỏi về kiến trúc (RQ1) chưa được ủng hộ. "
  "Che gia tốc toàn phần (RQ2b) làm giảm Macro-F1 trung bình nhiều nhất trong ba ablation trên CPU, chủ yếu ở các tư thế tĩnh. "
  "Đóng góp của con quay (RQ2a) khoảng 0,02 ở đợt chính và đợt tất định 5 seed, "
  "nhưng chưa dương ở mọi seed.")
P(f"Ở phân tích khám phá A3, việc bỏ gia tốc cơ thể làm Macro-F1 giảm trung bình {num(A3['delta'])}, "
  "tập trung ở đi bộ và lên xuống cầu thang. Tỷ trọng saliency cũng thay đổi theo hoạt động. SVM tuyến tính đạt 0,9566 "
  "với 561 đặc trưng có sẵn. So sánh trên cùng tập người cho thấy giá trị của việc thử thêm cách biểu diễn đầu vào.")
P("Về mặt thực tiễn, CNN-GAP với 12.358 tham số và độ trễ 0,42 ms là lựa chọn gọn, chỉ kém CNN-GRU khoảng 0,014 Macro-F1. "
  "Lỗi còn lại của mọi mô hình tập trung ở cặp ngồi và đứng, và ở hai trong chín người kiểm tra.")
H("5.2. Đóng góp")
P("Đóng góp chính của đề tài nằm ở cách đánh giá: đối chứng M1 cùng quy mô với F để tách tác động của hồi tiếp khỏi số tham số, "
  "ablation chỉ đổi một nhóm tín hiệu, đánh giá theo người kèm một đợt huấn luyện lại và một đợt tất định 5 seed, so sánh với baseline cổ điển "
  "trên cùng cách chia. Script kiểm chứng và unit test giúp kiểm tra lại kết quả chính từ checkpoint đã nộp.")
H("5.3. Hạn chế")
B(["Chỉ có một cách chia với 9 người kiểm tra và 5 người xác thực. Thứ hạng đảo ngược giữa hai tập cho thấy kết quả còn phụ thuộc vào việc chọn người.",
   "Kết quả chính huấn luyện trên GPU chưa tất định. Đợt tất định 5 seed được chạy sau khi đã mở tập kiểm tra nên chỉ dùng để đánh giá độ tin cậy, không thay kết quả chính.",
   "A2 không ổn định: tùy khởi tạo, mô hình có thể học chậm tới gần 90 epoch hoặc kẹt sớm ở Macro-F1 xác thực khoảng 0,78.",
   "Mô hình học sâu chưa vượt được SVM trên đặc trưng thủ công; nhóm chưa thử đưa đặc trưng góc trọng trường vào mô hình.",
   "Che kênh bằng giá trị 0 không tương đương với một mô hình chỉ nhận 6 kênh; kết quả đo thông tin bổ sung trong thiết kế đã chọn.",
   "Dữ liệu chỉ gồm điện thoại ở hông và 6 hoạt động; kết quả chưa chứng minh khả năng tổng quát sang vị trí đeo, thiết bị hay hoạt động khác.",
   "Điểm softmax của ứng dụng chưa được hiệu chuẩn."])
H("5.4. Hướng phát triển")
P("Từ kết quả bổ sung, nhóm thấy ba hướng có triển vọng nhất:")
B(["Kết hợp đặc trưng thủ công với CNN, ví dụ đưa góc giữa trọng trường và các trục vào trước lớp phân loại, để giảm nhầm lẫn ngồi và đứng.",
   "So sánh trạng thái cuối của GRU với trung bình và attention trên mọi bước, kết hợp che từng đoạn để kiểm tra độ nhạy theo thời gian.",
   "Thử TCN và Transformer nhỏ, có cùng số tham số với F, trên cùng cách chia và cùng quy trình chọn checkpoint."])
P("Về lâu dài, đánh giá kiểu leave-one-subject-out trên toàn bộ 30 người sẽ cho ước lượng ổn định hơn so với một cách chia cố định. "
  "Thu thêm dữ liệu ở vị trí túi quần và dùng một bộ dữ liệu bên ngoài sẽ cho biết mô hình có tổng quát được sang điều kiện mới hay không.")

# ====================================================================== TÀI LIỆU THAM KHẢO, PHỤ LỤC
page_break()
doc.add_heading("TÀI LIỆU THAM KHẢO", 1)
refs = [
    "[1] J. Reyes-Ortiz, D. Anguita, A. Ghio, L. Oneto, X. Parra. Human Activity Recognition Using Smartphones [Dataset]. UCI Machine Learning Repository, 2013. https://doi.org/10.24432/C54S4K",
    "[2] D. Anguita, A. Ghio, L. Oneto, X. Parra, J. L. Reyes-Ortiz. A Public Domain Dataset for Human Activity Recognition Using Smartphones. ESANN 2013, tr. 437–442.",
    "[3] F. J. Ordóñez, D. Roggen. Deep Convolutional and LSTM Recurrent Neural Networks for Multimodal Wearable Activity Recognition. Sensors, 16(1), 115, 2016. https://doi.org/10.3390/s16010115",
    "[4] K. Cho và cộng sự. Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation. EMNLP 2014, tr. 1724–1734.",
    "[5] PyTorch. torch.nn.GRU, tài liệu chính thức. https://pytorch.org/docs/stable/generated/torch.nn.GRU.html",
    "[6] A. Paszke và cộng sự. PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS 2019.",
    "[7] F. Pedregosa và cộng sự. Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825–2830, 2011.",
    "[8] J. B. Yang, M. N. Nguyen, P. P. San, X. L. Li, S. Krishnaswamy. Deep Convolutional Neural Networks on Multichannel Time Series for Human Activity Recognition. IJCAI 2015, tr. 3995–4001.",
    "[9] A. Ignatov. Real-time human activity recognition from accelerometer data using Convolutional Neural Networks. Applied Soft Computing, 62, 915–922, 2018.",
    "[10] N. Y. Hammerla, S. Halloran, T. Plötz. Deep, Convolutional, and Recurrent Models for Human Activity Recognition Using Wearables. IJCAI 2016, tr. 1533–1540.",
    "[11] S. Bai, J. Z. Kolter, V. Koltun. An Empirical Evaluation of Generic Convolutional and Recurrent Networks for Sequence Modeling. arXiv:1803.01271, 2018.",
    "[12] A. Vaswani và cộng sự. Attention Is All You Need. NeurIPS 2017.",
]
for r_ in refs:
    p = doc.add_paragraph(r_)
    p.paragraph_format.left_indent = Cm(0.8)
    p.paragraph_format.first_line_indent = Cm(-0.8)

page_break()
doc.add_heading("PHỤ LỤC A. PHÂN CÔNG CÔNG VIỆC", 1)
chap = "A"
fig_n = tab_n = 0
TABLE("Công việc đã thực hiện", ["Hạng mục", "Người thực hiện"], [
    ("Đề cương: bài toán, RQ, thiết kế đối chứng, kế hoạch", "Phan Đồng Minh Quân"),
    ("Dữ liệu, tiền xử lý, chia tập, EDA", "Võ Minh Tiến"),
    ("Cài đặt năm cấu hình, dò siêu tham số, 15 lượt chính", "Võ Minh Tiến"),
    ("Đánh giá trên tập kiểm tra, bootstrap, độ trễ, đợt huấn luyện lại", "Võ Minh Tiến"),
    ("Bản đầu của ứng dụng Streamlit và tài liệu trình bày", "Võ Minh Tiến"),
    ("Kiểm chứng 45 checkpoint, kiểm thử và tái lập đợt CPU", "Phan Đồng Minh Quân"),
    ("Hồ sơ: README, nhật ký thực nghiệm, báo cáo, slide, poster và hình", "Phan Đồng Minh Quân"),
    ("Bổ sung: 25 lượt tất định trên CPU, baseline cổ điển, saliency", "Phan Đồng Minh Quân"),
    ("A3, phân tích lỗi và trần epoch, nâng cấp demo, video và báo cáo", "Phan Đồng Minh Quân"),
], widths=[11, 5])
TABLE("Tỷ lệ đóng góp", ["Họ tên", "MSSV", "Vai trò", "Đóng góp"], [
    ("Phan Đồng Minh Quân", "3123580038", "Nhóm trưởng", "50%"),
    ("Võ Minh Tiến", "3123580053", "Thành viên", "50%"),
    ("Tổng", "", "", "100%"),
], widths=[5.5, 3, 4, 3], align="lccc")
P("Chi tiết nhiệm vụ và nguồn minh chứng được ghi trong THANH_VIEN.md và trang Ke_hoach của nhật ký thực nghiệm.")
doc.add_heading("PHỤ LỤC B. CÔNG CỤ AI VÀ NGUỒN BÊN NGOÀI", 1).paragraph_format.page_break_before = True
chap = "B"
tab_n = 0
P("Nhóm sử dụng công cụ AI trong lập trình, thực thi mã, phân tích kết quả, soạn thảo và kiểm tra tài liệu. "
  "Bảng dưới đây ghi phạm vi hỗ trợ theo từng thành viên.")
TABLE("Công cụ AI đã sử dụng", ["Thành viên", "Công cụ", "Dùng để"], [
    ("Võ Minh Tiến", "Codex", "Hỗ trợ viết mã, sửa lỗi, viết script chạy hàng loạt các lượt huấn luyện"),
    ("Phan Đồng Minh Quân", "ChatGPT", "Tra cứu và góp ý câu chữ khi soạn đề cương"),
    ("Phan Đồng Minh Quân", "Claude", "Hỗ trợ viết script kiểm tra và chạy thực nghiệm bổ sung, vẽ hình, định dạng báo cáo, slide, poster"),
    ("Phan Đồng Minh Quân", "Codex", "Rà soát và sửa mã, huấn luyện A3 và chạy lại CPU, phân tích lỗi, soạn nội dung, cập nhật báo cáo, slide, poster, Excel, ứng dụng và video"),
], widths=[4.5, 3.5, 8])
P("Bộ kiểm chứng độc lập đối chiếu 45 checkpoint học sâu với các dự đoán đã lưu. Ba mô hình cổ điển và saliency có "
  "mã tái lập và bảng kết quả riêng. Các mô hình học sâu được huấn luyện từ đầu. Các nguồn dữ liệu và tài liệu liên quan "
  "được liệt kê ở phần tài liệu tham khảo và trong AI_USAGE.md.")
doc.add_heading("PHỤ LỤC C. TÁI LẬP KẾT QUẢ", 1).paragraph_format.page_break_before = True
chap = "C"
tab_n = 0
P("Chạy từng lệnh từ thư mục gốc sau khi giải nén. Dùng thư mục đầu ra mới để huấn luyện từ đầu. "
  "Tùy chọn --resume ở bước CPU và A3 chỉ dùng khi tiếp tục một đợt đang dở.")
TABLE("Các lệnh kiểm tra và tái lập", ["Bước", "Lệnh"], [
    ("Cài đặt", "pip install -r requirements.txt"),
    ("Tải dữ liệu", "python scripts/download_data.py"),
    ("Unit test", "python -m pytest -q tests"),
    ("Kiểm chứng 45 checkpoint", 'python scripts/verify_checkpoints.py "data/UCI HAR Dataset" experiments/reproduction/verify'),
    ("Giai đoạn 1", "python scripts/phase1.py \"data/UCI HAR Dataset\" experiments/reproduction"),
    ("Giai đoạn 2", "python scripts/phase2.py \"data/UCI HAR Dataset\" experiments/reproduction/phase2 --manifest experiments/reproduction/split_manifest.json"),
    ("Giai đoạn 3", "python scripts/evaluate_test.py \"data/UCI HAR Dataset\" experiments/reproduction/test --phase2 experiments/reproduction/phase2 --manifest experiments/reproduction/split_manifest.json"),
    ("CPU, 5 seed", 'python scripts/phase4_bo_sung.py "data/UCI HAR Dataset" experiments/reproduction/bo_sung_cpu'),
    ("Đối chiếu CPU", "python scripts/compare_cpu.py experiments/reproduction/bo_sung_cpu experiments/reproduction/verify"),
    ("Khám phá A3", 'python scripts/ablation_a3.py "data/UCI HAR Dataset" experiments/reproduction/ablation_a3'),
    ("Baseline cổ điển", 'python scripts/baseline_co_dien.py "data/UCI HAR Dataset" experiments/reproduction/baseline_co_dien'),
    ("Saliency", 'python scripts/saliency.py "data/UCI HAR Dataset" experiments/reproduction/saliency experiments/reproduction/hinh'),
    ("Phân tích bổ sung", "python scripts/phan_tich_bo_sung.py experiments/reproduction/phan_tich experiments/reproduction/hinh"),
    ("Ứng dụng", "python -m streamlit run demo/app.py"),
], widths=[3.5, 12.5])

# ------------------------------------------------------------------ điền danh mục
def fill_list(anchor, items):
    parent = anchor._p.getparent()
    idx = parent.index(anchor._p)
    for k, text in enumerate(items):
        np_ = doc.add_paragraph(text)
        np_.paragraph_format.space_after = Pt(2)
        np_.paragraph_format.line_spacing = 1.15
        parent.remove(np_._p)
        parent.insert(idx + 1 + k, np_._p)
    parent.remove(anchor._p)


# bảng từ viết tắt: chèn ngay sau tiêu đề danh mục từ viết tắt
heads = [p for p in doc.paragraphs if p.text == "DANH MỤC TỪ VIẾT TẮT"]
t = doc.add_table(rows=len(TABLE_ABBR), cols=2)
t.style = "Table Grid"
for i, (a, b) in enumerate(TABLE_ABBR):
    t.rows[i].cells[0].text = a
    t.rows[i].cells[1].text = b
    t.rows[i].cells[0].width = Cm(3.5)
    t.rows[i].cells[1].width = Cm(12.5)
    for c in t.rows[i].cells:
        for p in c.paragraphs:
            p.paragraph_format.space_after = Pt(1)
            for r in p.runs:
                r.font.size = Pt(12)
    t.rows[i].cells[0].paragraphs[0].runs[0].bold = True
heads[0]._p.addnext(t._tbl)

missing = [FIX[i][0][:60] for i in range(len(FIX)) if i not in USED]
assert not missing, missing
doc.save(OUT)
print("saved", OUT, "hình", len(FIGS), "bảng", len(TABS))
