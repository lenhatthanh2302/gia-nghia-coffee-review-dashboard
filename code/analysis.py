"""PHAN TICH DU LIEU - Chuong 4 (Highlands Coffee - Gia Nghia).
Toan bo code phan tich nam trong MOT file nay. Chay tu thu muc goc cua Chuong4_Mo_hinh:

    py -I -X utf8 02_code/analysis.py              # chay het cac buoc theo thu tu
    py -I -X utf8 02_code/analysis.py model        # chi chay 1 (hoac vai) buoc
    py -I -X utf8 02_code/analysis.py validate -v  # -v: in cac review tu dien doan sai (dev|test)

Cac buoc (thu tu mac dinh): labels -> clean -> eda -> validate -> absa -> model -> export_check -> tiktok -> dashboard
Du lieu vao : 01_data/raw/ (gmaps_reviews_raw.xlsx, tiktok_videos_raw.csv) + 01_data/processed/validation_sample_150.csv
Ket qua ra  : 01_data/processed/, 03_figures/ (F01-F09), 04_tables/ (T01-T14), 06_dashboard/data/
"""
import re
import shutil
import sys
import unicodedata
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

warnings.filterwarnings("ignore")
plt.rcParams.update({"font.family": "Segoe UI", "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
ROOT = Path(__file__).resolve().parents[1]


# =====================================================================================================
# PHAN A - TU DIEN PHAN TICH KHIA CANH (ABSA)
# Aspect-based sentiment bang tu dien (rule-based) cho review quan cafe tieng Viet.
# Khia canh: SP khong gian/view, ST thai do nhan vien, SPD toc do phuc vu, DR do uong/do an,
#            PR gia, HY ve sinh/co so vat chat, PK cho do xe, LC vi tri.
# Cach lam: chuan hoa (teencode) -> tach menh de -> bat cue khia canh (co/khong kem cuc tinh)
# -> cuc tinh menh de (tu cam xuc chung + phu dinh) -> gop theo review: chi +1 -> +1, chi -1 -> -1,
# co ca hai -> 0 (lan lon), chi nhac ma khong co cam xuc -> 0.
# Review viet khong dau dung bo may rieng (bo dau ca tu dien) de tranh nham (do/dơ/dở/độ).
# =====================================================================================================
ASPECTS = ["SP", "ST", "SPD", "DR", "PR", "HY", "PK", "LC"]
ASPECT_VI = {"SP": "Không gian/View", "ST": "Thái độ nhân viên", "SPD": "Tốc độ phục vụ", "DR": "Đồ uống/đồ ăn",
             "PR": "Giá cả", "HY": "Vệ sinh/Cơ sở vật chất", "PK": "Chỗ đậu xe", "LC": "Vị trí"}


def strip_accents(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower().replace("đ", "d"))
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")


# (pattern co dau, khia canh, cuc tinh: +1/-1/None = chi nhac den khia canh)
IMPL = [
    # --- Khong gian ---
    ("không gian|không khí|khung cảnh|quang cảnh|quảng cảnh|phong cảnh|tầm nhìn|view|decor|kiến trúc|phong cách|nhà sàn|sân vườn|khu vui chơi|khu vực|bàn gỗ|gương|nhạc|bố trí|check in|chekin|sống ảo|cây xanh|hồ nước|bờ hồ|ven hồ", "SP", None),
    ("thoáng mát|thoáng đãng|thông thoáng|thoáng|rộng rãi|rộng rải|rộng|mát mẻ|mát|yên tĩnh|yên tỉnh|ấm cúng|sang trọng|sáng trọng|thơ mộng|thư giãn|chill|độc lạ|lạ mắt|mới lạ|đáng yêu", "SP", +1),
    ("quán đẹp|quán xinh|quán quá đẹp|đẹp|xinh|cảnh đẹp", "SP", +1),
    ("ồn ào|ồn|đông đúc|chật chội|chật|tối tăm|lụp xụp|bừa bộn|hỗn độn|rối mắt|nóng|nắng|quán xấu|xấu", "SP", -1),
    # --- Nhan vien ---
    ("đẹp gái|gái đẹp|đẹp trai|dễ thương|cute|cưng|xinh gái", "ST", +1),
    ("nhân viên|nhân ziên|phục vụ|chủ quán|bà chủ|ông chủ|anh chị chủ|anh chủ|chị chủ|chủ nhiệt|pha chế|thu ngân|bảo vệ|dịch vụ|tác phong|dọn bàn|order|tính tiền|thu tiền|bạn trực|bạn nữ|bạn nam", "ST", None),
    ("nhiệt tình|thân thiện|tận tình|chu đáo|lễ phép|vui tính|vui vẻ|tôn trọng|niềm nở|hiếu khách|ân cần", "ST", +1),
    ("cọc cằn|láo|hỗn|khó chịu|thiếu tôn trọng|hầm hầm|cáu|cau có|quạu|gắt gỏng|chửi|nạt|xúc phạm|ngó lơ|làm ngơ|hạnh họe|hạch sách|đuổi khách|nói xấu|bất lịch sự|thiếu chuyên nghiệp|coi thường", "ST", -1),
    # --- Toc do ---
    ("nhanh chóng|nhanh|ra món nhanh|phục vụ nhanh", "SPD", +1),
    ("chờ lâu|đợi lâu|đợi mãi|chờ mãi|chậm trễ|chậm chạp|chậm|lâu hơn|mất cả tiếng|cả tiếng|1 tiếng|một tiếng|lâu", "SPD", -1),
    # --- Do uong / do an ---
    ("đồ uống|thức uống|nước uống|nước|cà phê|trà sữa|trà|matcha|sinh tố|bánh|đồ ăn|món|hương vị|vị|ly|cacao|ca cao|lipton|bạc xỉu|chân gà|chè|pha", "DR", None),
    ("ngon|thơm|đậm|đậm vị|béo|mượt|đúng vị|chất lượng tốt|tuyệt hảo", "DR", +1),
    ("dở|nhạt|quá ngọt|quá chua|chua|đắng gắt|khét|chát|lợ|mùi ói|không uống được|chất lượng kém|chất lượng không cao|tàn canh|kém chất lượng|tệ hại", "DR", -1),
    # --- Gia ---
    ("giá cả|giá thành|giá|tiền|mức giá", "PR", None),
    ("phải chăng|xứng đáng|tương xứng|xứng|hợp lý|rẻ|bình dân|hợp túi tiền|vừa phải|không đắt|đáng tiền|giá tốt", "PR", +1),
    ("giá cao|hơi cao|quá cao|cao hơn|đắt đỏ|đắt|mắc|chặt chém|không xứng|không tương xứng|hơi mắc|cắt cổ", "PR", -1),
    # --- Ve sinh / co so vat chat ---
    ("nhà vệ sinh|vệ sinh|điều hòa|máy lạnh|quạt|wifi|ổ cắm|bàn ghế|mất điện|ghế", "HY", None),
    ("sạch sẽ|sạch|gọn gàng|ngăn nắp|thơm tho|quét dọn|lau dọn|dọn dẹp", "HY", +1),
    ("bẩn|dơ|hôi|mùi hôi|muỗi|ruồi|gián|tàn thuốc|xuống cấp|dột|cũ kỹ|hư hỏng|ẩm mốc|kiểm tra ly", "HY", -1),
    # --- Do xe ---
    ("đậu xe|đỗ xe|đổ xe|gửi xe|giữ xe|để xe|bãi xe|chỗ đậu|bãi đỗ|parking|nơi đậu|chỗ để xe|chỗ gửi", "PK", None),
    # --- Vi tri ---
    ("vị trí|trung tâm|mặt tiền|dễ tìm|dễ đi|tiện đường|đường vào|gần nhà|gần|ngay trung tâm", "LC", None),
]
GEN_POS = ("thuận tiện|tiện lợi|tiện|tuyệt vời|tuyệt|tốt|ổn|ok|hài lòng|thích|xịn|xuất sắc|đỉnh|ưng|thoải mái|dễ chịu|hay|đáng|10 điểm|10đ|10d|chuẩn|good|nice|great|không có gì để chê|không chê được")
GEN_NEG = ("tệ|chán|thất vọng|tồi|kinh khủng|bực|tức|ghét|chê|thua|không nên|hối hận|dở tệ|kém|ghê|rất tệ|không đạt|chưa tốt|không tốt")
LOCAL_ASPECTS = {"PK", "LC"}
LOCAL_POS = "đắc địa|có|thoải mái|miễn phí|free|thuận lợi|thuận tiện|tiện|rộng|rộng rãi|dễ|tốt|ổn|ok|đẹp|sát|ngay|đủ|nhiều|an toàn"
LOCAL_NEG = "hẹp|thiếu|bất tiện|chật|khó|hạn chế|điểm trừ|lộn xộn|nhỏ|không đủ|xa|hẻo lánh|bị đuổi|đuổi|mất|trộm"
SKIP_NOACC = {"do", "gia", "mat", "ly", "vi", "on", "bill"}
NEG_WORDS = ["không", "chưa", "chẳng", "chả", "đừng", "hiếm"]
TEEN = [(r"\bnv\b", "nhân viên"), (r"\b(ko|k|kh|kg|hok|hong|hông|hổng|hem|khum)\b", "không"), (r"\bnc\b", "nước"),
        (r"\b(cf|cfe|cafe|caphe|coffee|cphe)\b", "cà phê"), (r"\bpv\b", "phục vụ"), (r"\bmik\b", "mình"),
        (r"\b(nvs|wc|toilet)\b", "nhà vệ sinh"), (r"\b(dc|đc|dk)\b", "được"), (r"\b(nhma|nma|nhg)\b", "nhưng"),
        (r"\b(oke|okie|okay|ok+)\b", "ok"), (r"\bqusn\b", "quán"), (r"\bnhân ziên\b|\bnhan zien\b", "nhân viên")]
SPLIT_W = ["nhưng", "tuy nhiên", "tuy", "dù", "mà", "song", "ngoài ra"]
HAS_DIACRITIC = re.compile("[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]")


class Engine:
    """Mot bo may phan tich; T = ham bien doi (giu nguyen hoac bo dau cho review viet khong dau)."""

    def __init__(self, T):
        self.T = T

        skip = SKIP_NOACC if T("á") == "a" else set()
        table = {}
        for pat, a, pol in IMPL:
            for alt in pat.split("|"):
                table[T(alt)] = (a, pol)
        for alt in GEN_POS.split("|"):
            table[T(alt)] = ("GEN", +1)
        for alt in GEN_NEG.split("|"):
            table[T(alt)] = ("GEN", -1)
        for k in skip:
            table.pop(k, None)
        self.table = table
        self.rx = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(k) for k in sorted(table, key=len, reverse=True)) + r")(?!\w)")
        self.neg = {T(w) for w in NEG_WORDS}
        loc = lambda pat: re.compile(r"(?<!\w)(?:" + "|".join(re.escape(T(a)) for a in sorted(pat.split("|"), key=len, reverse=True)) + r")(?!\w)")
        self.lpos, self.lneg = loc(LOCAL_POS), loc(LOCAL_NEG)
        self.thaido = re.compile(r"(?<!\w)" + re.escape(T("thái độ")) + r"(?!\w)")
        self.split = re.compile(r"[.,;!?\n|…:()+/]+|\s-\s|(?<!\w)(?:" + "|".join(re.escape(T(w)) for w in SPLIT_W) + r")(?!\w)")
        self.teen = [(re.compile(p if T("a") == "a" and T("á") == "á" else T(p)), T(r)) for p, r in TEEN]
        self.protect = [(T("không gian"), T("khônggian")), (T("không khí"), T("khôngkhí")), (T("không biết"), T("khôngbiết"))]

    def norm(self, text):
        s = unicodedata.normalize("NFC", str(text).lower())
        s = re.sub(r"(.)\1{2,}", r"\1", s)
        s = self.T(s)
        for rx, r in self.teen:
            s = rx.sub(r, s)
        for a, b in self.protect:
            s = s.replace(a, b)
        return s

    def negated(self, clause, start):
        return any(w in self.neg for w in clause[:start].split()[-2:])

    @staticmethod
    def mask(s, m):
        return s[:m.start()] + "#" * (m.end() - m.start()) + s[m.end():]

    def analyse(self, text):
        s = self.norm(text)
        pos = {a: 0 for a in ASPECTS}
        neg = {a: 0 for a in ASPECTS}
        ment = set()
        for clause in self.split.split(s):
            c = " " + clause.strip() + " "
            if len(c.strip()) < 2:
                continue
            hits, nouns, g, spans = [], set(), 0, []
            for m in self.rx.finditer(c):
                a, pol = self.table[m.group()]
                flip = self.negated(c, m.start())
                if a == "GEN":
                    g += -pol if flip else pol
                elif pol is None:
                    nouns.add(a)
                    if a in LOCAL_ASPECTS:
                        spans.append((a, m.start(), m.end()))
                else:
                    hits.append((a, -pol if flip else pol))
            if self.thaido.search(c):
                nouns.add("ST")
                if g == 0 and not any(a == "ST" for a, _ in hits):
                    g = -1            # "nhan vien thai do" (khong kem tinh tu) = co thai do
            explicit = {h[0] for h in hits}
            for a, st, en in spans:   # PK, LC: cuc tinh theo cua so +-3 tu quanh danh tu
                if a in explicit:
                    continue
                win = " ".join(c[:st].split()[-3:] + ["#"] + c[en:].split()[:3])
                p = sum(-1 if self.negated(win, m.start()) else 1 for m in self.lpos.finditer(win))
                p += sum(1 if self.negated(win, m.start()) else -1 for m in self.lneg.finditer(win))
                ment.add(a)
                if p != 0:
                    hits.append((a, 1 if p > 0 else -1))
            nouns -= LOCAL_ASPECTS
            for a, p in hits:
                ment.add(a)
                (pos if p > 0 else neg)[a] += 1
            hit_aspects = {h[0] for h in hits}
            for a in nouns:
                if a in hit_aspects:
                    continue
                if hits and (g == 0 or a == "ST"):
                    continue          # da co cue cuc tinh o khia canh khac: khong them nhac trung tinh
                ment.add(a)
                if g > 0:
                    pos[a] += 1
                elif g < 0:
                    neg[a] += 1
        return {a: (1 if pos[a] and not neg[a] else -1 if neg[a] and not pos[a] else 0) for a in ment}


_ACC = Engine(lambda x: x)
_NOACC = Engine(strip_accents)


def analyse(text: str) -> dict:
    """{khia canh: +1/-1/0} cho cac khia canh duoc nhac den. Review khong co dau -> bo may bo dau."""
    t = str(text).lower()
    return (_ACC if HAS_DIACRITIC.search(t) else _NOACC).analyse(t)


# =====================================================================================================
# PHAN B - CAC BUOC PHAN TICH
# =====================================================================================================


def step_labels():
    """
    Buoc 0 - Nhan tay 150 review mau (de danh gia tu dien).
    Nhan tay 150 review mau (SP=khong gian, ST=thai do nhan vien, SPD=toc do phuc vu, DR=do uong/do an,
    PR=gia, HY=ve sinh/co so vat chat, PK=do xe, LC=vi tri). +1 khen, -1 che, 0 = lan lon/trung tinh.
    Quy tac: 'ok/on/phai chang' = +1; 'duoc/tam/binh thuong' = 0; ca +1 va -1 trong cung khia canh = 0.
    Nguoi gan nhan: Claude (doc tung review) - KHONG phai chuyen gia con nguoi; Thanh nen kiem tra mau.
    """
    L = {
    1:"SP+",2:"SP+",3:"ST-",4:"",5:"DR+ SP+",6:"SPD- ST-",7:"",8:"DR+ ST+ SP+",9:"ST- SPD-",10:"SP+",
    11:"DR+ PR+ ST+",12:"DR+ ST+ SP+ PK+ LC+",13:"ST-",14:"HY- DR0 SP+",15:"DR0 ST-",16:"SP+",17:"SP+",
    18:"SP+ DR+ PR+",19:"ST-",20:"SPD- ST-",21:"",22:"DR+",23:"DR0 SP0",24:"DR+",25:"SP+ DR0 PR+",26:"",
    27:"LC+ ST+",28:"ST+ DR+",29:"",30:"DR+ PR+ SP+",31:"SP+",32:"DR0 SP+",33:"",34:"DR+ PR+ SP+",35:"DR+",
    36:"LC+ PK- DR- PR- SP-",37:"ST-",38:"ST-",39:"DR-",40:"DR+",41:"",42:"",43:"DR+",44:"ST+ DR+",45:"",
    46:"ST-",47:"SP- DR- PR+",48:"SP+ SPD-",49:"SP+ LC+",50:"ST-",51:"ST- SPD-",52:"SP+ ST-",53:"ST+",54:"DR-",
    55:"DR+ ST+ SP+",56:"DR+ ST+",57:"DR+ ST+ HY+",58:"SP0",59:"ST-",60:"DR-",61:"DR-",62:"ST+ DR+",
    63:"SP+ ST+ DR+",64:"ST+",65:"",66:"ST-",67:"SP+ LC+",68:"PR- DR- HY-",69:"PR-",70:"DR+ SP+ ST+",
    71:"DR+ SP+",72:"DR+ ST-",73:"",74:"ST-",75:"SP+",
    76:"PR+ DR+",77:"SP0",78:"DR-",79:"DR0",80:"SP+",81:"DR+ SP+",82:"SP+ ST+",83:"SP+",84:"SPD-",
    85:"DR+ SP+ ST-",86:"SP+",87:"",88:"ST-",89:"SP+",90:"SP+",91:"SP+ DR+ ST+",92:"",93:"DR+",94:"DR+ ST-",
    95:"SP+ ST+",96:"ST+",97:"DR- LC+",98:"HY-",99:"DR+",100:"ST+",101:"DR+",102:"SP+",103:"DR+ PR+",
    104:"ST- DR0",105:"PR-",106:"",107:"",108:"SP+ SPD-",109:"SP+",110:"DR+ SP+",111:"SP+ ST+",112:"DR+ ST+",
    113:"SP+ PR+",114:"SP- DR- PR- HY-",115:"SP+ DR+ ST+ SPD+",116:"DR-",117:"SPD- DR-",118:"SP+",
    119:"SP0 ST+ DR+",120:"",121:"DR-",122:"",123:"",124:"LC+ SP+",125:"SP+",126:"DR0",127:"PR+ SP+ HY+",
    128:"",129:"SP+ PR+",130:"SP+ DR+ ST-",131:"DR+ ST-",132:"HY-",133:"ST-",134:"",135:"SP+",136:"ST-",
    137:"PR+",138:"SP+ SPD+ DR+ PR+",139:"ST-",140:"DR+ ST+",141:"PR- ST-",142:"ST+",143:"SP+",144:"SP+",
    145:"ST-",146:"SP+",147:"PR- DR+",148:"",149:"LC+",150:"ST-"}
    A = ["SP","ST","SPD","DR","PR","HY","PK","LC"]
    rows = []
    for vid, s in L.items():
        d = {"vid": vid, **{a: None for a in A}}
        for tok in s.split():
            d[tok[:-1] if tok[-1] in "+-" else tok[:-1]] = {"+":1,"-":-1,"0":0}[tok[-1]]
        rows.append(d)
    out = pd.DataFrame(rows)
    assert len(out) == 150 and out.vid.is_unique
    root = Path(__file__).resolve().parents[1]
    out.to_csv(root/"01_data/processed/validation_labels_150.csv", index=False)
    print((out[A].notna().sum()).to_string()); print(out[A].apply(lambda c:c.value_counts()).fillna(0).astype(int).to_string())


def step_clean():
    """
    Buoc 1 - Lam sach review.
    Buoc 1 - Lam sach review Google Maps (Gia Nghia).
    Input : 01_data/raw/gmaps_reviews_raw.xlsx
    Output: 01_data/processed/reviews_clean.csv, 04_tables/T01_lam_sach_tom_tat.csv
    """
    raw = pd.read_excel(ROOT/"01_data/raw/gmaps_reviews_raw.xlsx", usecols=[
        "place/name","place/address","rating","text","publishedAt","language",
        "ownerResponse/text","engagement/likes","reviewId"])
    raw = raw.rename(columns={"place/name":"place","place/address":"address","ownerResponse/text":"owner_reply",
                              "engagement/likes":"likes","publishedAt":"published"})
    log = [("Tong review thu thap", len(raw))]

    # 1) bo quan khong phai do uong (nhieu: bat dong san)
    NOISE = ["BẤT ĐỘNG SẢN"]
    m = raw.place.str.contains("|".join(NOISE), case=False, na=False)
    log.append(("Loai quan khong lien quan (BDS)", int(m.sum()))); raw = raw[~m]

    # 2) trung lap
    d = raw.duplicated("reviewId"); log.append(("Trung reviewId", int(d.sum()))); raw = raw[~d]

    # 3) chuan hoa
    raw["published"] = pd.to_datetime(raw.published, utc=True).dt.tz_localize(None)
    raw["year"] = raw.published.dt.year
    raw["text"] = raw.text.fillna("").astype(str).str.replace(r"\s+"," ",regex=True).str.strip()
    raw["has_text"] = raw.text.str.len() > 0
    raw["n_chars"] = raw.text.str.len()
    raw["n_words"] = raw.text.str.split().str.len().where(raw.has_text, 0)
    raw["owner_replied"] = raw.owner_reply.notna()
    raw["low_star"] = (raw.rating <= 2).astype(int)

    # 4) nhom thuong hieu (theo TEN - heuristic)
    def brand(n):
        n=n.lower()
        if "godere" in n: return "Godere"
        if "miti" in n: return "MITI"
        if "dano" in n: return "Dano"
        if "enjoy" in n: return "Enjoy"
        if "tocotoco" in n: return "TocoToco"
        return "Quan dia phuong khac"
    raw["brand_group"] = raw.place.map(brand)

    # 5) review co text: giu cot dung cho NLP; danh dau text qua ngan (<3 tu) va khong phai tieng Viet
    raw["is_vi"] = raw.language.fillna("vi").eq("vi")
    raw["too_short"] = raw.has_text & (raw.n_words < 3)
    log += [("Review co text", int(raw.has_text.sum())),
            ("  - tieng Viet", int((raw.has_text & raw.is_vi).sum())),
            ("  - qua ngan (<3 tu)", int(raw.too_short.sum())),
            ("Review sau lam sach (tat ca)", len(raw))]
    raw.to_csv(ROOT/"01_data/processed/reviews_clean.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(log, columns=["buoc","so_dong"]).to_csv(ROOT/"04_tables/T01_lam_sach_tom_tat.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(log).to_string(index=False))


def step_eda():
    """
    Buoc 2 - EDA review.
    Buoc 2 - EDA review (phuc vu Ch4; nhom truong co the dung lai cho Ch3).
    Output: 03_figures/F01..F04, 04_tables/T02..T03
    """
    df = pd.read_csv(ROOT/"01_data/processed/reviews_clean.csv", parse_dates=["published"])
    C = "#2E5C8A"; R = "#C0392B"

    # F01 phan bo sao: tat ca vs co text
    fig, ax = plt.subplots(figsize=(6,3.6))
    a = df.rating.value_counts(normalize=True).sort_index()*100
    b = df[df.has_text].rating.value_counts(normalize=True).sort_index()*100
    x = np.arange(1,6); ax.bar(x-.2,a.reindex(x),.4,color=C,label=f"Tất cả (n={len(df):,})")
    ax.bar(x+.2,b.reindex(x),.4,color="#8FB3D9",label=f"Có nội dung (n={int(df.has_text.sum()):,})")
    ax.set_xlabel("Số sao"); ax.set_ylabel("% review"); ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(ROOT/"03_figures/F01_phan_bo_sao.png"); plt.close()

    # F02 diem TB va ty le 1-2 sao theo quan (>=40 review)
    g = df.groupby("place").agg(n=("rating","size"),avg=("rating","mean"),low=("low_star","mean"),txt=("has_text","mean")).query("n>=40").sort_values("avg")
    fig, ax = plt.subplots(figsize=(7,6.2))
    ax.barh(g.index,g.avg,color=np.where(g.avg<4.1,R,C)); ax.set_xlim(3,5)
    for i,(v,n) in enumerate(zip(g.avg,g.n)): ax.text(v+.01,i,f"{v:.2f} (n={n})",va="center",fontsize=7)
    ax.set_xlabel("Điểm TB Google (mẫu thu thập)"); ax.tick_params(axis="y",labelsize=7); fig.tight_layout()
    fig.savefig(ROOT/"03_figures/F02_diem_theo_quan.png"); plt.close()
    g.round(3).to_csv(ROOT/"04_tables/T02_theo_quan.csv",encoding="utf-8-sig")

    # F03 so review + diem TB theo nam
    y = df[df.year>=2019].groupby("year").agg(n=("rating","size"),avg=("rating","mean"))
    fig, ax = plt.subplots(figsize=(6,3.4)); ax.bar(y.index,y.n,color="#8FB3D9"); ax.set_ylabel("Số review")
    ax2 = ax.twinx(); ax2.plot(y.index,y.avg,color=R,marker="o"); ax2.set_ylim(3.5,5); ax2.set_ylabel("Điểm TB",color=R)
    ax2.spines["top"].set_visible(False); fig.tight_layout(); fig.savefig(ROOT/"03_figures/F03_theo_nam.png"); plt.close()
    y.round(3).to_csv(ROOT/"04_tables/T03_theo_nam.csv",encoding="utf-8-sig")

    # F04 do dai review theo sao + owner reply
    t = df[df.has_text]
    fig, ax = plt.subplots(figsize=(6,3.4))
    ax.boxplot([t[t.rating==s].n_words.clip(upper=120) for s in range(1,6)],labels=range(1,6),showfliers=False)
    ax.set_xlabel("Số sao"); ax.set_ylabel("Số từ (cắt ở 120)"); fig.tight_layout(); fig.savefig(ROOT/"03_figures/F04_do_dai_theo_sao.png"); plt.close()

    # thong ke tong hop
    s = {"n_review":len(df),"n_place":df.place.nunique(),"co_text":int(df.has_text.sum()),"ty_le_co_text":df.has_text.mean(),
         "ty_le_1_2_sao":df.low_star.mean(),"ty_le_1_2_sao_trong_co_text":t.low_star.mean(),
         "chu_tra_loi":df.owner_replied.mean(),"trung_vi_so_tu":t.n_words.median(),"sao_TB":df.rating.mean()}
    pd.Series(s).round(4).to_csv(ROOT/"04_tables/T04_thong_ke_tong_hop.csv",encoding="utf-8-sig",header=["gia_tri"])
    print(pd.Series(s).round(3).to_string()); print(g.tail(3)); print(y)


def step_validate():
    """
    Buoc 3 - Danh gia tu dien ABSA.
    Buoc 3a - Danh gia tu dien ABSA tren 150 review gan nhan tay.
    dev = vid 1-50 (dung de sua tu dien), test = vid 51-150 (khong xem loi khi sua tu dien).
    """
    s = pd.read_csv(ROOT / "01_data/processed/validation_sample_150.csv").merge(
        pd.read_csv(ROOT / "01_data/processed/validation_labels_150.csv"), on="vid")
    pred = pd.DataFrame([analyse(t) for t in s.text]).reindex(columns=ASPECTS)


    def evaluate(mask, name):
        rows = []
        for a in ASPECTS:
            y = s.loc[mask, a].notna().values
            p = pred.loc[mask, a].notna().values
            tp = (y & p).sum()
            P = tp / max(p.sum(), 1)
            R = tp / max(y.sum(), 1)
            F = 2 * P * R / max(P + R, 1e-9)
            both = y & p
            acc = (s.loc[mask, a].values[both] == pred.loc[mask, a].values[both]).mean() if both.sum() else np.nan
            rows.append((a, int(y.sum()), int(p.sum()), round(P, 2), round(R, 2), round(F, 2), int(both.sum()),
                         None if np.isnan(acc) else round(acc, 2)))
        d = pd.DataFrame(rows, columns=["aspect", "n_true", "n_pred", "P", "R", "F1", "n_both", "acc_polarity"])
        print(name)
        print(d.to_string(index=False))
        return d


    dev, test = s.vid <= 50, s.vid > 50
    evaluate(dev, "DEV")
    dt = evaluate(test, "TEST")
    dt.to_csv(ROOT / "04_tables/T06_danh_gia_tu_dien_test.csv", index=False)


    def boot_ci(mask, a, B=2000, seed=0):
        """CI 95% (bootstrap theo review) cho F1 phat hien khia canh va do chinh xac cuc tinh."""
        rng = np.random.default_rng(seed)
        idx = np.where(mask)[0]
        y = s[a].notna().values
        p = pred[a].notna().values
        agree = (s[a].values == pred[a].values) & y & p
        f1s, accs = [], []
        for _ in range(B):
            b = rng.choice(idx, len(idx))
            tp = (y[b] & p[b]).sum()
            f1s.append(2 * tp / max(y[b].sum() + p[b].sum(), 1))
            both = (y[b] & p[b]).sum()
            accs.append(agree[b].sum() / both if both else np.nan)
        q = lambda v: tuple(np.round(np.nanpercentile(v, [2.5, 97.5]), 2))
        return q(f1s), q(accs)


    print("Bootstrap 95% CI tren TEST (F1 phat hien, do chinh xac cuc tinh):")
    for a in ["SP", "ST", "DR", "PR"]:
        print(a, *boot_ci(test.values, a))
    # gop dev+test = 150 review (tu dien da sua tren dev nen so lieu dev lac quan; test la so lieu dang tin)
    macro = pd.concat([s.loc[test, ASPECTS].stack().rename("y"), pred.loc[test, ASPECTS].stack().rename("p")], axis=1)
    if "-v" in sys.argv:
        which = dev if "dev" in sys.argv else test
        for i in s[which].index:
            t = {a: int(s.loc[i, a]) for a in ASPECTS if pd.notna(s.loc[i, a])}
            p = {a: int(pred.loc[i, a]) for a in ASPECTS if pd.notna(pred.loc[i, a])}
            if t != p:
                print(s.vid[i], "|", s.text[i][:110], "\n   TRUE", t, "PRED", p)


def step_absa():
    """
    Buoc 4 - Ap dung tu dien ABSA cho toan bo review.
    Buoc 3b - Ap dung tu dien ABSA (da dong bang) cho toan bo review tieng Viet co noi dung.
    Output: 01_data/processed/reviews_absa.csv, 04_tables/T05_khia_canh_tong_hop.csv
    """
    df = pd.read_csv(ROOT / "01_data/processed/reviews_clean.csv")
    t = df[df.has_text & df.is_vi].copy().reset_index(drop=True)
    res = pd.DataFrame([analyse(x) for x in t.text]).reindex(columns=ASPECTS)
    t = pd.concat([t, res.add_prefix("a_")], axis=1)
    t.to_csv(ROOT / "01_data/processed/reviews_absa.csv", index=False, encoding="utf-8-sig")

    rows = []
    for a in ASPECTS:
        c = t["a_" + a]
        m = c.notna()
        rows.append({"khia_canh": ASPECT_VI[a], "ma": a, "n_nhac": int(m.sum()), "pct_review": round(m.mean() * 100, 1),
                     "khen": int((c == 1).sum()), "che": int((c == -1).sum()), "trung_tinh_lan_lon": int((c == 0).sum()),
                     "pct_che_trong_nhac": round((c == -1).sum() / max(m.sum(), 1) * 100, 1),
                     "pct_1_2_sao_trong_nhac": round(t.loc[m, "low_star"].mean() * 100, 1),
                     "pct_1_2_sao_trong_che": round(t.loc[c == -1, "low_star"].mean() * 100, 1) if (c == -1).any() else None})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "04_tables/T05_khia_canh_tong_hop.csv", index=False, encoding="utf-8-sig")
    print(len(t), "review phan tich;", int(res.notna().any(axis=1).sum()), "co it nhat 1 khia canh")
    print(out.to_string(index=False))
    if "-s" in sys.argv:            # in mau de kiem tra tay do chinh xac: -s ASPECT N
        a, n = sys.argv[sys.argv.index("-s") + 1], int(sys.argv[sys.argv.index("-s") + 2])
        for _, r in t[t["a_" + a].notna()].sample(min(n, int(t["a_" + a].notna().sum())), random_state=1).iterrows():
            print(int(r["a_" + a]), r.rating, "|", r.text[:160])


def step_model():
    """
    Buoc 5 - Mo hinh review 1-2 sao.
    Buoc 4 - Khia canh nao keo review xuong 1-2 sao?
    Muc tieu: tra loi "khach Gia Nghia che gi nhieu nhat va Highlands phai lam tot hon o dau".
    Mo hinh:  M0 baseline (ty le nen) | M1 logistic tren co khia canh (khen/che) | M2 TF-IDF + logistic | M3 = M1 + M2.
    Danh gia: StratifiedGroupKFold theo QUAN (khong de cung mot quan o ca train va test), lap 5 seed.
    Output: 03_figures/F05..F07, 04_tables/T07..T09
    """
    t = pd.read_csv(ROOT / "01_data/processed/reviews_absa.csv")
    MAIN = ["SP", "ST", "SPD", "DR", "PR", "HY"]            # PK, LC qua it de uoc luong
    NAME = {"SP": "Không gian/View", "ST": "Thái độ nhân viên", "SPD": "Tốc độ phục vụ", "DR": "Đồ uống/đồ ăn",
            "PR": "Giá cả", "HY": "Vệ sinh/CSVC"}
    for a in MAIN:
        t[a + "_neg"] = (t["a_" + a] == -1).astype(int)
        t[a + "_pos"] = (t["a_" + a] == 1).astype(int)
    FEATS = [a + s for a in MAIN for s in ("_neg", "_pos")]
    y = t.low_star.values
    X1 = t[FEATS].values.astype(float)
    groups = t.place.values
    print(f"n={len(t)}, 1-2 sao={y.sum()} ({y.mean():.1%}), so quan={t.place.nunique()}")

    # ---------- 1) Mo ta: ty le nhac che trong review 1-2 sao vs con lai ----------
    rows = []
    for a in MAIN:
        lo, hi = t[y == 1], t[y == 0]
        rows.append({"khia_canh": NAME[a], "ma": a,
                     "che_trong_1_2sao_%": round((lo["a_" + a] == -1).mean() * 100, 1),
                     "che_trong_3_5sao_%": round((hi["a_" + a] == -1).mean() * 100, 1),
                     "khen_trong_1_2sao_%": round((lo["a_" + a] == 1).mean() * 100, 1),
                     "khen_trong_3_5sao_%": round((hi["a_" + a] == 1).mean() * 100, 1),
                     "n_che": int((t["a_" + a] == -1).sum())})
    desc = pd.DataFrame(rows)
    desc.to_csv(ROOT / "04_tables/T07_che_khen_theo_nhom_sao.csv", index=False, encoding="utf-8-sig")
    print(desc.to_string(index=False))

    # ---------- 2) Odds ratio (statsmodels, khong phat) + CI 95% ----------
    Xs = sm.add_constant(pd.DataFrame(X1, columns=FEATS))
    fit = sm.Logit(y, Xs).fit(disp=0)
    ci = fit.conf_int()
    orr = pd.DataFrame({"feature": FEATS, "OR": np.exp(fit.params[FEATS]).values,
                        "CI_low": np.exp(ci.loc[FEATS, 0]).values, "CI_high": np.exp(ci.loc[FEATS, 1]).values,
                        "p": fit.pvalues[FEATS].values, "n_feature": X1.sum(axis=0).astype(int)})
    orr["khia_canh"] = [NAME[f[:-4].replace("_", "")] if False else NAME[f.split("_")[0]] for f in FEATS]
    orr["huong"] = ["che" if f.endswith("neg") else "khen" for f in FEATS]
    orr.round(4).to_csv(ROOT / "04_tables/T08_odds_ratio.csv", index=False, encoding="utf-8-sig")
    print(orr.round(3).to_string(index=False))

    # ---------- 3) So sanh mo hinh bang CV theo quan ----------
    tf = dict(ngram_range=(1, 2), min_df=3, sublinear_tf=True, strip_accents=None, lowercase=True)


    def run_cv(seed):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        out = {m: np.zeros(len(t)) for m in ("M0", "M1", "M2", "M3")}
        for tr, te in cv.split(X1, y, groups):
            out["M0"][te] = y[tr].mean()
            m1 = LogisticRegression(C=1.0, max_iter=2000, class_weight=None).fit(X1[tr], y[tr])
            out["M1"][te] = m1.predict_proba(X1[te])[:, 1]
            v = TfidfVectorizer(**tf).fit(t.text.iloc[tr])
            T_tr, T_te = v.transform(t.text.iloc[tr]), v.transform(t.text.iloc[te])
            m2 = LogisticRegression(C=2.0, max_iter=2000).fit(T_tr, y[tr])
            out["M2"][te] = m2.predict_proba(T_te)[:, 1]
            m3 = LogisticRegression(C=1.0, max_iter=2000).fit(hstack([T_tr, csr_matrix(X1[tr])]).tocsr(), y[tr])
            out["M3"][te] = m3.predict_proba(hstack([T_te, csr_matrix(X1[te])]).tocsr())[:, 1]
        return out


    res = []
    for seed in range(5):
        o = run_cv(seed)
        for m, p in o.items():
            res.append({"seed": seed, "model": m, "AUC": roc_auc_score(y, p), "PR_AUC": average_precision_score(y, p),
                        "Brier": brier_score_loss(y, p)})
    res = pd.DataFrame(res)
    summ = res.groupby("model").agg(AUC=("AUC", "mean"), AUC_sd=("AUC", "std"), PR_AUC=("PR_AUC", "mean"),
                                    PR_sd=("PR_AUC", "std"), Brier=("Brier", "mean")).round(3)
    summ["mo_ta"] = ["Baseline: ty le nen", "Chi 12 bien khia canh (khen/che)", "TF-IDF 1-2 gram", "TF-IDF + khia canh"]
    summ.to_csv(ROOT / "04_tables/T09_so_sanh_mo_hinh.csv", encoding="utf-8-sig")
    print(summ.to_string())
    print("Ty le 1-2 sao (PR-AUC cua mo hinh ngau nhien) =", round(y.mean(), 3))

    # ---------- 4) Tu quan trong nhat (M2 fit toan bo, chi de dien giai) ----------
    v = TfidfVectorizer(**tf).fit(t.text)
    m2 = LogisticRegression(C=2.0, max_iter=2000).fit(v.transform(t.text), y)
    co = pd.Series(m2.coef_[0], index=v.get_feature_names_out()).sort_values()
    pd.concat([co.head(15).rename("toward_5star"), co.tail(25)[::-1].rename("toward_1_2star")], axis=1).to_csv(
        ROOT / "04_tables/T10_tu_khoa_M2.csv", encoding="utf-8-sig")
    print("Tu day review xuong 1-2 sao:", list(co.tail(25)[::-1].index))

    # ---------- 5) Do ben: bo quan lon nhat / chi review du dai ----------
    rob = []
    top = t.place.value_counts().index[:3]
    for name, mask in [("Tat ca", np.ones(len(t), bool)), ("Bo 3 quan nhieu review nhat", ~t.place.isin(top).values),
                       ("Chi review >=5 tu", (t.n_words >= 5).values)]:
        Xr = sm.add_constant(pd.DataFrame(X1[mask], columns=FEATS))
        try:
            f = sm.Logit(y[mask], Xr).fit(disp=0)
            rob.append({"mau": name, "n": int(mask.sum()), "OR_ST_che": np.exp(f.params["ST_neg"]),
                        "OR_DR_che": np.exp(f.params["DR_neg"]), "OR_PR_che": np.exp(f.params["PR_neg"]),
                        "OR_SP_che": np.exp(f.params["SP_neg"]), "OR_HY_che": np.exp(f.params["HY_neg"])})
        except Exception as e:
            rob.append({"mau": name, "n": int(mask.sum()), "loi": str(e)[:60]})
    rob = pd.DataFrame(rob).round(2)
    rob.to_csv(ROOT / "04_tables/T11_do_ben_OR.csv", index=False, encoding="utf-8-sig")
    print(rob.to_string(index=False))

    # ---------- Hinh ----------
    C_NEG, C_POS, C_GREY = "#C0392B", "#2E5C8A", "#9AA5B1"
    d = desc.sort_values("che_trong_1_2sao_%")
    fig, ax = plt.subplots(figsize=(7, 3.8))
    yy = np.arange(len(d))
    ax.barh(yy + .2, d["che_trong_1_2sao_%"], .38, color=C_NEG, label="Trong review 1–2 sao")
    ax.barh(yy - .2, d["che_trong_3_5sao_%"], .38, color=C_GREY, label="Trong review 3–5 sao")
    ax.set_yticks(yy, d.khia_canh)
    for i, (a, b) in enumerate(zip(d["che_trong_1_2sao_%"], d["che_trong_3_5sao_%"])):
        ax.text(a + .5, i + .2, f"{a:.0f}%", va="center", fontsize=8)
        ax.text(b + .5, i - .2, f"{b:.1f}%", va="center", fontsize=8, color="#555")
    ax.set_xlabel("% review có nhắc chê khía cạnh"); ax.legend(frameon=False, loc="lower right"); fig.tight_layout()
    fig.savefig(ROOT / "03_figures/F05_che_theo_nhom_sao.png"); plt.close()

    o = orr[orr.huong == "che"].sort_values("OR")
    fig, ax = plt.subplots(figsize=(6.6, 3.6))
    yy = np.arange(len(o))
    ax.errorbar(o.OR, yy, xerr=[o.OR - o.CI_low, o.CI_high - o.OR], fmt="o", color=C_NEG, capsize=3)
    ax.axvline(1, color="#555", ls="--", lw=1); ax.set_xscale("log")
    ax.set_yticks(yy, [f"{k} (n={n})" for k, n in zip(o.khia_canh, o.n_feature)])
    ax.set_xlabel("Odds ratio của review 1–2 sao khi có chê khía cạnh (thang log, CI 95%)"); fig.tight_layout()
    fig.savefig(ROOT / "03_figures/F06_odds_ratio_che.png"); plt.close()

    fig, ax = plt.subplots(figsize=(5.6, 3.4))
    order = ["M0", "M1", "M2", "M3"]
    ax.bar(order, summ.loc[order, "PR_AUC"], yerr=summ.loc[order, "PR_sd"], color=[C_GREY, C_POS, "#8FB3D9", "#1F4A73"], capsize=3)
    ax.axhline(y.mean(), color="#555", ls="--", lw=1); ax.set_ylabel("PR-AUC (CV theo quán, 5 lần lặp)")
    ax.text(3.45, y.mean() + .01, "ngẫu nhiên", ha="right", fontsize=8, color="#555"); fig.tight_layout()
    fig.savefig(ROOT / "03_figures/F07_so_sanh_mo_hinh.png"); plt.close()


def step_export_check():
    """
    Buoc 6 - Xuat 150 nhan de kiem tra tay.
    Xuat 150 review da gan nhan + du doan tu dien ra Excel de Thanh kiem tra tay.
    """
    s = pd.read_csv(ROOT/"01_data/processed/validation_sample_150.csv").merge(pd.read_csv(ROOT/"01_data/processed/validation_labels_150.csv"), on="vid")
    pred = pd.DataFrame([analyse(t) for t in s.text]).reindex(columns=ASPECTS)
    f = lambda v: "" if pd.isna(v) else {1: "+", -1: "-", 0: "0"}[int(v)]
    out = pd.DataFrame({"vid": s.vid, "tap": ["dev" if v <= 50 else "test" for v in s.vid], "sao": s.rating, "review": s.text,
        "nhan_Claude": [" ".join(f"{a}{f(s.loc[i,a])}" for a in ASPECTS if pd.notna(s.loc[i, a])) for i in s.index],
        "tu_dien_du_doan": [" ".join(f"{a}{f(pred.loc[i,a])}" for a in ASPECTS if pd.notna(pred.loc[i, a])) for i in s.index]})
    out["khop"] = (out.nhan_Claude == out.tu_dien_du_doan).map({True: "x", False: ""})
    out["Thanh_kiem_tra (dong y/sua)"] = ""
    out.to_excel(ROOT/"04_tables/T12_kiem_tra_nhan_150_review.xlsx", index=False)
    print(out.khop.eq("x").mean().round(3), "ty le khop hoan toan tren 150")


def step_tiktok():
    """
    Buoc 7 - TikTok mo ta.
    Buoc 5 - TikTok: phan tich MO TA (khong phai mo hinh du doan).
    Cau hoi: trong 160 video cao duoc bang 8 tu khoa "Highlands + Gia Nghia/Dak Nong", bao nhieu video that su noi ve
    Highlands Coffee, bao nhieu noi ve khu vuc Gia Nghia, va chu de/luot xem khac nhau the nao?
    Phan loai bang quy tac tu khoa (xem RULES), sau do in danh sach de kiem tra tay.
    Output: 04_tables/T13..T14, 03_figures/F08..F09, 01_data/processed/tiktok_classified.csv
    """
    d = pd.read_csv(ROOT / "01_data/raw/tiktok_videos_raw.csv")

    tags = d[[c for c in d.columns if c.startswith("hashtags/") and c.endswith("/name")]].fillna("").agg(" ".join, axis=1)
    d["full"] = (d.text.fillna("") + " " + tags).str.lower()
    d["views"] = d.playCount.astype(float)
    d["date"] = pd.to_datetime(d.createTimeISO, utc=True).dt.tz_localize(None)

    # ---- quy tac phan loai (thu tu uu tien tu tren xuong) ----
    FOREIGN = r"escoc|escócia|scotland|schotland|highlands na |highland college|highlandscollege|highlandshighschool|highschool|spousevisa"
    REALEST = r"highlandview|hightlandview|\bbds|bất động sản|farmstay|muabannhadat|dinhhiepbds|đầu tư|lakehill"
    HC = r"highlands? ?coffee|highlandscoffee|higlandscoffee|highland coffee|hightland|highlands?\b|highland(?=\w)|\bhl\b"
    HC_NOT = r"eva village|robin hotel|lodge resort|soria|retreat|central ?highlands|centralhighlands|highlands of vietnam"  # "Central Highlands" = Tay Nguyen
    LOCAL = r"gia nghĩa|gianghia|gia nghia|đắk nông|đăk nông|dak nong|daknong|đăknông|đak nông|48đakknông|đắk nong"
    FOOD = r"cafe|quán|ẩm thực|đồ ăn|hẹn hò|trà sữa|mì cay|reviewgianghia|chundilam|musicbox|quảng trường|đồ âu"
    TRAVEL = r"thác|hồ |tà đùng|geopark|unesco|travel|tour|waterfall|hang c8|núi lửa|trekking|du lịch|dulich|lake|khám phá|cảnh đẹp"

    TOPIC = [                                   # chu de ben trong nhom Highlands Coffee
        ("Tuyển dụng / chuyện đi làm", r"tuyển|tuyen|apply|thử việc|đi làm|dilam|nhân viên|team |sm1|nv "),
        ("Khai trương / chi nhánh mới", r"khai trương|khai truong|cập bến|chi nhánh|1000|nghìn"),
        ("Mã giảm giá / ưu đãi", r"mã giảm|magiam|0 đồng|0₫|ưu đãi|mua 1|combo|voucher|ly thứ 3"),
        ("Kinh doanh / thương hiệu / marketing", r"kinh doanh|marketing|case study|starbucks|thương hiệu|đế chế|kinhte|bí mật|tranh cãi"),
        ("Đồ uống / trải nghiệm tại quán", r"latte|yến mạch|matcha|xịt kem|phin|cà phê|ly |uống|ăn |món|gọi món|check|hẹn hò|chill|view|noel|giáng sinh"),
    ]

    rows = []
    for i, r in d.iterrows():
        f = r.full
        if re.search(FOREIGN, f):
            grp = "Highlands khác (Scotland, trường học…)"
        elif re.search(REALEST, f):
            grp = "Bất động sản / farmstay / #highlandview"
        elif re.search(HC, f) and not re.search(HC_NOT, f):
            grp = "Highlands Coffee"
        elif not f.strip():
            grp = "Không có mô tả"
        elif re.search(LOCAL, f) and re.search(FOOD, f):
            grp = "Quán ăn / cà phê / đời sống tại Gia Nghĩa (không nhắc Highlands)"
        elif re.search(TRAVEL, f):
            grp = "Du lịch / tin tức Đắk Nông (không nhắc Highlands Coffee)"
        else:
            grp = "Khác (không liên quan)"
        topic = ""
        if grp == "Highlands Coffee":
            topic = "Khác"
            for name, pat in TOPIC:
                if re.search(pat, f):
                    topic = name
                    break
        local = bool(re.search(LOCAL, f)) or str(r.get("locationMeta/city", "")) in ("Gia Nghĩa",)
        rows.append((grp, topic, local))
    d[["nhom", "chu_de", "local"]] = pd.DataFrame(rows, index=d.index)
    # sua tay sau khi doc tung video (ly do ghi ben canh)
    OVERRIDE = {0: ("Quán ăn / cà phê / đời sống tại Gia Nghĩa (không nhắc Highlands)", ""),   # video quan mi cay SANCHA, chi gan hashtag
                94: ("Highlands Coffee", "Khác")}                                                # clip ky niem cong viec, khong ro chu de
    for k, (g, tp) in OVERRIDE.items():
        d.loc[k, ["nhom", "chu_de"]] = [g, tp]
    d["is_hc"] = d.nhom.eq("Highlands Coffee")

    if "-v" in sys.argv:
        for g in d.nhom.unique():
            print("\n=====", g)
            for i, r in d[d.nhom == g].iterrows():
                print(i, "L" if r.local else "-", f"{r.chu_de[:14]:14}", int(r.views), "|", str(r.text).replace("\n", " ")[:90])

    # ---- T13: loc nhieu ----
    t13 = d.groupby("nhom").agg(so_video=("id", "size"), tong_luot_xem=("views", "sum"), median_luot_xem=("views", "median")).reset_index()
    t13["ty_le_%"] = (t13.so_video / len(d) * 100).round(1)
    t13 = t13.sort_values("so_video", ascending=False)
    t13.round(0).to_csv(ROOT / "04_tables/T13_tiktok_loc_nhieu.csv", index=False, encoding="utf-8-sig")
    print(t13.to_string(index=False))

    hc = d[d.is_hc]
    print(f"\nVideo Highlands Coffee: {len(hc)} / {len(d)}; nhac khu vuc (Gia Nghia / Dak Nong): {int(hc.local.sum())}")
    print("Theo tu khoa tim:\n", d.groupby("searchQuery").is_hc.agg(["sum", "size"]))

    # ---- T14: chu de trong nhom HC ----
    t14 = hc.groupby("chu_de").agg(so_video=("id", "size"), median_luot_xem=("views", "median"),
                                    median_like=("diggCount", "median"), so_local=("local", "sum")).reset_index()
    t14["ty_le_%"] = (t14.so_video / len(hc) * 100).round(1)
    t14 = t14.sort_values("so_video", ascending=False)
    t14.round(0).to_csv(ROOT / "04_tables/T14_tiktok_chu_de_HC.csv", index=False, encoding="utf-8-sig")
    print(t14.to_string(index=False))

    # (khong so sanh view 'nhac khu vuc' vs 'khong' vi chi co 1 video HC nhac khu vuc -> khong du de so sanh)
    d.drop(columns=["full"]).to_csv(ROOT / "01_data/processed/tiktok_classified.csv", index=False, encoding="utf-8-sig")

    # ---- hinh ----
    C1, C2, CG = "#C0392B", "#2E5C8A", "#9AA5B1"
    o = t13.sort_values("so_video")
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    cols = [C1 if n == "Highlands Coffee" else CG for n in o.nhom]
    ax.barh(o.nhom, o.so_video, color=cols)
    for y_, v in enumerate(o.so_video):
        ax.text(v + .8, y_, f"{v} ({v / len(d) * 100:.0f}%)", va="center", fontsize=8)
    ax.set_xlabel("Số video (tổng 160 video thu được)"); ax.set_xlim(0, o.so_video.max() * 1.18)
    fig.tight_layout(); fig.savefig(ROOT / "03_figures/F08_tiktok_loc_nhieu.png"); plt.close()

    o = t14.sort_values("so_video")
    fig, ax = plt.subplots(figsize=(7, 3.1))
    ax.barh(o.chu_de, o.so_video, color=C2)
    for y_, (v, l) in enumerate(zip(o.so_video, o.so_local)):
        ax.text(v + .3, y_, f"{v}" + (f" (nhắc khu vực: {int(l)})" if l else ""), va="center", fontsize=8)
    ax.set_xlabel(f"Số video Highlands Coffee (n={len(hc)})"); ax.set_xlim(0, o.so_video.max() * 1.35)
    fig.tight_layout(); fig.savefig(ROOT / "03_figures/F09_tiktok_chu_de_HC.png"); plt.close()


def step_dashboard():
    """
    Buoc 8 - Du lieu cho dashboard.
    Buoc 6a - Gom du lieu GON cho dashboard (khong de reviewId, owner_reply, address).
    Output: 06_dashboard/data/*.csv
    """
    OUT = ROOT / "06_dashboard/data"
    OUT.mkdir(parents=True, exist_ok=True)
    r = pd.read_csv(ROOT / "01_data/processed/reviews_absa.csv")
    keep = ["place", "brand_group", "rating", "year", "text", "n_words", "low_star"] + [c for c in r.columns if c.startswith("a_")]
    r[keep].to_csv(OUT / "reviews.csv", index=False, encoding="utf-8-sig")
    for f in ["T01_lam_sach_tom_tat", "T05_khia_canh_tong_hop", "T06_danh_gia_tu_dien_test", "T08_odds_ratio",
              "T09_so_sanh_mo_hinh", "T11_do_ben_OR", "T13_tiktok_loc_nhieu", "T14_tiktok_chu_de_HC"]:
        shutil.copy(ROOT / f"04_tables/{f}.csv", OUT / f"{f}.csv")
    print("ok", len(r), "review;", sorted(p.name for p in OUT.iterdir()))


STEPS = ['labels', 'clean', 'eda', 'validate', 'absa', 'model', 'export_check', 'tiktok', 'dashboard']

if __name__ == "__main__":
    chosen = [a for a in sys.argv[1:] if a in STEPS] or STEPS
    for name in chosen:
        print(f"\n########## {name} ##########")
        globals()["step_" + name]()
