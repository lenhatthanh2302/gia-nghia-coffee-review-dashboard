"""Aspect-based sentiment bang tu dien (rule-based) cho review quan cafe tieng Viet.
Khia canh: SP khong gian/view, ST thai do nhan vien, SPD toc do phuc vu, DR do uong/do an,
           PR gia, HY ve sinh/co so vat chat, PK cho do xe, LC vi tri.
Cach lam: chuan hoa (teencode) -> tach menh de -> bat cue khia canh (co/khong kem cuc tinh)
-> cuc tinh menh de (tu cam xuc chung + phu dinh) -> gop theo review: chi +1 -> +1, chi -1 -> -1,
co ca hai -> 0 (lan lon), chi nhac ma khong co cam xuc -> 0.
Review viet khong dau dung bo may rieng (bo dau ca tu dien) de tranh nham (do/dơ/dở/độ).
"""
import re
import unicodedata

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
