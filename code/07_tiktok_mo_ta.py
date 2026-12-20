"""Buoc 5 - TikTok: phan tich MO TA (khong phai mo hinh du doan).
Cau hoi: trong 160 video cao duoc bang 8 tu khoa "Highlands + Gia Nghia/Dak Nong", bao nhieu video that su noi ve
Highlands Coffee, bao nhieu noi ve khu vuc Gia Nghia, va chu de/luot xem khac nhau the nao?
Phan loai bang quy tac tu khoa (xem RULES), sau do in danh sach de kiem tra tay.
Output: 04_tables/T13..T14, 03_figures/F08..F09, 01_data/processed/tiktok_classified.csv
Chay: py -I -X utf8 02_code/07_tiktok_mo_ta.py [-v]   (-v: in tung video de kiem tra)"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"font.family": "Segoe UI", "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})
ROOT = Path(__file__).resolve().parents[1]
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
