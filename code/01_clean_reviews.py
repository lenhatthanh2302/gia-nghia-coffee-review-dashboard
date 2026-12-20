"""Buoc 1 - Lam sach review Google Maps (Gia Nghia).
Input : 01_data/raw/gmaps_reviews_raw.xlsx
Output: 01_data/processed/reviews_clean.csv, 04_tables/T01_lam_sach_tom_tat.csv
"""
import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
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
