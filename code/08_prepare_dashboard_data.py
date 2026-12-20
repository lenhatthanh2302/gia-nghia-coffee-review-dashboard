"""Buoc 6a - Gom du lieu GON cho dashboard (khong de reviewId, owner_reply, address).
Output: 06_dashboard/data/*.csv"""
from pathlib import Path
import shutil
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "06_dashboard/data"
OUT.mkdir(parents=True, exist_ok=True)
r = pd.read_csv(ROOT / "01_data/processed/reviews_absa.csv")
keep = ["place", "brand_group", "rating", "year", "text", "n_words", "low_star"] + [c for c in r.columns if c.startswith("a_")]
r[keep].to_csv(OUT / "reviews.csv", index=False, encoding="utf-8-sig")
for f in ["T01_lam_sach_tom_tat", "T05_khia_canh_tong_hop", "T06_danh_gia_tu_dien_test", "T08_odds_ratio",
          "T09_so_sanh_mo_hinh", "T11_do_ben_OR", "T13_tiktok_loc_nhieu", "T14_tiktok_chu_de_HC"]:
    shutil.copy(ROOT / f"04_tables/{f}.csv", OUT / f"{f}.csv")
print("ok", len(r), "review;", sorted(p.name for p in OUT.iterdir()))
