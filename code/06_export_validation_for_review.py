"""Xuat 150 review da gan nhan + du doan tu dien ra Excel de Thanh kiem tra tay."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from absa_lexicon import analyse, ASPECTS
ROOT = Path(__file__).resolve().parents[1]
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
