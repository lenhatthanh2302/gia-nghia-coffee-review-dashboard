"""Buoc 3b - Ap dung tu dien ABSA (da dong bang) cho toan bo review tieng Viet co noi dung.
Output: 01_data/processed/reviews_absa.csv, 04_tables/T05_khia_canh_tong_hop.csv"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from absa_lexicon import analyse, ASPECTS, ASPECT_VI

ROOT = Path(__file__).resolve().parents[1]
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
