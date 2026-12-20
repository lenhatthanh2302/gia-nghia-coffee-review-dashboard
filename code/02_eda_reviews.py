"""Buoc 2 - EDA review (phuc vu Ch4; nhom truong co the dung lai cho Ch3).
Output: 03_figures/F01..F04, 04_tables/T02..T03"""
from pathlib import Path
import pandas as pd, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family":"Segoe UI","axes.spines.top":False,"axes.spines.right":False,"figure.dpi":150})
ROOT = Path(__file__).resolve().parents[1]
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
