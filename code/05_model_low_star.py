"""Buoc 4 - Khia canh nao keo review xuong 1-2 sao?
Muc tieu: tra loi "khach Gia Nghia che gi nhieu nhat va Highlands phai lam tot hon o dau".
Mo hinh:  M0 baseline (ty le nen) | M1 logistic tren co khia canh (khen/che) | M2 TF-IDF + logistic | M3 = M1 + M2.
Danh gia: StratifiedGroupKFold theo QUAN (khong de cung mot quan o ca train va test), lap 5 seed.
Output: 03_figures/F05..F07, 04_tables/T07..T09"""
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
