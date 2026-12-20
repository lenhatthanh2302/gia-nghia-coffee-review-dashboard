"""Buoc 3a - Danh gia tu dien ABSA tren 150 review gan nhan tay.
dev = vid 1-50 (dung de sua tu dien), test = vid 51-150 (khong xem loi khi sua tu dien).
Chay: py -I -X utf8 02_code/03_validate_absa.py [-v dev|test]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from absa_lexicon import analyse, ASPECTS

ROOT = Path(__file__).resolve().parents[1]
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
