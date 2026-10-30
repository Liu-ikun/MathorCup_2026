# -*- coding: utf-8 -*-
"""验7: 清洗管线独立复检——不复用清洗脚本的中间结果，从附件原始数据独立复算，核对 产物/ 清洗输出。
通过后才允许论文引用 clean_chemicals.csv。"""
import os, re, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows GBK 控制台防崩
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
P = os.path.join(_ROOT, "00_原始数据")
OUT = os.path.join(_ROOT, "07_产物")
if not os.path.isfile(os.path.join(P, "1.csv")):  # 源树回退竞赛附件
    P = r"D:\mathorcup建模比赛\2026年第七届MathorCup数学应用挑战赛—大数据竞赛初赛赛题\2026年MathorCup大数据挑战赛-赛道A初赛\附件"
    OUT = r"D:\mathorcup建模比赛\数据挖掘\产物"

# ====== 0. 独立加载（原始 + 待检产物）======
c1 = pd.read_csv(os.path.join(P, "1.csv"))
c2 = pd.read_csv(os.path.join(P, "2.csv"), index_col=0)
cal = pd.read_excel(os.path.join(P, "8.xlsx"), sheet_name="Calibrated chemical dataset")
thr = pd.read_excel(os.path.join(P, "8.xlsx"), sheet_name="Sensory thresholds")
clean = pd.read_csv(os.path.join(OUT, "clean_chemicals.csv"))
mp = pd.read_csv(os.path.join(OUT, "name_map.csv"))
fills = pd.read_csv(os.path.join(OUT, "clean_filled_cells.csv"))
fmask = pd.read_csv(os.path.join(OUT, "clean_floor_mask.csv"))
fcols = pd.read_csv(os.path.join(OUT, "clean_floor_cols.csv"))
uflags = pd.read_csv(os.path.join(OUT, "clean_unit_flags.csv"))
chem = [c for c in c1.columns if c not in ("beer", "beer_id", "tasting_category_fine")]
meta = ["beer", "beer_id", "tasting_category_fine"]
derived_r = ["kcalperc", "esters_sum", "acids_sum", "aroma_hops_sum", "sulfur_sum"]
ind = [c for c in chem if c not in derived_r]

checks = []
def chk(name, cond, detail):
    checks.append((name, "PASS" if cond else "FAIL", detail))

# ====== 1. 原始事实（独立复算）======
print("=== 1. 原始事实 ===")
m = c1[chem].isna().sum()
chk("原始缺失 73格", int(m.sum()) == 73, str(int(m.sum())))
chk("原始缺失 9列", int((m > 0).sum()) == 9, str(int((m > 0).sum())))
chk("原始缺失 63行", int(c1[chem].isna().any(axis=1).sum()) == 63, str(int(c1[chem].isna().any(axis=1).sum())))
chk("beer_id 唯一 250", int(c1["beer_id"].nunique()) == 250, str(int(c1["beer_id"].nunique())))

# ====== 2. name_map 独立重建对照 ======
print("=== 2. name_map 复检 ===")
def unmojibake(s):
    try:
        return s.encode("latin1").decode("utf8")
    except Exception:
        return s
fix = thr["chemical_name"].astype(str).map(unmojibake)
cn2r = {}
for r_, cn in zip(thr["field_name_R"].astype(str), fix):
    cn2r.setdefault(cn, r_)
n_c2 = sum(1 for c in c2.columns if cn2r.get(c) in set(chem))
chk("2.csv→1.csv 独立映射 231", n_c2 == 231, str(n_c2))
chk("name_map 231 行", len(mp) == 231, str(len(mp)))
chk("name_map 全覆盖 1.csv", set(mp["field_name_R"]) == set(chem), f"{len(set(mp['field_name_R']) & set(chem))}/231")
chk("派生登记 5", int(mp["is_derived"].sum()) == 5, str(int(mp["is_derived"].sum())))
chk("别名雷非空 6", int((mp["alias_note"].fillna("") != "").sum()) == 6, str(int((mp["alias_note"].fillna("") != "").sum())))

# ====== 3. 主表完整性（原始值未被改动）======
print("=== 3. 主表完整性 ===")
chk("主表 250×234", clean.shape == (250, 234), str(clean.shape))
chk("主表无缺失", int(clean[chem].isna().sum().sum()) == 0, str(int(clean[chem].isna().sum().sum())))
cm = c1.set_index("beer_id")[ind]
cl = clean.set_index("beer_id")[ind]
cm, cl = cm.loc[cl.index], cl  # 对齐
diffs = []
for c in ind:
    mask = cm[c].notna()
    if mask.any():
        diffs.append(float(np.max(np.abs(cm.loc[mask, c].values - cl.loc[mask, c].values))))
max_diff = max(diffs)
chk("未缺失原值零改动 max|diff|=0", max_diff == 0.0, str(max_diff))
# 填补格 = 独立复算的列中位数
n_fill_ok = 0
for _, r in fills.iterrows():
    med = float(c1[r["col"]].median())
    got = float(clean.loc[clean["beer_id"] == r["beer_id"], r["col"]].iloc[0])
    if abs(got - med) < 1e-9 and abs(got - r["filled_value"]) < 1e-4:
        n_fill_ok += 1
chk("填补格=列中位数", n_fill_ok == len(fills) == 60, f"{n_fill_ok}/{len(fills)}")

# ====== 4. 派生列独立复算 ======
print("=== 4. 派生列复算 ===")
ester_cols = [c for c in ind if re.search(r"(?<!m)ethyl|acetate|octanoate|decanoate|hexanoate|propionate|butyrate|isovalerate|caprylate", c.lower()) and "sum" not in c.lower() and not re.search(r"methyl|ethanol", c.lower())]
ester_cols = [c for c in ester_cols if c1[c].max() <= 5]
sulf_cols = [c for c in ["CS2", "DES", "DMS", "H2S", "MeSH", "SO2.mg.L.", "GFS"] if c in ind]
hop_cols = [c for c in ["linalool", "geraniol", "X1.alpha.terpineol", "limonene", "terpinolene", "terpinen.4.ol", "citronellol", "nerol"] if c in ind]

def recompute(df):
    d = df.copy()
    out = pd.DataFrame(index=d.index)
    out["acids_sum"] = d["acetic_acid.g.L."].fillna(0) + d["lactic_acid.mg.L."].fillna(0)
    out["esters_sum"] = np.log10(np.power(10, d[ester_cols].fillna(-3).clip(-10, 5)).sum(axis=1) + 1e-12)
    out["sulfur_sum"] = np.log10(np.power(10, d[sulf_cols].fillna(-3).clip(-10, 5)).sum(axis=1) + 1e-12)
    out["aroma_hops_sum"] = d[hop_cols].fillna(-3).sum(axis=1)
    out["kcalperc"] = np.log10(7 * np.power(10, d["ethanol..v.v."].fillna(0).clip(-2, 3)) + 4 * np.power(10, d["GFS"].fillna(-3).clip(-10, 5)) + 1e-12)
    return out

rc = recompute(clean.set_index("beer_id")[ind])
cons = float(np.max(np.abs(rc[derived_r].values - clean.set_index("beer_id")[derived_r].values)))
chk("主表派生自洽 max|diff|<1e-9", cons < 1e-9, str(cons))
CALIB_T = {"acids_sum": 0.969, "esters_sum": 0.801, "sulfur_sum": 0.739, "aroma_hops_sum": 0.764, "kcalperc": 0.581}
rc_raw = recompute(c1[ind])
for c in derived_r:
    ok = c1[c].notna() & rc_raw[c].notna()
    r_ = float(c1.loc[ok, c].corr(rc_raw.loc[ok, c]))
    chk(f"{c} 诊断corr vs 基准±0.02", abs(round(r_, 3) - CALIB_T[c]) < 0.02, f"{round(r_, 3)} vs {CALIB_T[c]}")

# ====== 5. 地板值独立复算 ======
print("=== 5. 地板值复检 ===")
fl = {}
for c in ind:
    vc = c1[c].dropna().value_counts()
    if len(vc) and vc.iloc[0] >= 30 and c1[c].nunique() > 5:
        fl[c] = float(vc.index[0])
chk("地板列 71（独立复算）", len(fl) == 71, str(len(fl)))
chk("floor_cols 一致", set(fcols["col"]) == set(fl), f"{len(set(fcols['col']) & set(fl))}/71")
n_mismatch = 0
for _, r in fcols.iterrows():
    exp = int((c1[r["col"]] == fl[r["col"]]).sum())
    if exp != int(r["n_flagged"]):
        n_mismatch += 1
chk("地板打标数一致", n_mismatch == 0, f"mismatch {n_mismatch}")
chk("floor_mask 行数 250", len(fmask) == 250, str(len(fmask)))

# ====== 6. 量纲标定独立复算 ======
print("=== 6. 量纲复检 ===")
n_uok = 0
for _, r in uflags.iterrows():
    a = float(pd.Series(c1[r["col"]].values).corr(pd.Series(cal[r["col"]].values)))
    b = float(pd.Series(np.power(10, c1[r["col"]].clip(-2, 3)).values).corr(pd.Series(cal[r["col"]].values)))
    ok = (a > 0.999) if not r["is_log10"] else (b > 0.999)
    if ok and abs(a - r["corr_direct"]) < 0.001 and abs(b - r["corr_pow10"]) < 0.001:
        n_uok += 1
chk("量纲 5 列独立复算一致", n_uok == len(uflags) == 5, f"{n_uok}/{len(uflags)}")

# ====== 结论 ======
print("\n=== 结论 ===")
ok = True
for name, st, detail in checks:
    print(f"  [{st}] {name}: {detail}")
    ok = ok and st == "PASS"
print("ALL PASS" if ok else "HAS FAIL")
