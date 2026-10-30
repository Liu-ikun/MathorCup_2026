# -*- coding: utf-8 -*-
"""清洗1/3: 列名映射桥 1.csv(field_name_R) ↔ 2.csv(chemical_name) ↔ 8.xlsx；
乱码修复(latin1→utf8) + 别名雷标注 + 派生列公式登记。管线顺序: build_name_map.py → build_clean_table.py → 验证/验7_清洗管线.py"""
import os, warnings
warnings.filterwarnings("ignore")
import pandas as pd

import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # Windows GBK 控制台防崩
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
P = os.path.join(_ROOT, "00_原始数据")
OUT = os.path.join(_ROOT, "07_产物")
if not os.path.isfile(os.path.join(P, "1.csv")):  # 源树回退竞赛附件
    P = r"D:\mathorcup建模比赛\2026年第七届MathorCup数学应用挑战赛—大数据竞赛初赛赛题\2026年MathorCup大数据挑战赛-赛道A初赛\附件"
    OUT = r"D:\mathorcup建模比赛\数据挖掘\产物"

c1 = pd.read_csv(os.path.join(P, "1.csv"))
c2 = pd.read_csv(os.path.join(P, "2.csv"), index_col=0)
thr = pd.read_excel(os.path.join(P, "8.xlsx"), sheet_name="Sensory thresholds")
chem = [c for c in c1.columns if c not in ("beer", "beer_id", "tasting_category_fine")]
derived_r = ["kcalperc", "esters_sum", "acids_sum", "aroma_hops_sum", "sulfur_sum"]

DERIVED = {
    "acids_sum": "log直加: acetic_acid.g.L. + lactic_acid.mg.L. (corr 0.969)",
    "aroma_hops_sum": "log直加: linalool/geraniol/X1.alpha.terpineol/limonene/terpinolene/terpinen.4.ol/citronellol/nerol (corr 0.764)",
    "esters_sum": "log10(Σ10^x): 纯酯列=regex(?<!m)ethyl|acetate|octanoate|decanoate|hexanoate|propionate|butyrate|isovalerate|caprylate, 排除 methyl/ethanol 且 max≤5 (corr 0.801)",
    "sulfur_sum": "log10(Σ10^x): CS2/DES/DMS/H2S/MeSH/SO2.mg.L./GFS (corr 0.739)",
    "kcalperc": "log10(7*10^ethanol..v.v. + 4*10^GFS) (corr 0.581)",
}
TRAPS = {
    "GFS": "sugars(葡萄糖+果糖+蔗糖)",
    "X4VG": "4-vinylguaiacol",
    "X2.3.butanedione": "Diacetyl(双乙酰)",
    "kcalperc": "Caloric value",
    "X.E..2.nonenal": "E-2-nonenal",
    "ethyl_isovalerate": "Ethyl 3-methylbutyrate",
}

def unmojibake(s):
    try:
        return s.encode("latin1").decode("utf8")
    except Exception:
        return s

# ====== 1. 构建映射（宇宙 = 1.csv 的 231 化学列）======
print("=== 1. 构建映射 ===")
thr["_cn_raw"] = thr["chemical_name"].astype(str)
thr["_cn_fix"] = thr["chemical_name"].astype(str).map(unmojibake)
r2 = {}
for _, row in thr.iterrows():
    r2.setdefault(str(row["field_name_R"]), row)
cn2r = {}
for _, row in thr.iterrows():
    cn2r.setdefault(str(row["_cn_fix"]), str(row["field_name_R"]))
    cn2r.setdefault(str(row["_cn_raw"]), str(row["field_name_R"]))

c2_cols = list(c2.columns)
c2_to_r = {c: cn2r.get(c, None) for c in c2_cols}

rows = []
for c in chem:
    t = r2.get(c)
    assert t is not None, f"1.csv 列 {c} 在 8.xlsx 无 field_name_R 记录"
    c2_name = next((k for k, v in c2_to_r.items() if v == c), None)
    rows.append({
        "field_name_R": c,
        "field_name_python": str(t["field_name_python"]),
        "chemical_name_raw": str(t["_cn_raw"]),
        "chemical_name": str(t["_cn_fix"]),
        "chemical_name_short": str(t["chemical_name_short"]),
        "in_2csv": c2_name is not None,
        "name_2csv": c2_name if c2_name is not None else "",
        "is_derived": c in derived_r,
        "derived_formula": DERIVED.get(c, ""),
        "unit": t["unit"] if pd.notna(t["unit"]) else "",
        "calibrated": t["calibrated"] if pd.notna(t["calibrated"]) else "",
        "off_flavors": t["off_flavors"] if pd.notna(t["off_flavors"]) else "",
        "threshold_mean": t["threshold_mean"] if pd.notna(t["threshold_mean"]) else "",
        "threshold_median": t["threshold_median"] if pd.notna(t["threshold_median"]) else "",
        "alias_note": TRAPS.get(c, ""),
    })
mp = pd.DataFrame(rows)
assert len(mp) == 231, f"映射行数 {len(mp)} != 231"
assert int(mp["in_2csv"].sum()) == 231, f"2.csv 对齐 {int(mp['in_2csv'].sum())}/231"
assert int(mp["is_derived"].sum()) == 5
assert all(mp.loc[mp["field_name_R"] == k, "alias_note"].iloc[0] != "" for k in TRAPS), "别名雷有遗漏"
mp.to_csv(os.path.join(OUT, "name_map.csv"), index=False, encoding="utf-8-sig")
print("映射 231 行: 1.csv↔8.xlsx 231/231, 1.csv↔2.csv 231/231（乱码修复后）")
print("派生列 5 个已登记公式；别名雷 6 条已标注")
for k in TRAPS:
    r = mp.loc[mp["field_name_R"] == k].iloc[0]
    print(f"  {k} ←→ {r['chemical_name']} | {r['alias_note']}")

# ====== 2. 自检（对照基准数字.md A/C 节）======
print("\n=== 2. 自检 ===")
checks = []
def chk(name, cond, detail):
    checks.append((name, "PASS" if cond else "FAIL", detail))
n_fix = sum(1 for c in c2_cols if c in set(thr["_cn_fix"]))
n_raw = sum(1 for c in c2_cols if c in set(thr["_cn_raw"]))
chk("2.csv raw 可匹配 212（乱码实锤）", n_raw == 212, str(n_raw))
chk("2.csv 修复后 231", n_fix == 231, str(n_fix))
chk("缺失73格", int(c1[chem].isna().sum().sum()) == 73, str(int(c1[chem].isna().sum().sum())))
chk("缺失列9", int((c1[chem].isna().sum() > 0).sum()) == 9, str(int((c1[chem].isna().sum() > 0).sum())))
chk("缺失行63", int(c1[chem].isna().any(axis=1).sum()) == 63, str(int(c1[chem].isna().any(axis=1).sum())))
chk("派生列5", len(derived_r) == 5 and all(c in c1.columns for c in derived_r), str(derived_r))
chk("别名雷6条", len(TRAPS) == 6 and all(k in set(mp["field_name_R"]) for k in TRAPS), str(list(TRAPS)))
ok = True
for name, st, detail in checks:
    print(f"  [{st}] {name}: {detail}")
    ok = ok and st == "PASS"
print("ALL PASS" if ok else "HAS FAIL")
