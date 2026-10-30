# -*- coding: utf-8 -*-
"""清洗2/3: 清洗主表——缺失中位数填补(独立列)、地板值打标(保留)、派生列按冻结口径在原始值上重算、量纲标定。
管线顺序: 先跑 build_name_map.py，再跑本脚本，最后 验证/验7_清洗管线.py。
口径依据: 基准数字.md C 节(派生列混口径) + an6 消融(填补策略 ΔR²≤0.003、地板删失 −0.007 → 保留地板值)。"""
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

c1 = pd.read_csv(os.path.join(P, "1.csv"))
cal = pd.read_excel(os.path.join(P, "8.xlsx"), sheet_name="Calibrated chemical dataset")
mp = pd.read_csv(os.path.join(OUT, "name_map.csv"))
chem = [c for c in c1.columns if c not in ("beer", "beer_id", "tasting_category_fine")]
meta = ["beer", "beer_id", "tasting_category_fine"]
derived_r = ["kcalperc", "esters_sum", "acids_sum", "aroma_hops_sum", "sulfur_sum"]
ind = [c for c in chem if c not in derived_r]
assert len(mp) == 231 and len(ind) == 226, "先跑 build_name_map.py / 列数不对"

# ====== 1. 冻结口径: 派生列公式（与 an4 逐字一致）======
ester_cols = [c for c in ind if re.search(r"(?<!m)ethyl|acetate|octanoate|decanoate|hexanoate|propionate|butyrate|isovalerate|caprylate", c.lower()) and "sum" not in c.lower() and not re.search(r"methyl|ethanol", c.lower())]
ester_cols = [c for c in ester_cols if c1[c].max() <= 5]
sulf_cols = [c for c in ["CS2", "DES", "DMS", "H2S", "MeSH", "SO2.mg.L.", "GFS"] if c in ind]
hop_cols = [c for c in ["linalool", "geraniol", "X1.alpha.terpineol", "limonene", "terpinolene", "terpinen.4.ol", "citronellol", "nerol"] if c in ind]

def recompute_derived(df):
    d = df.copy()
    d["acids_sum"] = d["acetic_acid.g.L."].fillna(0) + d["lactic_acid.mg.L."].fillna(0)
    d["esters_sum"] = np.log10(np.power(10, d[ester_cols].fillna(-3).clip(-10, 5)).sum(axis=1) + 1e-12)
    d["sulfur_sum"] = np.log10(np.power(10, d[sulf_cols].fillna(-3).clip(-10, 5)).sum(axis=1) + 1e-12)
    d["aroma_hops_sum"] = d[hop_cols].fillna(-3).sum(axis=1)
    d["kcalperc"] = np.log10(7 * np.power(10, d["ethanol..v.v."].fillna(0).clip(-2, 3)) + 4 * np.power(10, d["GFS"].fillna(-3).clip(-10, 5)) + 1e-12)
    return d[derived_r]

CALIB_T = {"acids_sum": 0.969, "esters_sum": 0.801, "sulfur_sum": 0.739, "aroma_hops_sum": 0.764, "kcalperc": 0.581}

# ====== 2. 原始事实核对（自检，对照基准数字.md B/C 节）======
print("=== 2. 原始事实核对 ===")
miss_by_col = c1[chem].isna().sum()
assert int(miss_by_col.sum()) == 73 and int((miss_by_col > 0).sum()) == 9 and int(c1[chem].isna().any(axis=1).sum()) == 63
top4 = miss_by_col.sort_values(ascending=False).head(4).to_dict()
print("缺失 73格/9列/63行 ✓; Top4:", top4)

# ====== 3. 缺失填补（仅独立列 60 格；派生列不填，走重算）======
print("\n=== 3. 缺失填补 ===")
n_ind_miss = int(c1[ind].isna().sum().sum())
fills = []
clean_ind = c1[ind].copy()
for c in ind:
    if clean_ind[c].isna().any():
        med = float(c1[c].median())
        for i in clean_ind.index[clean_ind[c].isna()]:
            fills.append({"beer_id": int(c1.loc[i, "beer_id"]), "beer": c1.loc[i, "beer"], "col": c, "filled_value": round(med, 6)})
        clean_ind[c] = clean_ind[c].fillna(med)
assert len(fills) == n_ind_miss == 60
pd.DataFrame(fills).to_csv(os.path.join(OUT, "clean_filled_cells.csv"), index=False, encoding="utf-8-sig")
print(f"独立列缺失 {n_ind_miss} 格 → 中位数填补（记录 clean_filled_cells.csv）; 派生列缺失 13 格由公式重算消解")

# ====== 4. 地板值打标（保留原值）======
print("\n=== 4. 地板值打标 ===")
floors = {}
for c in ind:
    vc = c1[c].dropna().value_counts()
    if len(vc) and vc.iloc[0] >= 30 and c1[c].nunique() > 5:
        floors[c] = float(vc.index[0])
assert len(floors) == 71, f"地板列 {len(floors)} != 71"
mask = pd.DataFrame({"beer_id": c1["beer_id"]})
floor_rows = []
for c, f in floors.items():
    isf = (c1[c] == f).astype(int)
    mask[c] = isf.values
    floor_rows.append({"col": c, "floor_value": round(f, 6), "n_flagged": int(isf.sum()), "pct": round(float(isf.mean()), 3)})
mask.to_csv(os.path.join(OUT, "clean_floor_mask.csv"), index=False, encoding="utf-8-sig")
pd.DataFrame(floor_rows).to_csv(os.path.join(OUT, "clean_floor_cols.csv"), index=False, encoding="utf-8-sig")
print("地板列 71 ✓; 最常见地板值众数:", pd.Series([round(f, 3) for f in floors.values()]).mode().iloc[0],
      "; CS2:", floors.get("CS2"), f"({int((c1['CS2'] == floors.get('CS2')).mean()*100)}%)",
      "; X4VG:", floors.get("X4VG"), f"({int((c1['X4VG'] == floors.get('X4VG')).mean()*100)}%)")

# ====== 5. 派生列重算 ======
# 公式质量诊断: 在原始值上按 an4 口径（公式自带 fillna）对照存值 → 冻结基准 0.969/0.801/...
# 主表取值: 在填补后的独立列上重算 → 主表自洽（复算恒等）；两条线分开，不混用
print("\n=== 5. 派生列重算 ===")
rc_raw = recompute_derived(c1[ind])
calib = {}
for c in derived_r:
    ok = c1[c].notna() & rc_raw[c].notna()
    calib[c] = round(float(c1.loc[ok, c].corr(rc_raw.loc[ok, c])), 3)
    assert abs(calib[c] - CALIB_T[c]) < 0.02, f"{c} 校准 {calib[c]} 偏离基准 {CALIB_T[c]}"
print("公式诊断（原始值口径）重算 vs 存值 corr:", calib, "（全部达标）")
rc = recompute_derived(clean_ind)
shift = int((np.abs(rc["esters_sum"] - rc_raw["esters_sum"]) > 1e-12).sum())
print(f"主表口径（填补后重算）: esters_sum 受填补口径影响 {shift} 行（amyl.acetate/ethyl.isobutyrate/ethyl.nicotinate 的 NaN 由 -3 改为中位数）")

# ====== 6. 量纲标定（Calibrated 表逐列 corr 证据）======
print("\n=== 6. 量纲标定 ===")
unit_flags = []
for col, is_log, ev in [("X2.3.butanedione", False, "corr(c1,cal)≈1"), ("X.E..2.nonenal", False, "corr(c1,cal)≈1"),
                        ("DMS", True, "corr(10^c1,cal)≈1"), ("X4VG", True, "corr(10^c1,cal)≈1"),
                        ("ethanol..v.v.", True, "corr(10^c1,cal)≈1")]:
    assert col in cal.columns, f"cal 缺列 {col}"
    a = float(pd.Series(c1[col].values).corr(pd.Series(cal[col].values)))
    b = float(pd.Series(np.power(10, c1[col].clip(-2, 3)).values).corr(pd.Series(cal[col].values)))
    c_ok = (a > 0.999) if not is_log else (b > 0.999 and a < 0.9)
    unit_flags.append({"col": col, "is_log10": is_log, "corr_direct": round(a, 4), "corr_pow10": round(b, 4), "evidence": ev})
    assert c_ok, f"{col} 量纲标定不符: direct={a:.3f} pow10={b:.3f}"
pd.DataFrame(unit_flags).to_csv(os.path.join(OUT, "clean_unit_flags.csv"), index=False, encoding="utf-8-sig")
print(pd.DataFrame(unit_flags).to_string(index=False))

# ====== 7. 输出清洗主表 ======
clean = pd.concat([c1[meta], clean_ind, rc], axis=1)
assert clean.shape == (250, 234), f"主表形状 {clean.shape}"
assert int(clean[ind + derived_r].isna().sum().sum()) == 0
assert int(clean["beer_id"].nunique()) == 250
clean.to_csv(os.path.join(OUT, "clean_chemicals.csv"), index=False, encoding="utf-8-sig")

# ====== 8. 审计摘要（脚本生成）======
audit = f"""# clean_audit（build_clean_table.py 自动生成）

管线顺序: build_name_map.py → build_clean_table.py → 验证/验7_清洗管线.py
口径依据: 基准数字.md C 节（派生列混口径）；an6 消融（填补策略 ΔR²∈[−0.003,0]、地板删失 −0.007 → 保留地板值）。

## 输入
- 1.csv: 250 行 × 231 化学列（226 独立 + 5 存值派生）+ 3 元数据；beer_id 唯一 250。

## 干预清单（全部可逆可查）
1. 缺失填补: 独立列 60 格 → 列中位数（逐格记录 clean_filled_cells.csv）。派生列的 13 格缺失（aroma_hops_sum）不由填补消解，由公式重算覆盖。
   - 逐列: {top4}（Top4）；X2.3.butanedione 的 9 格 NaN 按 C 节判定为低于检出限（校准表 9 个 0 佐证）。
2. 地板值: 71 列保留原值 + 打标（clean_floor_mask.csv / clean_floor_cols.csv）。不删失——an6 实测删失口径 R² −0.007。
3. 派生列: 5 列按冻结公式重算，主表自洽（derived == formula(主表独立列)，复算 max|diff|=0）。
   - 公式质量诊断（原始值+公式自带 fillna 口径）corr: {calib}（基准 {CALIB_T}，容差 ±0.02）。
   - 主表口径与原始口径仅 esters_sum 有 {shift} 行差异（填补基准不同：NaN 由公式内 -3 改为主表中位数），已在 stdout 披露。
4. 量纲标定: clean_unit_flags.csv（DMS/X4VG/ethanol=log10；双乙酰/t2n=原值；证据=Calibrated 表逐列 corr≈1）。
5. 命名: 保留 field_name_R 列名（下游 anN 脚本约定）；跨表对照一律走 name_map.csv（含 6 条别名雷）。

## 输出
- clean_chemicals.csv: 250 × 234（3 元数据 + 226 独立 + 5 重算派生），无缺失。
- clean_filled_cells.csv / clean_floor_mask.csv / clean_floor_cols.csv / clean_unit_flags.csv / name_map.csv。

## 未做（显式声明）
- 不动 4.csv（z 空间审计属 an2）、不动 7.csv（词频辅助）。
- 不统一"低于检出限"的两种原始填法（X4VG 填地板 / 双乙酰填 NaN）——保留原貌，清洗只统一下游口径并在上表声明。
"""
with open(os.path.join(OUT, "clean_audit.md"), "w", encoding="utf-8") as f:
    f.write(audit)

# ====== 9. 自检 ======
print("\n=== 9. 自检 ===")
checks = []
def chk(name, cond, detail):
    checks.append((name, "PASS" if cond else "FAIL", detail))
chk("主表 250×234", clean.shape == (250, 234), str(clean.shape))
chk("主表无缺失", int(clean[ind + derived_r].isna().sum().sum()) == 0, str(int(clean[ind + derived_r].isna().sum().sum())))
chk("填补 60 格", len(fills) == 60, str(len(fills)))
chk("地板 71 列", len(floors) == 71, str(len(floors)))
chk("派生自洽 max|diff|=0", float(np.max(np.abs(clean[derived_r].values - recompute_derived(clean[ind]).values))) == 0.0, "0.0")
for c in derived_r:
    chk(f"{c} 校准±0.02", abs(calib[c] - CALIB_T[c]) < 0.02, f"{calib[c]} vs {CALIB_T[c]}")
chk("beer_id 唯一 250", int(clean["beer_id"].nunique()) == 250, str(int(clean["beer_id"].nunique())))
ok = True
for name, st, detail in checks:
    print(f"  [{st}] {name}: {detail}")
    ok = ok and st == "PASS"
print("ALL PASS" if ok else "HAS FAIL")
