# 清洗参考实现（队友原版）

`build_name_map.py`（列名桥）+ `build_clean_table.py`（清洗主表），产出 `Data/processed/` 下的 5 个冻结件和 `clean_floor_mask.csv`。

## 运行

脚本的 `_ROOT = ../..`，必须放在"两层深"的目录里才能命中它自己的输入/输出目录：

```
<根>/00_原始数据/     ← 8 个附件（内容同本仓库 Data/raw/）
<根>/07_产物/         ← 输出目录，需预先建好
<根>/src/清洗/        ← 放这两个脚本
```

```bash
python build_name_map.py      # 先跑，产出 name_map.csv（231 行）
python build_clean_table.py   # 后跑，产出 4 个 csv + clean_floor_mask.csv + clean_audit.md
```


## 实测复现（2026-10-28）

按上述目录跑通，两个脚本均 `ALL PASS`；7 个产物与 `Data/processed/`、`Docs/clean_audit.md` **逐字节一致**（md5 见 `Shared_Utils/data_loader.py` 的 `FROZEN` 登记）。

## 口径要点

| 环节 | 口径 |
| --- | --- |
| 派生列 5 个 | `esters_sum` / `sulfur_sum` 用 `log10(Σ10^x)`；`acids_sum` / `aroma_hops_sum` 用 log 直加；`kcalperc` 用 `log10(7·10^ethanol + 4·10^GFS)` |
| 缺失填补 | 独立列 60 格 → 列中位数（逐格记录）；派生列 13 格由公式重算覆盖 |
| 地板列 | 列内最高频值出现 ≥30 次且 `nunique > 5` → 71 列，保留原值并打标（不删失） |
| 量纲 | 双乙酰 / t-2-nonenal 为原值；DMS / 4VG / ethanol 为 log10 |
| 别名雷 | 6 条（GFS、X4VG、X2.3.butanedione、kcalperc、X.E..2.nonenal、ethyl_isovalerate），见 `name_map.csv` 的 `alias_note` 列 |
