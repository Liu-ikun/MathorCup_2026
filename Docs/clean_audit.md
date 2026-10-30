# clean_audit（build_clean_table.py 自动生成）

管线顺序: build_name_map.py → build_clean_table.py → 验证/验7_清洗管线.py
口径依据: 基准数字.md C 节（派生列混口径）；an6 消融（填补策略 ΔR²∈[−0.003,0]、地板删失 −0.007 → 保留地板值）。

## 输入
- 1.csv: 250 行 × 231 化学列（226 独立 + 5 存值派生）+ 3 元数据；beer_id 唯一 250。

## 干预清单（全部可逆可查）
1. 缺失填补: 独立列 60 格 → 列中位数（逐格记录 clean_filled_cells.csv）。派生列的 13 格缺失（aroma_hops_sum）不由填补消解，由公式重算覆盖。
   - 逐列: {'amyl.acetate': 27, 'aroma_hops_sum': 13, 'methylpyrazine': 12, 'X2.3.butanedione': 9}（Top4）；X2.3.butanedione 的 9 格 NaN 按 C 节判定为低于检出限（校准表 9 个 0 佐证）。
2. 地板值: 71 列保留原值 + 打标（clean_floor_mask.csv / clean_floor_cols.csv）。不删失——an6 实测删失口径 R² −0.007。
3. 派生列: 5 列按冻结公式重算，主表自洽（derived == formula(主表独立列)，复算 max|diff|=0）。
   - 公式质量诊断（原始值+公式自带 fillna 口径）corr: {'kcalperc': 0.581, 'esters_sum': 0.801, 'acids_sum': 0.969, 'aroma_hops_sum': 0.764, 'sulfur_sum': 0.739}（基准 {'acids_sum': 0.969, 'esters_sum': 0.801, 'sulfur_sum': 0.739, 'aroma_hops_sum': 0.764, 'kcalperc': 0.581}，容差 ±0.02）。
   - 主表口径与原始口径仅 esters_sum 有 29 行差异（填补基准不同：NaN 由公式内 -3 改为主表中位数），已在 stdout 披露。
4. 量纲标定: clean_unit_flags.csv（DMS/X4VG/ethanol=log10；双乙酰/t2n=原值；证据=Calibrated 表逐列 corr≈1）。
5. 命名: 保留 field_name_R 列名（下游 anN 脚本约定）；跨表对照一律走 name_map.csv（含 6 条别名雷）。

## 输出
- clean_chemicals.csv: 250 × 234（3 元数据 + 226 独立 + 5 重算派生），无缺失。
- clean_filled_cells.csv / clean_floor_mask.csv / clean_floor_cols.csv / clean_unit_flags.csv / name_map.csv。

## 未做（显式声明）
- 不动 4.csv（z 空间审计属 an2）、不动 7.csv（词频辅助）。
- 不统一"低于检出限"的两种原始填法（X4VG 填地板 / 双乙酰填 NaN）——保留原貌，清洗只统一下游口径并在上表声明。
