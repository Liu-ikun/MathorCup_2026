# 2026 MathorCup 大数据竞赛 赛道 A：啤酒化合物分析与风味预测

啤酒风味由酵母代谢产物（酯类、高级醇）、酒花萜类、麦芽来源化合物与非酿酒酵母/细菌污染共同决定。
本题给出 226 种商用啤酒的化学测量（250 个样品 × 231 种化合物）与人工感官评分，
要求在**真实缺失、真实噪声**的数据上完成化合物—风味建模。

## 赛题三问

| 问题 | 任务 | 关键难点 |
| --- | --- | --- |
| 问题1 | 以 `1.csv` 化合物数据为基础，给出 `3.xlsx` 中 Aroma / Flavour 两套约 40 个感官维度的 0–6 分级评分 | 化合物侧存在真实缺失与地板值；感官标签只有 250 条且分布不均 |
| 问题2 | 用 `2.csv` 构建化合物共表达图，结合 `1.csv` 特征给出每个感官维度的 Top-3 关键化合物，并论证稳定性与化学合理性 | 231×231 相关矩阵的网络口径；Top-3 需可解释、可复现 |
| 问题3 | 以 `tasting_category_fine` 为风格标签学习条件生成模型，生成合理化合物谱与感官画像，并做跨风格迁移（如 Pils/Lager → Tripel），保持缺陷化合物不恶化 | 小样本生成；DMS/Diacetyl/4VG/trans-2-nonenal/Stale hops 等缺陷项不能被放大 |

## 数据说明（实测口径）

| 文件 | 内容 | 实测规模 |
| --- | --- | --- |
| `1.csv` | 样品 × 化合物丰度 | 250 行 × 234 列（`beer`、`beer_id`、`tasting_category_fine` + 231 化合物，**log10 变换**） |
| `2.csv` | 化合物间相关矩阵 | 231 × 231，**Spearman** |
| `3.xlsx` | 品评卡（人工感官评分卡） | 13 个 sheet：`beer_1`–`beer_12` + `summary`，原始 0–6 离散分 |
| `4.csv` | 感官分析结果 | 250 行 × 53 列（3 列标识 + 50 感官维度，已标准化/中心化） |
| `5.csv` | 感官参数间相关矩阵 | 50 × 50，Spearman |
| `6.csv` | 化学 × 感官交叉相关 | 46 × 50（行=化学/理化指标，列=感官属性） |
| `7.csv` | 论坛评论感官描述符 | 250 行 × 189 列（3 列标识 + 186 描述符，标准化，含 NA） |
| `8.xlsx` | 综合参考数据 | 7 个 sheet：Sensory thresholds / Sensory names / GBM importance MDI / GBM SHAP Values / Calibrated chemical dataset / Beer Prices / Sheet2 |

口径要点：

- `1.csv` 化合物列是 **log10** 变换后的值，负值对应原始浓度 < 1；理化参数（ethanol、color、bitterness、pH、CO₂）为原始量纲。
- `2.csv` 经与 `1.csv` 重算逐对核对为 **Spearman** 矩阵（与 Pearson 差异显著），赛题 PDF 中"皮尔逊"为勘误。
- `4.csv`、`7.csv` 不是原始 0–6 分，而是标准化后的连续值，含负值与 NA。
- 品评卡 `beer_1`–`beer_12` 的 `Beer#` 与 `1.csv` 的 `beer=1`–`12` 行对应（工作约定，需在论文中声明）。

## 目录

```
MathorCup_2026/
├── Data/                    赛题附件（表格 1–8，只读，勿改）
├── Problem_1/               问题1：缺失条件下的感官评分分级
├── Problem_2/               问题2：共表达网络 + 全维 Top-3 归因
├── Problem_3/               问题3：风格条件生成与跨风格迁移
├── Sensitivity_Analysis/    灵敏度与稳健性分析
├── Shared_Utils/            公共数据加载与预处理
└── Docs/                    论文、文献与过程笔记
```

每个题目目录统一为：

```
Problem_X/
├── src/            main.py（主流程）/ model.py（模型）/ algorithm.py（算法）
└── outputs/        tables/（结果表）figures/（插图）report/（摘要）
```

## 环境与运行

```powershell
pip install pandas numpy scikit-learn matplotlib openpyxl scipy
python Problem_1/src/main.py
```

各题路径均相对脚本自身解析（`Path(__file__).resolve()`），可从任意目录启动，也可整体搬迁。

## 协作约定

- 本仓库为**私有**仓库，加入方式：Settings → Collaborators 邀请 GitHub 账号。
- 提交前先 `git pull`；只提交 `src/`、`outputs/`、`Docs/` 与自己产出的结果表，原始附件不改。
- 中间产物（`Data/processed/`、`outputs/cache/`）已在 `.gitignore` 中排除，不入库。
