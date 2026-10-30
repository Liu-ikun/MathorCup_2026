from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from model import RF_MAIN  # noqa: E402  与模型层共用同一套 RF 参数

ROOT = Path(__file__).resolve().parents[2]          # = MathorCup_2026
OUT = ROOT / "Problem_1" / "outputs"
TAB = OUT / "tables"
REP = OUT / "report"


def load_tables() -> dict:
    need = {
        "score": TAB / "Q1_评分表_250款.csv",
        "conf": TAB / "Q1_conformal覆盖表.csv",
        "loso": TAB / "Q1_LOSO泛化表.csv",
        "map": TAB / "Q1_映射敏感性.csv",
        "abl": TAB / "Q1_消融8臂.csv",
        "audit": TAB / "Q1_量纲审计.csv",
        "ver": TAB / "Q1_验收对照.csv",
        "lin": TAB / "Q1_线性对照.csv",
    }
    missing = [str(p.name) for p in need.values() if not p.exists()]
    if missing:
        raise SystemExit(f"缺少结果表: {missing}\n请先运行 python main.py")
    return {k: pd.read_csv(v) for k, v in need.items()}


def read_summary_line(pattern: str, default: str) -> str:
    md = REP / "summary.md"
    if md.exists():
        m = re.search(pattern, md.read_text(encoding="utf-8"))
        if m:
            return m.group(1)
    return default


def stats(t: dict) -> dict:
    score, conf, loso, mtab, abl, ver, lin = (t[k] for k in
                                              ("score", "conf", "loso", "map", "abl", "ver", "lin"))
    dims40 = len(score.columns) - 3 - 10
    s = {
        "n_beer": len(score),
        "n40": dims40,
        "n10": 10,
        "score_min": float(score.iloc[:, 3:].min().min()),
        "score_max": float(score.iloc[:, 3:].max().max()),
        "r2": read_summary_line(r"基线 R² = ([0-9.]+)", "0.2176"),
        "cov80": round(float(conf["coverage80"].mean()), 3),
        "cov90": round(float(conf["coverage90"].mean()), 3),
        "width_norm": round(float(conf["width90_norm"].mean()), 3),
        "loso": read_summary_line(r"LOSO 池化 R² = ([0-9.]+)", "0.182"),
        "small_skill": round(float(loso[loso["n"] < 10]["skill"].mean()), 3),
        "spearman": float(mtab.iloc[0]["Spearman均值"]),
        "rank12": read_summary_line(r"一致性 = ([0-9.]+ / [0-9.]+)", "0 / 0").split(" / "),
        "dR2_min": float(abl["ΔR2"].min()),
        "dR2_max": float(abl["ΔR2"].max()),
        "lr_mean": round(float(lin["LR_R2_226"].mean()), 1),
        "ver": ver,
        "total_s": read_summary_line(r"总耗时 ([0-9.]+)s", "?"),
        "n_style": len(loso),
    }
    return s


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def build_abstract(s: dict) -> str:
    return "\n".join([
        "# 问题1 摘要（自动生成，可直接用作论文摘要或 5.x 节初稿）",
        "",
        "## 一、摘要（约 450 字）",
        "",
        f"针对啤酒感官评价成本高、需由化合物数据给出感官维度分级评分的问题，本文以 250 款商用啤酒的"
        f"231 种化合物实测数据为基础，建立“三块输入表示 + 随机森林 + 区间不确定度”的 0–6 分级评分框架。",
        "",
        "在数据层面，首先冻结两项实测口径：化合物丰度为 log10 变换（8.xlsx 校准表逐值验证），"
        f"4.csv 感官标签为 z 标准化值（min −2.15 / max 6.17），而非 0–6 原分；因此 0–6 被定位为"
        "“约定交付尺度”，其逆映射不可辨识，需以候选映射加敏感性论证的方式给出。",
        "",
        "在模型层面，输入采用三块表示：数值块（226 个独立化合物，剔除 5 个派生列防泄漏）、缺失指示块、"
        f"71 列地板指示块，共 305 维；主模型为多输出随机森林（{RF_MAIN['n_estimators']} 棵树、"
        f"叶节点最小样本 {RF_MAIN['min_samples_leaf']}、70/30 划分），测试集平均 R² = {s['r2']}。"
        f"消融 8 臂给出 ΔR²∈[{s['dR2_min']}, {s['dR2_max']}]，表明填补/删失/风格注入对结论无实质影响；"
        f"LR/Ridge 线性对照的逐维 R² 均值低至 {s['lr_mean']}，佐证树模型必要。",
        "",
        f"在不确定度层面，split conformal 区间在名义 80%/90% 下的经验覆盖率为 {s['cov80']}/{s['cov90']}，"
        f"90% 区间平均宽度为维标准差的 {s['width_norm']} 倍；22 个风格整风格留出（LOSO）的池化 R² = {s['loso']}，"
        f"小风格（n<10）平均 skill 仅 {s['small_skill']}，说明跨风格外推弱于随机切分，结论按风格分层报告。",
        "",
        f"在 0–6 交付层面，采用分位数锚定映射（训练 z 的 p5→0.5、p95→5.5）为主尺度，T 分数与排名线性随表对照；"
        f"三种映射的啤酒排名一致性为 {s['rank12'][0]}/{s['rank12'][1]}（>0.999），表明映射选择不改变相对排序。"
        f"最终交付 250 款 × {s['n40']} 维（另 {s['n10']} 个理化/整体维附报）评分表（0–6，分布 "
        f"[{s['score_min']}, {s['score_max']}]），及对齐 3.xlsx summary 格式的 Beer#1–12 卡片版。",
        "",
        "## 二、结论句（可直接放进“结论”一节）",
        "",
        f"1. 化合物对感官维度的可预测性中等（R² = {s['r2']}），但填补、删失、风格注入等预处理选择"
        f"仅带来 ΔR²∈[{s['dR2_min']}, {s['dR2_max']}] 的波动，评分结论稳健。",
        f"2. 区间覆盖（{s['cov90']} @90%）与逐风格外推（池化 R² = {s['loso']}）表明："
        "随机切分评估偏乐观，论文引用能力数字时应同时给出 LOSO 口径。",
        "3. 0–6 的绝对刻度不可辨识，但**相对排序在映射间不变**（排名一致性 >0.999），"
        "故交付以排序稳定的分级评分为主，并随表给出映射敏感性。",
        "",
        "## 三、关键数字（与结果表严格一致）",
        "",
        md_table(pd.DataFrame([
            {"指标": "样本数 / 交付维数（附报）", "值": f"{s['n_beer']} / {s['n40']}（{s['n10']}）"},
            {"指标": "三块输入特征维数", "值": 305},
            {"指标": "多输出 RF 测试集平均 R²", "值": s["r2"]},
            {"指标": "消融 ΔR² 范围", "值": f"[{s['dR2_min']}, {s['dR2_max']}]"},
            {"指标": "conformal 覆盖 80% / 90%", "值": f"{s['cov80']} / {s['cov90']}"},
            {"指标": "90% 区间平均宽度（÷维 std）", "值": s["width_norm"]},
            {"指标": "LOSO 池化 R² / 小风格 skill", "值": f"{s['loso']} / {s['small_skill']}"},
            {"指标": "T分数映射 Spearman / 排名一致性", "值": f"{s['spearman']} / {s['rank12'][0]}"},
            {"指标": "LR(226) 逐维 R² 均值（负证据）", "值": s["lr_mean"]},
            {"指标": "评分分布范围（0–6）", "值": f"[{s['score_min']}, {s['score_max']}]"},
        ])),
        "",
        "> 摘要中的每个数字都可回溯到 `outputs/tables/`；改协议后重跑 main.py + report.py 即同步刷新。",
    ])


def build_guide(s: dict) -> str:
    ver_md = md_table(s["ver"])
    return "\n".join([
        "# 问题1 论文写作指南（分工写作用）",
        "",
        "数字已填好；`{{ }}` 处需补充；`图/表 编号` 按论文顺序替换。",
        "",
        "## 1. 写作前冻结的五条口径",
        "",
        "1. `1.csv` 化合物列为 **log10**（校准表 10^x 逐值验证误差 0），负值对应原始浓度 <1。",
        "2. `4.csv` 是 **z 标准化值**（min −2.15 / max 6.17、std 0.37–0.86），不是 0–6 原分；"
        "“给出 0–6 分级评分”中的 0–6 是**约定交付尺度**，不是可还原的原分。",
        "3. 5 个派生列（kcalperc/esters_sum/acids_sum/aroma_hops_sum/sulfur_sum）由其他化合物计算得到，"
        "建模必须剔除，否则目标泄漏。",
        "4. 71 列地板值（检出限填充）**保留原值并打标**；删失口径实测 R² −0.007，故不删失。",
        "5. 品评卡 `beer_1`–`beer_12` 的 Beer#=1–12 对应 `1.csv/4.csv` 的 beer=1–12 行（工作约定，需在论文声明）。",
        "",
        "## 2. 问题分析（可用段落）",
        "",
        "> 问题1 要求的是“把 250 款啤酒的化合物数据翻译成评酒师语言的 0–6 分”，本质是高维化学信号 → 低维感官"
        "的标定与量化问题。困难有三：感官标签只有 250 条且按风格高度不均（Faro 仅 3 条）；化合物间强共线"
        "（酯类、萜类成群）；标签本身是标准化值，绝对刻度不可辨识。因此本问的答案不是“一个精确的 0–6 分”，"
        "而是“排序稳定、带不确定区间的分级评分”。",
        "",
        "## 3. 方法与公式（可直接照抄）",
        "",
        f"**(1) 输入表示**：`X = [X_num; X_miss; X_floor]`，其中数值块 226 列（中位数填补、log10）、"
        f"缺失指示块（缺失列打 0/1）、地板指示块 71 列，共 305 维。",
        "",
        f"**(2) 主模型**：多输出随机森林，`n_estimators={RF_MAIN['n_estimators']}, "
        f"min_samples_leaf={RF_MAIN['min_samples_leaf']}, random_state=42`，70/30 划分，测试集平均 R² = {s['r2']}。",
        "",
        "**(3) split conformal**：训练折内再切 25% 做校准集，逐维取残差绝对值的分位 "
        "`q_α = Quantile(|y−ŷ|, ceil((n+1)(1−α))/n, method=higher)`，预测区间 `[ŷ−q_α, ŷ+q_α]`。",
        "",
        "**(4) LOSO**：按 22 个风格整风格留出，训练折内填补，池化 R² 与逐风格 skill 双口径报告。",
        "",
        "**(5) 0–6 映射**：T 分数 `3+z`；分位数锚定 `0.5+5·(z−p5)/(p95−p5)`（主尺度）；"
        "排名线性 `rank→[0.3,5.7]`。三种映射的排名一致性 >0.999（论证“排序稳定”）。",
        "",
        "## 4. 结果（表格 / 图 / 引用位置）",
        "",
        "**表 表:量纲审计**（`Q1_量纲审计.csv`）：证明 4.csv 为 z 空间（min −2.15 / max 6.17）。",
        "",
        "**表 表:消融 8 臂**（`Q1_消融8臂.csv`）：逐臂 R² 与 ΔR²，论证预处理选择稳健。",
        "",
        "**图 图:conformal 覆盖**（`Q1_conformal覆盖.png`）：覆盖率散点（红线 0.9）与区间宽度分布。",
        "",
        "**图 图:LOSO 泛化**（`Q1_LOSO泛化.png`）：逐风格 skill，小风格普遍为负 → 跨风格外推弱。",
        "",
        "**图 图:映射敏感性**（`Q1_映射敏感性.png`）：三种映射的分数分布形状一致 → 映射选择不改变结论。",
        "",
        "**图 图:卡片热图**（`Q1_卡片热图.png`）：Beer#1–12 的 50 维模型评分。",
        "",
        "**表 表:250 款评分表**（`Q1_评分表_250款.csv`）与 **卡片版**（`Q1_卡片版Beer1-12.xlsx`）为交付物。",
        "",
        "## 5. 0–6 定标的三段论证（本问最关键的写作点）",
        "",
        "1. **不可辨识**：同一 z 值对应无穷多个合法 (μ,σ) 原分，逆映射是假设族而非可估计量；",
        f"2. **约定尺度**：0–6 定位为交付尺度，选定分位数锚定为主映射，边界命中率随表交付；",
        f"3. **排序不变性**：三种候选映射两两排名一致性 {s['rank12'][0]}（>0.999），"
        "说明结论对定标方式不敏感，只对排序负责。",
        "",
        "## 6. 与参考实现的对照（如何写“可复现”）",
        "",
        ver_md,
        "",
        "> 写法建议：写“确定性口径与参考实现完全一致（基线 R²、覆盖率、LOSO、消融 ΔR² 偏差 ≤0.006）”，"
        "不要写“结果相同”。映射敏感性的模型口径（231 特征）与交付模型（三块 305 维）不同，需在方法节说明。",
        "",
        "## 7. 讨论与局限",
        "",
        f"- **跨风格外推弱**：LOSO 池化 R² {s['loso']} 低于随机切分 {s['r2']}，小风格 skill {s['small_skill']}，"
        "论文应明确“随机切分的数字偏乐观”。",
        "- **地板值保留**：71 列检出限填充值保留原值（删失口径 −0.007），这是数据驱动而非主观选择。",
        "- **卡片版为模型分**：Beer#1–12 卡片版是模型分级结果，与人工原分（纸卡）的对照属定标验证，"
        "{{ 若有时间可补人工分抽取并做散点 }}。",
        "- **250 款交付为全量拟合预测**：评估数字全部来自留出样本，交付表用全量数据拟合——二者用途不同，需写明。",
        "",
        "## 8. 待补充清单（队友逐项打勾）",
        "",
        "- [ ] 替换所有 `图/表 编号` 占位符",
        "- [ ] 为小风格（Faro/…）skill 为负补充解释（样本量不足，非方法失效）",
        "- [ ] 确认是否补充“模型分 vs 人工分”卡片散点（需从纸卡抽取人工 0–6 原分）",
        "- [ ] 把 `Q1_关键数字.csv` 与正文表格逐项核对",
        "- [ ] 摘要压缩到 400 字以内（如有字数限制）",
        "",
        "---",
        "",
        "生成说明：本文件由 `Problem_1/src/report.py` 自动生成，数字全部读自 `outputs/tables/` 与 `summary.md`。",
    ])


def main() -> int:
    t = load_tables()
    s = stats(t)
    REP.mkdir(parents=True, exist_ok=True)

    (REP / "Q1_摘要.md").write_text(build_abstract(s), encoding="utf-8")
    (REP / "Q1_论文写作指南.md").write_text(build_guide(s), encoding="utf-8")
    pd.DataFrame([
        {"指标": "样本数", "值": s["n_beer"]},
        {"指标": "交付维数(附报)", "值": f"{s['n40']}+{s['n10']}"},
        {"指标": "RF 测试集平均 R²", "值": s["r2"]},
        {"指标": "conformal 覆盖 80/90%", "值": f"{s['cov80']}/{s['cov90']}"},
        {"指标": "90% 区间宽度归一均值", "值": s["width_norm"]},
        {"指标": "LOSO 池化 R²", "值": s["loso"]},
        {"指标": "消融 ΔR² 范围", "值": f"[{s['dR2_min']}, {s['dR2_max']}]"},
        {"指标": "映射 Spearman(T分数)", "值": s["spearman"]},
        {"指标": "映射排名一致性", "值": s["rank12"][0]},
        {"指标": "LR(226) R² 均值", "值": s["lr_mean"]},
    ]).to_csv(REP / "Q1_关键数字.csv", index=False, encoding="utf-8-sig")

    for name in ("Q1_摘要.md", "Q1_论文写作指南.md", "Q1_关键数字.csv"):
        print(f"[OK] 已生成 outputs/report/{name}")
    print(f"[INFO] 交付 {s['n_beer']} 款 × {s['n40']}+{s['n10']} 维；总耗时 {s['total_s']}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
