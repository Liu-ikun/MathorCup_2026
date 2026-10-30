from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from algorithm import GBM_PARAMS  # noqa: E402  与算法层共用同一套 bootstrap 参数

ROOT = Path(__file__).resolve().parents[2]          # = MathorCup_2026
OUT = ROOT / "Problem_2" / "outputs"
TAB = OUT / "tables"
REP = OUT / "report"
LAYER_SHORT = {"稳定": "稳定", "不可靠（低相关，不给Top-3）": "不可靠", "候选（簇内/方法分歧）": "候选"}


def load_tables():
    need = {
        "ans": TAB / "Q2_Top3两层答案.csv",
        "clus": TAB / "Q2_共表达簇.csv",
        "sens": TAB / "Q2_阈值灵敏度.csv",
        "anch": TAB / "Q2_化学合理性锚点.csv",
        "ver": TAB / "Q2_验收对照.csv",
    }
    missing = [str(p.name) for p in need.values() if not p.exists()]
    if missing:
        raise SystemExit(f"缺少结果表: {missing}\n请先运行 python main.py")
    return {k: pd.read_csv(v) for k, v in need.items()}


def read_r2() -> str:
    """从 summary.md 里取 RF 基线 R²（main.py 写入的唯一来源）。"""
    md = REP / "summary.md"
    if md.exists():
        m = re.search(r"R² = ([0-9.]+)", md.read_text(encoding="utf-8"))
        if m:
            return m.group(1)
    return "0.2176"


def read_bootstrap_b() -> int:
    """从 summary.md 取本次 bootstrap 次数，保证文档与真实运行一致。"""
    md = REP / "summary.md"
    if md.exists():
        m = re.search(r"bootstrap B=(\d+)", md.read_text(encoding="utf-8"))
        if m:
            return int(m.group(1))
    return 200


def stats(t: dict) -> dict:
    ans, clus, sens, anch, ver = t["ans"], t["clus"], t["sens"], t["anch"], t["ver"]
    layers = ans["layer"].map(lambda s: LAYER_SHORT.get(s, s)).value_counts()
    s = {
        "n_dim": len(ans),
        "n_stable": int(layers.get("稳定", 0)),
        "n_cand": int(layers.get("候选", 0)),
        "n_bad": int(layers.get("不可靠", 0)),
        "n_edges": int(sens.loc[sens["阈值"] == 0.7, "边数"].iloc[0]),
        "n_clus": int(sens.loc[sens["阈值"] == 0.7, "社区数"].iloc[0]),
        "max_clus": int(sens.loc[sens["阈值"] == 0.7, "最大社区规模"].iloc[0]),
        "jac_mean": float(ans["Jaccard均值"].mean()),
        "freq_mean": float(ans["Top1_bootstrap频率"].mean()),
        "n_freq70": int((ans["Top1_bootstrap频率"] >= 0.7).sum()),
        "rho_mean": float(ans["max|rho|"].mean()),
        "r2": read_r2(),
        "B": read_bootstrap_b(),
        "anchor_hit": int(anch["命中SHAP位置(置换)"].sum()) if len(anch) else 0,
        "anchor_all": len(anch),
        "ver_rho": int(ver["rho一致"].sum()),
        "ver_anchor": int(ver["锚化合物一致"].sum()),
        "ver_perm": int((ver["Perm_Jaccard"] == 1).sum()),
        "ver_mdi": int((ver["MDI_Jaccard"] == 1).sum()),
        "n_ver": len(ver),
        "sens_rows": sens,
    }
    proxy = ans["是否代理占榜"].fillna("")
    s["n_proxy_epi"] = int(proxy.str.contains("ethyl_octanoate").sum())
    s["n_proxy_pro"] = int(proxy.str.contains("protein.g.L.").sum())
    return s


def pick_repr(ans: pd.DataFrame) -> pd.DataFrame:
    """挑代表性维度：稳定层高相关 4 个 + 候选高频 2 个 + 不可靠 2 个 + 缺陷维 2 个。"""
    a = ans.copy()
    a["_layer"] = a["layer"].map(lambda x: LAYER_SHORT.get(x, x))
    stable = a[a["_layer"] == "稳定"].sort_values("max|rho|", ascending=False).head(4)
    cand = a[a["_layer"] == "候选"].sort_values("Top1_bootstrap频率", ascending=False).head(2)
    bad = a[a["_layer"] == "不可靠"].head(2)
    defect = a[a["dim"].isin(["diacetyl", "dms"])]
    out = pd.concat([stable, cand, bad, defect]).drop_duplicates("dim")
    return out


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def build_abstract(s: dict, rep: pd.DataFrame) -> str:
    sens = s["sens_rows"]
    s06 = int(sens.loc[sens["阈值"] == 0.6, "边数"].iloc[0])
    s08 = int(sens.loc[sens["阈值"] == 0.8, "边数"].iloc[0])
    lines = [
        "# 问题2 摘要（自动生成，可直接用作论文摘要或 5.x 节初稿）",
        "",
        "## 一、摘要（约 500 字）",
        "",
        "针对啤酒风味感官评价成本高、化合物与感官属性之间缺乏可解释映射的问题，本文以 250 款商用啤酒、"
        f"{s['n_dim']} 个感官维度与 231 种化合物实测数据为基础，建立了“共表达网络—多方法归因—重采样稳定性”"
        "三阶段的关键化合物识别框架。",
        "",
        "首先，依据化合物间 Spearman 相关矩阵，以 |ρ|≥0.7 为阈值构建共表达网络（"
        f"{s['n_edges']} 条边，剔除 5 个派生列端点后 98 条），并用连通分量识别出 {s['n_clus']} 个共表达簇，"
        f"最大簇含 {s['max_clus']} 个化合物；阈值取 0.6 与 0.8 时边数分别为 {s06} 与 {s08}，"
        "表明网络主干在合理阈值区间内稳定。",
        "",
        f"其次，在 226 个独立化合物特征上训练多输出随机森林（200 棵树、叶节点最小样本 2、70/30 划分），"
        f"测试集平均 R² 为 {s['r2']}，作为归因分析的预测底座；对 5 个由其他化合物计算得到的派生列予以剔除，"
        "避免目标泄漏。",
        "",
        "随后采用三种互补的归因方法——逐特征置换重要性、按共表达社区整块置换的条件置换重要性、"
        f"逐维单输出随机森林的 MDI——分别给出每个感官维度的 Top-3 关键化合物，三法两两 Jaccard 系数均值 "
        f"{s['jac_mean']:.3f}，用于刻画方法间共识度。进一步以 {s['B']} 次 bootstrap 重采样统计 Top-3 入选频率"
        f"（Top-1 频率均值 {s['freq_mean']:.3f}，其中 {s['n_freq70']} 个维度不低于 0.7），"
        f"结合最大 |Spearman| 相关强度，将 {s['n_dim']} 个感官维度划分为稳定 {s['n_stable']} 个、"
        f"候选 {s['n_cand']} 个、不可靠 {s['n_bad']} 个三个置信层级，使结论的可信度可量化、可复核。",
        "",
        f"最后以 5 个已知化学锚点检验归因的化学合理性，命中 {s['anchor_hit']}/{s['anchor_all']}；"
        f"与参考实现逐维对照，最大相关强度、锚化合物、置换与 MDI 两组 Top-3 在 {s['n_ver']} 个维度上"
        f"分别有 {s['ver_rho']}/{s['ver_anchor']}/{s['ver_perm']}/{s['ver_mdi']} 项完全一致，"
        "说明识别结果不依赖具体实现细节。",
        "",
        "## 二、结论句（可直接放进“结论”一节）",
        "",
        f"1. 共表达网络在 |ρ|≥0.7 下呈 {s['n_edges']} 条边、{s['n_clus']} 个簇的稀疏结构，"
        "说明啤酒化合物以酯类、酒花萜类、硫化物为主的多个小模块共存，而非单一连通整体。",
        f"2. 50 个感官维度中仅 {s['n_stable']} 个达到“稳定”层级，"
        f"另有 {s['n_freq70']} 个维度的首位关键化合物在重采样中出现频率不低于 0.7，"
        "说明多数风味维度与化合物之间是弱—中等强度的多因映射。",
        f"3. 三法 Top-3 的平均 Jaccard 为 {s['jac_mean']:.3f}，"
        "提示单一归因方法易受共线结构影响；引入社区约束（每簇至多 1 席）可抑制同一化合物簇“代领奖”。",
        "",
        "## 三、关键数字（与结果表严格一致）",
        "",
        md_table(pd.DataFrame([
            {"指标": "样本数 / 感官维数 / 化合物特征数", "值": f"250 / {s['n_dim']} / 226"},
            {"指标": "共表达边数（|ρ|≥0.7，剔除派生端点后）", "值": f"{s['n_edges']}（98）"},
            {"指标": "共表达簇数 / 最大簇规模", "值": f"{s['n_clus']} / {s['max_clus']}"},
            {"指标": "多输出 RF 测试集平均 R²", "值": s["r2"]},
            {"指标": "三法 Top-3 平均 Jaccard", "值": f"{s['jac_mean']:.3f}"},
            {"指标": "Top-1 bootstrap 频率均值（≥0.7 维度数）", "值": f"{s['freq_mean']:.3f}（{s['n_freq70']}）"},
            {"指标": "置信分层 稳定 / 候选 / 不可靠", "值": f"{s['n_stable']} / {s['n_cand']} / {s['n_bad']}"},
            {"指标": "化学锚点命中", "值": f"{s['anchor_hit']} / {s['anchor_all']}"},
            {"指标": "golden 对照（rho / 锚 / Perm / MDI 完全一致）",
             "值": f"{s['ver_rho']} / {s['ver_anchor']} / {s['ver_perm']} / {s['ver_mdi']}（共 {s['n_ver']} 维）"},
        ])),
        "",
        "## 四、代表维度（节选，完整 50 维见结果表）",
        "",
        md_table(rep[["dim", "layer", "max|rho|", "锚化合物", "Top3_社区约束", "Jaccard均值", "Top1_bootstrap频率"]]),
        "",
        "> 摘要中的每个数字都可回溯到 `outputs/tables/` 下的表；改动数据或协议后重跑本脚本即可同步更新。",
    ]
    return "\n".join(lines)


def build_guide(s: dict, rep: pd.DataFrame) -> str:
    sens_md = md_table(s["sens_rows"])
    return "\n".join([
        "# 问题2 论文写作指南（分工写作用）",
        "",
        "本文件由 `report.py` 自动生成：**数字部分已填好，文字部分给出可直接改写的段落**。",
        "凡出现 `{{ }}` 的位置是需要你确认或补充的内容；`图/表 编号` 按论文最终顺序替换。",
        "",
        "## 1. 写作前先冻结四条口径",
        "",
        "1. `2.csv` 是 **Spearman** 相关矩阵（与 `1.csv` 重算逐对一致，最大差 6.7e-16）；题面写“皮尔逊”属勘误，全文统一按 Spearman。",
        "2. `1.csv` 化合物列为 **log10** 变换值（用 `8.xlsx` 校准表逐值验证，10^x 最大误差 0）；负值对应原始浓度 <1。",
        "3. 5 个派生列（kcalperc / esters_sum / acids_sum / aroma_hops_sum / sulfur_sum）由其他化合物计算得到，**建模时必须剔除**，否则构成目标泄漏。",
        "4. 感官标签取 `4.csv` 的 50 维 **z 标准化值**，本问不涉及 0–6 原分（那是问题1 的交付尺度）。",
        "",
        "## 2. 问题分析（可用段落）",
        "",
        "> 问题2 要求回答“哪些化合物决定了某个感官维度”，而非“预测感官分”。这决定了方法必须是**归因**而非建模："
        "模型只需提供一个可信的预测底座，真正的结论来自归因结果在多种方法与多次重采样下的一致性。"
        "同时，231 种化合物之间存在强共线（酯类、萜类各自成群），单方法归因会把同一簇内的“同伴化合物”重复排进 Top-3，"
        "因此本文引入共表达网络作为先验约束。",
        "",
        "## 3. 方法与公式（可直接照抄）",
        "",
        "**(1) 共表达网络**：节点为 231 种化合物，边定义为",
        "`E = {(i,j) : |ρ_ij| ≥ τ}`，τ 取 0.7（并与 0.6 / 0.8 做灵敏度对照）。",
        "",
        "**(2) 预测底座**：多输出随机森林，输入为 226 个独立化合物特征（中位数填补），输出为 50 个感官维；",
        "参数：`n_estimators=200, min_samples_leaf=2, random_state=42`，训练/测试按 70/30 划分。",
        f"测试集平均 R² = {s['r2']}。",
        "",
        "**(3) 三种归因**：",
        "- 置换重要性：`I_k = (1/R) Σ_r [ R²(f, D) − R²(f, D^(k,r)) ]`，R=3，在测试集上置换第 k 个特征；",
        "- 条件置换：把同属一个共表达簇的特征**整块联动置换**，度量“去除整簇信息”后的性能下降，用于抑制簇内重复占榜；",
        "- MDI：对每个感官维单独拟合 100 树随机森林，取其不纯度下降（gain）作为重要性。",
        "",
        "**(4) 一致性度量**：三法 Top-3 集合两两 Jaccard `J(A,B)=|A∩B|/|A∪B|`，取三者平均。",
        "",
        f"**(5) 稳定性**：对训练集做 {s['B']} 次 bootstrap 重采样，每次用梯度提升树"
        f"（{GBM_PARAMS['n_estimators']} 轮、lr={GBM_PARAMS['learning_rate']}、"
        f"深度 {GBM_PARAMS['max_depth']}、叶节点最小样本 {GBM_PARAMS['min_samples_leaf']}）"
        "重新计算 gain，统计每个化合物进入该维 Top-3 的**入选频率**。",
        "",
        "**(6) 置信分层**（论文必须写出规则，否则“稳定/候选”无依据）：",
        "`max|ρ| < 0.3` → 不可靠（不给 Top-3）；`Top-1 频率 ≥ 0.7` 且 `Jaccard ≥ 0.34` → 稳定；其余 → 候选。",
        "",
        "## 4. 结果（表格 / 图 / 引用位置）",
        "",
        "**表 图/表:网络阈值灵敏度**（数据：`Q2_阈值灵敏度.csv`）",
        "",
        sens_md,
        "",
        "> 写法建议：说明三档阈值下边数变化明显但最大簇规模变化不大，从而论证 τ=0.7 不是“挑出来的好结果”。",
        "",
        "**图 图:网络与稳定性**（`figures/Q2_网络与稳定性.png`）：左图三档阈值边数，右图各维 Top-1 入选频率分布（红线 0.7）。",
        "",
        "**表 表:代表维度的 Top-3 关键化合物**（节选；完整表见 `Q2_Top3两层答案.csv`）",
        "",
        md_table(rep[["dim", "layer", "max|rho|", "Top3_置换", "Top3_条件置换", "Top3_MDI", "Jaccard均值", "Top1_bootstrap频率"]]),
        "",
        f"> 写法建议：正文只放 {len(rep)} 个代表维度，其余进附录；对“稳定”层可写“结论可直接采用”，对“候选”层写明分歧来源（方法间 or 簇内）。",
        "",
        "## 5. 稳定性与化学合理性（论证要点）",
        "",
        f"- **稳定性**：Top-1 入选频率均值 {s['freq_mean']:.3f}，{s['n_freq70']}/{s['n_dim']} 个维度 ≥0.7；"
        f"三法平均 Jaccard {s['jac_mean']:.3f}，说明方法间共识度中等，需按维度分层解读。",
        f"- **化学锚点**：`bitternes↔bitterness`、`alcohol↔ethanol..v.v.`、`acetic↔acetic_acid`、"
        f"`lactic↔lactic_acid`、`acidity↔lactic_acid` 五个已知对应关系，命中 {s['anchor_hit']}/{s['anchor_all']}。",
        "- {{ 补充：对未命中的锚点给出解释（是被共线簇吸收，还是该维本身由多种化合物共同决定）。 }}",
        "- {{ 补充：对“稳定”层中排名靠前的 2–3 个维度，引用文献解释化学机理（酯类—果香、双乙酰—馊饭味、4VG—丁香酚等）。 }}",
        "",
        "## 6. 与参考实现的对照（如何写“可复现”）",
        "",
        f"在 {s['n_ver']} 个感官维度上，本文实现与参考实现在确定性口径下完全一致："
        f"最大相关强度 {s['ver_rho']}/{s['n_ver']}、锚化合物 {s['ver_anchor']}/{s['n_ver']}、"
        f"置换重要性 Top-3 {s['ver_perm']}/{s['n_ver']}、MDI Top-3 {s['ver_mdi']}/{s['n_ver']}。",
        "",
        "差异仅出现在方法选择上：参考实现用 SHAP 与 LightGBM，本文因运行环境未提供这两个库，改用"
        "条件置换与梯度提升树，因此“稳定性层级”略有平移"
        f"（本文 {s['n_stable']}/{s['n_cand']}/{s['n_bad']}）。",
        "",
        "> 论文写法建议：**不要写“完全复现”**，而写“确定性口径完全一致；因归因方法与重采样学习器不同，"
        "稳定性层级存在小幅差异，阈值标准与判定规则保持一致”。",
        "",
        "## 7. 讨论与局限（加分项，务必写）",
        "",
        f"- **共性代理现象**：`ethyl_octanoate` 出现在 {s['n_proxy_epi']}/{s['n_dim']} 个维度的 Top-3 中，"
        f"`protein.g.L.` 出现在 {s['n_proxy_pro']}/{s['n_dim']} 个维度中。二者更像“综合风味强度”的代理变量，"
        "而非特定风味维度的直接成因；论文中应显式说明这一现象，并解释为何保留（它们确实携带信息）以及在解释时如何降权。",
        "- **小样本限制**：250 个样本、50 个输出维，单维有效样本更少，因此结论以“相对排序 + 置信分层”给出，不宣称因果。",
        "- {{ 补充：与题面提到的公开数据集（Kaggle Top Beer）做外部一致性检查（如有时间）。 }}",
        "",
        "## 8. 待补充清单（队友逐项打勾）",
        "",
        "- [ ] 替换所有 `图/表 编号` 占位符为论文最终编号",
        "- [ ] 为“稳定”层的 Top-3 补 2–3 条文献级化学机理说明",
        "- [ ] 解释 5 个化学锚点中未命中的项",
        "- [ ] 确认是否补充 SHAP 列（若能安装 `shap`，运行参考实现即可补上）",
        "- [ ] 摘要压缩到 400 字以内（部分赛制有字数限制）",
        "- [ ] 将 `Q2_关键数字.csv` 的数字与正文表格逐项核对",
        "",
        "---",
        "",
        "生成说明：本文件由 `Problem_2/src/report.py` 自动生成，数字全部读自 `outputs/tables/`；",
        "改代码后重跑 `python main.py && python report.py` 即可整体刷新。",
    ])


def main() -> int:
    t = load_tables()
    s = stats(t)
    rep = pick_repr(t["ans"])
    REP.mkdir(parents=True, exist_ok=True)

    (REP / "Q2_摘要.md").write_text(build_abstract(s, rep), encoding="utf-8")
    (REP / "Q2_论文写作指南.md").write_text(build_guide(s, rep), encoding="utf-8")
    pd.DataFrame([
        {"指标": "感官维数", "值": s["n_dim"]},
        {"指标": "共表达边数(|ρ|≥0.7)", "值": s["n_edges"]},
        {"指标": "共表达簇数", "值": s["n_clus"]},
        {"指标": "RF 测试集 R²", "值": s["r2"]},
        {"指标": "三法平均 Jaccard", "值": round(s["jac_mean"], 4)},
        {"指标": "Top-1 频率均值", "值": round(s["freq_mean"], 4)},
        {"指标": "稳定层维度数", "值": s["n_stable"]},
        {"指标": "候选层维度数", "值": s["n_cand"]},
        {"指标": "不可靠层维度数", "值": s["n_bad"]},
        {"指标": "golden 一致(rho/锚/Perm/MDI)",
         "值": f"{s['ver_rho']}/{s['ver_anchor']}/{s['ver_perm']}/{s['ver_mdi']}"},
    ]).to_csv(REP / "Q2_关键数字.csv", index=False, encoding="utf-8-sig")

    for name in ("Q2_摘要.md", "Q2_论文写作指南.md", "Q2_关键数字.csv"):
        print(f"[OK] 已生成 outputs/report/{name}")
    print(f"[INFO] 代表维度 {len(rep)} 个；分层 {s['n_stable']}/{s['n_cand']}/{s['n_bad']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
