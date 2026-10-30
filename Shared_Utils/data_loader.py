# -*- coding: utf-8 -*-
"""唯一数据入口：路径常量、冻结件校验、各表加载。

    Data/raw/        8 个赛题附件（只读）
    Data/processed/  5 个冻结清洗件 + clean_floor_mask.csv（可重建）
    tests/golden/    14 张证据表 + 3 张答案表（验收基准）

要点：冻结件加载即校验 md5 与形状，被改动立即报错；4.csv / 7.csv 的 beer_id 精度丢失，
跨表连接只能用 beer（三表行序本就一致）；题目代码只从本模块取路径与数据，不自行拼路径。

"""
from __future__ import annotations

import hashlib
import sys
from functools import lru_cache
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------- 路径常量
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = PROJECT_ROOT / "Data"
RAW_DIR = DATA_ROOT / "raw"
PROCESSED_DIR = DATA_ROOT / "processed"
TESTS_DIR = PROJECT_ROOT / "tests"
GOLDEN_DIR = TESTS_DIR / "golden"
DOCS_DIR = PROJECT_ROOT / "Docs"

OUT_KINDS = ("tables", "figures", "report")

# ---------------------------------------------------------------- 列约定
META_COLS = ("beer", "beer_id", "tasting_category_fine")
"""1.csv / 4.csv / 7.csv 共有的 3 个元数据列，建模时不算特征。"""

DERIVED_COLS = ("kcalperc", "esters_sum", "acids_sum", "aroma_hops_sum", "sulfur_sum")
"""5 个由其他化合物计算得出的派生列（口径见 Docs/clean_audit.md），做特征消融时需单独处理。"""

# ---------------------------------------------------------------- 冻结件登记
# name -> (md5, shape)；md5 于 2026-10-28 由 Data/processed 实测登记。
FROZEN = {
    "clean_chemicals.csv": ("8528cd0484dbde841be5fe88e828ee54", (250, 234)),
    "name_map.csv": ("8cdc2573a33b8397286a9e3d393c744c", (231, 15)),
    "clean_filled_cells.csv": ("ed100c36cfce2edae392f6abf6753560", (60, 4)),
    "clean_floor_cols.csv": ("cba1c7571ebbe6e7374f770d4707513d", (71, 4)),
    "clean_unit_flags.csv": ("f0cebaec6dbc7081dc2e052e58b77461", (5, 5)),
}

RAWS = ("1.csv", "2.csv", "3.xlsx", "4.csv", "5.csv", "6.csv", "7.csv", "8.xlsx")
"""8 个赛题附件；另有 ``数据说明.txt``。"""


class DataIntegrityError(RuntimeError):
    """冻结件内容与登记不符（被误改或版本不对）。"""


# ---------------------------------------------------------------- 工具
def _md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _require(path: Path, hint: str = "") -> Path:
    if not path.exists():
        raise FileNotFoundError(f"缺少文件: {path}" + (f"\n  → {hint}" if hint else ""))
    return path


def _check_frozen(name: str) -> Path:
    """校验冻结件的 md5 与形状，返回路径。"""
    path = _require(PROCESSED_DIR / name, "重跑 Shared_Utils/preprocessing.py 或向队友索取")
    want_md5, want_shape = FROZEN[name]
    got_md5 = _md5(path)
    if got_md5 != want_md5:
        raise DataIntegrityError(
            f"{name} 的 md5 与登记不符：\n  期望 {want_md5}\n  实际 {got_md5}\n"
            "  → 该文件是论文用数，被改动会导致结果不可复现；确认无误后请更新 FROZEN 登记。"
        )
    return path


def _read_frozen(name: str, **kwargs) -> pd.DataFrame:
    df = pd.read_csv(_check_frozen(name), **kwargs)
    want_shape = FROZEN[name][1]
    if df.shape != want_shape:
        raise DataIntegrityError(f"{name} 形状 {df.shape} 与登记 {want_shape} 不符")
    return df


# ---------------------------------------------------------------- 原始附件
@lru_cache(maxsize=None)
def load_raw(name: str) -> pd.DataFrame:
    """按文件名加载原始附件（csv 走 read_csv，xlsx 返回第一个 sheet）。"""
    path = _require(RAW_DIR / name, "原始附件应位于 Data/raw/")
    if name.endswith(".csv"):
        return pd.read_csv(path)
    return pd.read_excel(path)


@lru_cache(maxsize=None)
def load_beer() -> pd.DataFrame:
    """1.csv：250 款啤酒 × 231 化学列（+ 3 元数据）。"""
    return load_raw("1.csv")


@lru_cache(maxsize=None)
def load_sensory() -> pd.DataFrame:
    """4.csv：250 × 53（3 元数据 + 50 个感官维度，已标准化/中心化的 z 值，非 0–6 原分）。

    保留 ``beer`` / ``beer_id`` 列以便与 1.csv 按行对齐；若某处需要把 beer 作行索引，
    用 ``load_sensory().set_index("beer")``。
    """
    return load_raw("4.csv")


@lru_cache(maxsize=None)
def load_sensory_wide() -> pd.DataFrame:
    """7.csv：250 × 189（3 元数据 + 186 个论坛评论感官描述符，含 NA）。"""
    return load_raw("7.csv")


@lru_cache(maxsize=None)
def load_compound_corr() -> pd.DataFrame:
    """2.csv：231 × 231 化合物 Spearman 相关矩阵（行列为化合物名）。"""
    return pd.read_csv(_require(RAW_DIR / "2.csv"), index_col=0)


@lru_cache(maxsize=None)
def load_sensory_corr() -> pd.DataFrame:
    """5.csv：50 × 50 感官维度 Spearman 相关矩阵。"""
    return pd.read_csv(_require(RAW_DIR / "5.csv"), index_col=0)


@lru_cache(maxsize=None)
def load_cross_corr() -> pd.DataFrame:
    """6.csv：46 × 50 化学/理化指标 × 感官属性 交叉相关矩阵。"""
    return pd.read_csv(_require(RAW_DIR / "6.csv"), index_col=0)


@lru_cache(maxsize=None)
def load_excel(name: str, sheet: str | int = 0) -> pd.DataFrame:
    """3.xlsx / 8.xlsx 的指定 sheet。"""
    return pd.read_excel(_require(RAW_DIR / name), sheet_name=sheet)


def excel_sheets(name: str) -> list[str]:
    """列出 xlsx 的 sheet 名。"""
    with pd.ExcelFile(_require(RAW_DIR / name)) as book:
        return book.sheet_names


# ---------------------------------------------------------------- 冻结清洗件
@lru_cache(maxsize=None)
def load_clean_chemicals() -> pd.DataFrame:
    """clean_chemicals.csv：250 × 234，无缺失，派生列自洽（论文用数走此表）。"""
    return _read_frozen("clean_chemicals.csv")


@lru_cache(maxsize=None)
def load_name_map() -> pd.DataFrame:
    """name_map.csv：231 行列名桥（1.csv 列名 ↔ 2.csv ↔ 8.xlsx，含别名与派生公式）。"""
    return _read_frozen("name_map.csv")


@lru_cache(maxsize=None)
def load_clean_filled_cells() -> pd.DataFrame:
    """clean_filled_cells.csv：60 格中位数填补的逐格记录。"""
    return _read_frozen("clean_filled_cells.csv")


@lru_cache(maxsize=None)
def load_clean_floor_cols() -> pd.DataFrame:
    """clean_floor_cols.csv：71 个地板列的 floor_value / 打标数 / 占比。"""
    return _read_frozen("clean_floor_cols.csv")


@lru_cache(maxsize=None)
def load_clean_unit_flags() -> pd.DataFrame:
    """clean_unit_flags.csv：5 列的量纲标定证据（log10 或原值）。"""
    return _read_frozen("clean_unit_flags.csv")


@lru_cache(maxsize=None)
def load_floor_mask() -> pd.DataFrame:
    """clean_floor_mask.csv：250 × 72（beer_id + 71 列 0/1 地板标记）。

    该文件按设计不入库，由 ``Shared_Utils/preprocessing.py`` 重建。
    """
    path = _require(
        PROCESSED_DIR / "clean_floor_mask.csv",
        "先运行 python Shared_Utils/preprocessing.py 重建",
    )
    df = pd.read_csv(path)
    if df.shape[1] != 72:
        raise DataIntegrityError(f"clean_floor_mask 列数 {df.shape[1]} 与预期 72 不符")
    return df


# ---------------------------------------------------------------- golden 基准
@lru_cache(maxsize=None)
def load_golden(name: str) -> pd.DataFrame:
    """加载 tests/golden/ 下的验收基准表（14 张证据表 + 3 张 ans_ 答案表）。"""
    path = GOLDEN_DIR / name
    if not path.exists():
        available = sorted(p.name for p in GOLDEN_DIR.glob("*.csv"))
        raise FileNotFoundError(f"golden 中无 {name}\n  现有: {available}")
    return pd.read_csv(path)


def golden_files() -> list[str]:
    return sorted(p.name for p in GOLDEN_DIR.glob("*.csv"))


# ---------------------------------------------------------------- 输出目录
def problem_dir(n: int) -> Path:
    path = PROJECT_ROOT / f"Problem_{n}"
    if not path.is_dir():
        raise FileNotFoundError(f"题目目录不存在: {path}")
    return path


def out_dir(n: int, kind: str = "tables") -> Path:
    """返回并创建 ``Problem_n/outputs/<kind>``，kind ∈ {"tables","figures","report"}。"""
    if kind not in OUT_KINDS:
        raise ValueError(f"kind 必须是 {OUT_KINDS} 之一，收到 {kind!r}")
    path = problem_dir(n) / "outputs" / kind
    path.mkdir(parents=True, exist_ok=True)
    return path


def src_dir(n: int) -> Path:
    return problem_dir(n) / "src"


# ---------------------------------------------------------------- 对齐
def check_alignment() -> dict:
    """校验 1.csv / 4.csv / 7.csv 的 ``beer`` 行序是否一致，并给出 beer_id 命中数。"""
    beer = load_beer()
    sens = load_sensory()
    wide = load_sensory_wide()
    ref = beer["beer"].tolist()
    id_hits = int(
        (beer["beer_id"].astype("float64").to_numpy() == sens["beer_id"].to_numpy()).sum()
    )
    return {
        "n": len(ref),
        "beer_unique": int(beer["beer"].nunique()),
        "1_4_same_order": ref == sens["beer"].tolist(),
        "1_7_same_order": ref == wide["beer"].tolist(),
        "beer_id_exact_hits": id_hits,
    }


def load_xy(include_derived: bool = True):
    """返回按 ``beer`` 对齐好的 ``(X, Y)``。

    X: 250 × 231（或剔除 5 个派生列后 226）化学特征；
    Y: 250 × 50 感官维度（z 空间，非 0–6 原分）。
    """
    beer = load_beer()
    sens = load_sensory()
    if list(beer["beer"]) != list(sens["beer"]):
        sens = sens.set_index("beer").loc[beer["beer"]].reset_index()
    chem_cols = [c for c in beer.columns if c not in META_COLS]
    if not include_derived:
        chem_cols = [c for c in chem_cols if c not in DERIVED_COLS]
    dim_cols = [c for c in sens.columns if c not in META_COLS]
    return beer[chem_cols], sens[dim_cols]


# ---------------------------------------------------------------- 自检
def self_check() -> int:
    failures = 0

    print(f"PROJECT_ROOT = {PROJECT_ROOT}")
    print(f"RAW_DIR      = {RAW_DIR}")
    print(f"PROCESSED_DIR= {PROCESSED_DIR}")
    print(f"GOLDEN_DIR   = {GOLDEN_DIR}")
    print()

    print("--- 原始附件 ---")
    for name in RAWS:
        ok = (RAW_DIR / name).exists()
        failures += 0 if ok else 1
        print(f"[{'OK' if ok else 'FAIL'}] {name}")
    ok = (RAW_DIR / "数据说明.txt").exists()
    failures += 0 if ok else 1
    print(f"[{'OK' if ok else 'FAIL'}] 数据说明.txt")
    print()

    print("--- 冻结清洗件（md5 + 形状）---")
    for name, (want_md5, want_shape) in FROZEN.items():
        try:
            df = _read_frozen(name)
            print(f"[OK] {name:24s} shape={df.shape} md5={want_md5[:8]}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"[FAIL] {name:24s} {exc}")
    print()

    print("--- 地板掩码（不入库，可重建）---")
    mask_path = PROCESSED_DIR / "clean_floor_mask.csv"
    if mask_path.exists():
        mask = pd.read_csv(mask_path)
        print(f"[OK] clean_floor_mask.csv shape={mask.shape}")
    else:
        print("[WARN] clean_floor_mask.csv 缺失，运行 Shared_Utils/preprocessing.py 生成")
    print()

    print("--- 行对齐检查（250 款啤酒是否同序）---")
    try:
        align = check_alignment()
        ok_14 = align["1_4_same_order"]
        ok_17 = align["1_7_same_order"]
        print(f"[{'OK' if ok_14 else 'FAIL'}] 1.csv 与 4.csv 的 beer 行序一致")
        print(f"[{'OK' if ok_17 else 'FAIL'}] 1.csv 与 7.csv 的 beer 行序一致")
        failures += 0 if ok_14 and ok_17 else 1
        b1 = load_beer()
        print(f"[INFO] 1.csv {b1.shape} / 4.csv {load_sensory().shape} / 7.csv {load_sensory_wide().shape}")
        print(f"[INFO] beer 唯一值 = {align['beer_unique']}，风格数 = {b1['tasting_category_fine'].nunique()}")
        print(f"[WARN] beer_id 在 4/7.csv 中精度丢失：250 行仅 {align['beer_id_exact_hits']} 行与 1.csv 相同"
              " → 跨表连接只能用 beer，不能用 beer_id")
        X, Y = load_xy()
        print(f"[OK] load_xy() -> X {X.shape}, Y {Y.shape}")
    except Exception as exc:  # noqa: BLE001
        failures += 1
        print(f"[FAIL] 行对齐检查异常: {exc}")
    print()

    print("--- golden 验收基准 ---")
    files = golden_files()
    evidence = [f for f in files if not f.startswith("ans_")]
    answers = [f for f in files if f.startswith("ans_")]
    print(f"[INFO] 共 {len(files)} 张：证据表 {len(evidence)} + 答案表 {len(answers)}")
    print(f"[{'OK' if len(evidence) == 14 else 'WARN'}] 证据表应为 14 张，实际 {len(evidence)}")
    print(f"[{'OK' if len(answers) == 3 else 'WARN'}] 答案表应为 3 张，实际 {len(answers)}")
    for f in answers:
        print(f"       - {f}")
    print()

    print("--- 输出目录 ---")
    for n in (1, 2, 3):
        for kind in OUT_KINDS:
            path = problem_dir(n) / "outputs" / kind
            ok = path.is_dir()
            failures += 0 if ok else 1
            print(f"[{'OK' if ok else 'FAIL'}] Problem_{n}/outputs/{kind}")
    print()

    print(f"RESULT: {'ALL PASS' if failures == 0 else f'{failures} FAIL'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(self_check())
