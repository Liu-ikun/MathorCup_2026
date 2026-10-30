"""清洗管线 v0：重建地板值打标明细 ``clean_floor_mask.csv``。
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW = PROJECT_ROOT / "Data" / "raw"
PROCESSED = PROJECT_ROOT / "Data" / "processed"

RAW_BEER = "1.csv"
FLOOR_COLS = "clean_floor_cols.csv"
MASK_NAME = "clean_floor_mask.csv"

# 列值比较容差：clean_floor_cols.csv 里的 floor_value 保留 6 位小数
FLOOR_TOL = 1e-6


def load_floor_spec() -> pd.DataFrame:
    """读取 71 个地板列的汇总表（列序即 1.csv 中的原列序）。"""
    path = PROCESSED / FLOOR_COLS
    if not path.exists():
        raise FileNotFoundError(f"缺少 {path}，无法确定地板列清单")
    spec = pd.read_csv(path)
    need = {"col", "floor_value", "n_flagged"}
    missing = need - set(spec.columns)
    if missing:
        raise ValueError(f"{FLOOR_COLS} 缺列: {sorted(missing)}")
    return spec


def build_floor_mask():
    """重建 250×72 的地板打标矩阵，并返回 (mask, spec, 问题清单)。"""
    raw_path = RAW / RAW_BEER
    if not raw_path.exists():
        raise FileNotFoundError(f"缺少原始数据 {raw_path}")
    raw = pd.read_csv(raw_path)
    spec = load_floor_spec()

    mask = pd.DataFrame({"beer_id": raw["beer_id"]})
    problems: list[str] = []

    for col, floor_value, n_flag in zip(spec["col"], spec["floor_value"], spec["n_flagged"]):
        if col not in raw.columns:
            problems.append(f"{col}: 1.csv 中不存在该列")
            mask[col] = 0
            continue
        series = raw[col].dropna()
        counts = series.value_counts()
        if counts.empty:
            problems.append(f"{col}: 全列为空，无法确定地板值")
            mask[col] = 0
            continue
        # 与队友口径一致：取该列出现次数最多的取值作为地板值
        floor = float(counts.index[0])
        if abs(floor - float(floor_value)) > FLOOR_TOL:
            problems.append(
                f"{col}: 实测地板 {floor:.6f} 与记录 {float(floor_value):.6f} 不一致"
            )
        mask[col] = (raw[col] == floor).astype("int8")

    bad_counts = [
        f"{col}: 打标 {int(mask[col].sum())} != 记录 {int(n)}"
        for col, n in zip(spec["col"], spec["n_flagged"])
        if int(mask[col].sum()) != int(n)
    ]
    return mask, spec, problems, bad_counts


def md5_of(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="重建 clean_floor_mask.csv")
    parser.add_argument("--check", action="store_true", help="只校验，不写盘")
    parser.add_argument("--force", action="store_true", help="强制重建")
    args = parser.parse_args(argv)

    print(f"PROJECT_ROOT = {PROJECT_ROOT}")
    try:
        mask, spec, problems, bad_counts = build_floor_mask()
    except Exception as exc:  # noqa: BLE001 - 给出可读的失败原因
        print(f"[FAIL] 构建失败: {exc}")
        return 1

    n_rows, n_cols = mask.shape
    expect_cols = len(spec) + 1  # beer_id + 71 个地板列
    ok_shape = (n_rows, n_cols) == (250, expect_cols)
    print(f"[{'OK' if ok_shape else 'FAIL'}] shape = {n_rows} x {n_cols} (期望 250 x {expect_cols})")

    ok_order = list(mask.columns[1:]) == list(spec["col"])
    print(f"[{'OK' if ok_order else 'FAIL'}] 列序与 {FLOOR_COLS} 一致")

    print(f"[{'OK' if not problems else 'WARN'}] 地板值复核: {len(spec) - len(problems)}/{len(spec)} 列与记录一致")
    for msg in problems:
        print(f"       - {msg}")

    ok_counts = not bad_counts
    print(f"[{'OK' if ok_counts else 'FAIL'}] 逐列打标数与记录一致: {len(spec) - len(bad_counts)}/{len(spec)}")
    for msg in bad_counts:
        print(f"       - {msg}")

    total = int(mask.drop(columns=['beer_id']).to_numpy().sum())
    print(f"[INFO] 打标总格数 = {total}，平均每列 {total / len(spec):.1f} 格")

    ok = ok_shape and ok_order and ok_counts
    if not ok:
        print("[FAIL] 重建结果未通过校验，未写盘")
        return 1

    out = PROCESSED / MASK_NAME
    if args.check:
        if out.exists():
            same = md5_of(out) == _md5_of_frame(mask)
            print(f"[{'OK' if same else 'WARN'}] 现有 {MASK_NAME} 与重建结果"
                  f"{'一致' if same else '不一致（可加 --force 重建）'}")
        else:
            print(f"[WARN] {MASK_NAME} 不存在（--check 模式不写盘）")
        return 0

    if out.exists() and not args.force:
        existing = pd.read_csv(out)
        same = (
            existing.shape == mask.shape
            and list(existing.columns) == list(mask.columns)
            and (existing.to_numpy(dtype="int64") == mask.to_numpy(dtype="int64")).all()
        )
        if same:
            print(f"[OK] {MASK_NAME} 已存在且与重建结果一致（md5={md5_of(out)}），跳过写盘")
            return 0
        print(f"[WARN] {MASK_NAME} 已存在但与重建结果不一致，覆盖重写")

    mask.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"[OK] 已写出 {out.relative_to(PROJECT_ROOT)}  md5={md5_of(out)}")
    return 0


def _md5_of_frame(df: pd.DataFrame) -> str:
    """按 to_csv(utf-8-sig) 的字节计算 md5，用于与磁盘文件比对。"""
    tmp = PROCESSED / (MASK_NAME + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    digest = md5_of(tmp)
    tmp.unlink()
    return digest


if __name__ == "__main__":
    sys.exit(main())
