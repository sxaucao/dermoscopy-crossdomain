# -*- coding: utf-8 -*-
"""公共工具：哈希去重、分组划分、评价指标、标签映射。

只依赖 numpy / Pillow / pandas / scikit-learn / torch，不引入额外重依赖。
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score, precision_score,
    roc_auc_score, confusion_matrix,
)


def resolve_raw_path(raw_root: Path, rel_path: str) -> Path:
    """跨平台解析 split JSON 中的相对路径（兼容 Windows 反斜杠与 POSIX 正斜杠）。"""
    s = str(rel_path).replace("\\", "/")
    p = raw_root / s
    if p.exists():
        return p
    # 兼容从其他机器复制的绝对路径或含多余前缀的情况：尝试取最后 2~3 级路径
    parts = [seg for seg in s.split("/") if seg]
    for tail_n in (3, 2, 1):
        if len(parts) >= tail_n:
            cand = raw_root.joinpath(*parts[-tail_n:])
            if cand.exists():
                return cand
    return p

from config import (
    CLASSES, CLASS2ID, LABEL_ALIASES, DHASH_SIZE,
    NEAR_DUP_HAMMING, SEED, VAL_RATIO,
)


# --------------------------------------------------------------------------- #
# 哈希
# --------------------------------------------------------------------------- #
def md5_of_file(path: Path, chunk: int = 1 << 20) -> str:
    """精确哈希：按字节读，用于完全相同的图像判定。"""
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def dhash_of_image(path: Path, hash_size: int = DHASH_SIZE) -> int:
    """256-bit dHash（hash_size=16 时缩放至 17x16，差分得 16x16=256 位）。

    注意：标准 64-bit dHash 请使用 dhash64_of_image（9x8 缩放，8x8 差分）。
    """
    with Image.open(path) as im:
        im = im.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
        a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


def dhash64_of_image(path: Path) -> int:
    """标准 64-bit dHash：灰度缩放至 (9, 8)，相邻像素比较得到 8x8 = 64 位。"""
    with Image.open(path) as im:
        im = im.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
        a = np.asarray(im, dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(b)
    return val


_POP16 = np.array([bin(i).count("1") for i in range(65536)], dtype=np.int32)


def _popcount_u64(x: np.ndarray) -> np.ndarray:
    m16 = np.uint64(0xFFFF)
    return (
        _POP16[(x & m16).astype(np.intp)]
        + _POP16[((x >> 16) & m16).astype(np.intp)]
        + _POP16[((x >> 32) & m16).astype(np.intp)]
        + _POP16[(x >> 48).astype(np.intp)]
    )


def exhaustive_hamming_matrix(A: list[int], B: list[int], chunk: int = 256) -> np.ndarray:
    """对任意位宽整数列表 A (n1,) 与 B (n2,) 精确计算全部 n1*n2 对的汉明距离（分块矩阵化）。

    替代原先按高 16/208 位分桶再查 k-1,k,k+1 的错误检索（会漏掉绝大多数近重复）。
    """
    L = (max([1] + [int(a).bit_length() for a in A] + [int(b).bit_length() for b in B]) + 63) // 64
    n1, n2 = len(A), len(B)
    out = np.empty((n1, n2), dtype=np.int32)
    Alimbs = [[np.uint64((int(a) >> (64 * j)) & ((1 << 64) - 1)) for j in range(L)] for a in A]
    Blimbs = [[np.uint64((int(b) >> (64 * j)) & ((1 << 64) - 1)) for j in range(L)] for b in B]
    for s in range(0, n1, chunk):
        e = min(s + chunk, n1)
        acc = np.zeros((e - s, n2), dtype=np.int32)
        for j in range(L):
            av = np.array([Alimbs[i][j] for i in range(s, e)], dtype=np.uint64)[:, None]
            bv = np.array([Blimbs[i][j] for i in range(n2)], dtype=np.uint64)[None, :]
            acc += _popcount_u64(av ^ bv)
        out[s:e] = acc
    return out


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


# --------------------------------------------------------------------------- #
# 标签
# --------------------------------------------------------------------------- #
def normalize_label(raw: str) -> str:
    """把原始标签映射到统一标签；未识别的返回 'OOD'。"""
    if raw is None:
        return "OOD"
    key = str(raw).strip().lower()
    return LABEL_ALIASES.get(key, LABEL_ALIASES.get(str(raw).strip(), "OOD"))


def guess_column(columns: Sequence[str], candidates: Sequence[str]) -> str | None:
    """在 CSV 列名中做不区分大小写的候选匹配。"""
    lower = {str(c).strip().lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


# --------------------------------------------------------------------------- #
# 分组划分（防泄漏核心）
# --------------------------------------------------------------------------- #
def grouped_split(
    groups: Dict[str, List[dict]],
    val_ratio: float = VAL_RATIO,
    seed: int = SEED,
) -> Tuple[List[dict], List[dict]]:
    """按病灶/患者分组划分，保证同一组不跨 train/val。

    groups: {group_key: [record, ...]}
    返回 (train_records, val_records)。
    """
    keys = sorted(groups.keys())
    rng = np.random.default_rng(seed)
    rng.shuffle(keys)
    n_val = max(1, int(round(len(keys) * val_ratio)))
    val_keys = set(keys[:n_val])
    train: List[dict] = []
    val: List[dict] = []
    for k in keys:
        (val if k in val_keys else train).extend(groups[k])
    # 断言：分组不交叉
    tr_g = {r["group"] for r in train}
    va_g = {r["group"] for r in val}
    assert tr_g.isdisjoint(va_g), "分组划分出现泄漏：train/val 共享 group"
    return train, val


def random_image_split(
    records: List[dict], val_ratio: float = VAL_RATIO, seed: int = SEED
) -> Tuple[List[dict], List[dict]]:
    """图像级随机划分——仅用于复现“虚高”，不可用于正式实验。"""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(records))
    n_val = max(1, int(round(len(records) * val_ratio)))
    val_idx = set(idx[:n_val].tolist())
    return ([r for i, r in enumerate(records) if i not in val_idx],
            [r for i, r in enumerate(records) if i in val_idx])


def group_overlap_stats(split_a: List[dict], split_b: List[dict]) -> dict:
    """统计两个划分之间共享的 group / patient 数量，用于审计泄漏。"""
    ga = {r["group"] for r in split_a}
    gb = {r["group"] for r in split_b}
    pa = {r.get("patient_id") for r in split_a if r.get("patient_id")}
    pb = {r.get("patient_id") for r in split_b if r.get("patient_id")}
    return {
        "shared_groups": len(ga & gb),
        "shared_patients": len(pa & pb),
        "n_groups_a": len(ga), "n_groups_b": len(gb),
    }


# --------------------------------------------------------------------------- #
# 指标
# --------------------------------------------------------------------------- #
def compute_metrics(
    y_true: Sequence[int],
    y_prob: np.ndarray,
    y_pred: Sequence[int] | None = None,
) -> dict:
    """统一指标口径：balanced accuracy 为主，macro-F1 为辅。

    y_prob: (N, C) 概率；用于 macro AUC。
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob)
    if y_pred is None:
        y_pred = y_prob.argmax(axis=1)
    y_pred = np.asarray(y_pred, dtype=int)
    # 统一口径：所有宏平均指标均只在真值中出现的类别集合上计算（labels=present）
    present = np.unique(y_true)

    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(np.mean([(y_pred[y_true == c] == c).mean() for c in present if (y_true == c).sum() > 0])),
        "macro_f1": float(f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, labels=present, average="macro", zero_division=0)),
        "n": int(len(y_true)),
        "n_classes_present": int(len(present)),
        "aurc": float(np.mean([r["risk"] for r in risk_coverage(y_true, y_prob)])),
    }

    # 每类敏感度（召回）与精确率；只统计测试集中出现的类
    cm = confusion_matrix(y_true, y_pred, labels=range(y_prob.shape[1]))
    with np.errstate(divide="ignore", invalid="ignore"):
        sens = np.diag(cm) / cm.sum(axis=1)
        prec = np.diag(cm) / cm.sum(axis=0)
    for i, name in enumerate(CLASSES):
        if cm[i].sum() > 0:
            out[f"sens_{name}"] = float(sens[i]) if np.isfinite(sens[i]) else None
            pr_i = float(prec[i]) if np.isfinite(prec[i]) else 0.0
            se_i = float(sens[i]) if np.isfinite(sens[i]) else 0.0
            out[f"prec_{name}"] = float(prec[i]) if np.isfinite(prec[i]) else 0.0  # zero_division=0，与 macro_precision / F1 一致
            out[f"f1_{name}"] = float(2.0 * pr_i * se_i / (pr_i + se_i)) if (pr_i + se_i) > 0 else 0.0

    # macro AUC：仅在至少两类出现时计算，且只对测试集中出现的类求平均
    present = np.unique(y_true)
    if len(present) >= 2:
        aucs: List[float] = []
        for i in present:
            if y_prob[:, i].max() > y_prob[:, i].min():  # 非恒定
                try:
                    aucs.append(roc_auc_score((y_true == i).astype(int), y_prob[:, i]))
                except ValueError:
                    pass
        if aucs:
            out["macro_auc"] = float(np.mean(aucs))
    return out


def expected_calibration_error(y_true, y_prob, y_pred=None, n_bins: int = 10) -> float:
    """ECE：分箱后 |置信度 - 准确率| 的加权平均。"""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob)
    if y_pred is None:
        y_pred = y_prob.argmax(axis=1)
    conf = y_prob.max(axis=1)
    correct = (y_pred == y_true).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        m = (conf >= bins[i]) & (conf < bins[i + 1] if i < n_bins - 1 else conf <= bins[i + 1])
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(ece)


def risk_coverage(y_true, y_prob, y_pred=None) -> List[dict]:
    """按置信度降序逐步拒识，返回 (覆盖率, 错误率) 曲线。"""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob)
    if y_pred is None:
        y_pred = y_prob.argmax(axis=1)
    conf = y_prob.max(axis=1)
    order = np.argsort(-conf, kind="mergesort")
    correct = (y_pred == y_true).astype(np.float64)[order]
    n = len(correct)
    if n == 0:
        return []
    ks = np.arange(1, n + 1, dtype=np.float64)
    cov = ks / float(n)
    risks = 1.0 - np.cumsum(correct) / ks
    return [{"coverage": float(c), "risk": float(r)} for c, r in zip(cov, risks)]


# --------------------------------------------------------------------------- #
# JSON 落盘
# --------------------------------------------------------------------------- #
def _json_safe(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Object of type {type(o).__name__} is not JSON serializable")


def dump_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_safe)
    tmp.replace(path)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
