# -*- coding: utf-8 -*-
"""病灶级（cluster）配对 bootstrap 与图像级 bootstrap 统计模块。

原则：
- 测试集中同一病灶的多张图像不独立，默认重采样单位为 group（lesion_id / case 组）。
- 对每组报告原样本点估计差值 diff0、percentile 95% CI 和双侧 p 值，全文口径一致。
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, precision_score, roc_auc_score


def bacc_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    present = np.unique(y_true)
    vals = [(y_pred[y_true == c] == c).mean() for c in present if (y_true == c).sum() > 0]
    return float(np.mean(vals)) if vals else float("nan")


def metric_value(y_true: np.ndarray, y_prob: np.ndarray, metric: str) -> float:
    pred = y_prob.argmax(axis=1)
    present = np.unique(y_true)
    if metric == "bacc":
        return bacc_score(y_true, pred)
    if metric == "macro_f1":
        return float(f1_score(y_true, pred, labels=present, average="macro", zero_division=0))
    if metric == "macro_precision":
        return float(precision_score(y_true, pred, labels=present, average="macro", zero_division=0))
    if metric == "accuracy":
        return float((pred == y_true).mean())
    if metric == "macro_auc":
        aucs = []
        for c in present:
            m = (y_true == c)
            if m.sum() > 0 and (~m).sum() > 0:
                aucs.append(roc_auc_score(m.astype(int), y_prob[:, c]))
        return float(np.mean(aucs)) if aucs else float("nan")
    if metric == "ece":
        from common import expected_calibration_error
        return float(expected_calibration_error(y_true, y_prob))
    raise ValueError(f"unknown metric {metric}")


class BootstrapSampler:
    """预生成重采样索引，保证所有模型比较使用完全相同的重采样批次。"""

    def __init__(self, n: int, groups=None, B: int = 10000, seed: int = 20261225):
        self.rng = np.random.default_rng(seed)
        self.B = B
        self.mode = "lesion_cluster" if groups is not None else "image"
        self.indices: list[np.ndarray] = []
        if groups is None:
            for _ in range(B):
                self.indices.append(self.rng.integers(0, n, n))
        else:
            groups = np.asarray(groups)
            ug, inv = np.unique(groups, return_inverse=True)
            g2idx = [np.where(inv == g)[0] for g in range(len(ug))]
            G = len(ug)
            self.n_groups = G
            for _ in range(B):
                gi = self.rng.integers(0, G, G)
                # 避免 np.concatenate 大列表过慢：预先拼好
                self.indices.append(np.concatenate([g2idx[g] for g in gi]))


def paired_compare(
    p_a: np.ndarray,
    p_b: np.ndarray,
    y: np.ndarray,
    sampler: BootstrapSampler,
    metric: str = "bacc",
) -> dict:
    """比较 A 与 B（p_a - p_b）的配对 bootstrap，返回点估计、95% CI、双侧 p。"""
    y = np.asarray(y)
    d0 = metric_value(y, p_a, metric) - metric_value(y, p_b, metric)
    ds = np.empty(sampler.B, dtype=float)
    for i in range(sampler.B):
        ii = sampler.indices[i]
        yi = y[ii]
        ds[i] = metric_value(yi, p_a[ii], metric) - metric_value(yi, p_b[ii], metric)
    ds = ds[np.isfinite(ds)]
    lo, hi = np.percentile(ds, [2.5, 97.5])
    p = min(1.0, 2.0 * min((ds <= 0).mean(), (ds >= 0).mean()))
    return {
        "diff": float(d0),
        "bootstrap_mean": float(ds.mean()),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "p_two_sided": float(p),
        "B": int(sampler.B),
        "resample_unit": sampler.mode,
    }


def single_metric_ci(
    p: np.ndarray,
    y: np.ndarray,
    sampler: BootstrapSampler,
    metric: str = "bacc",
) -> dict:
    """单模型某指标的 bootstrap 均值与 95% CI（在原样本点估计之外给不确定度）。"""
    y = np.asarray(y)
    m0 = metric_value(y, p, metric)
    ms = np.empty(sampler.B, dtype=float)
    for i in range(sampler.B):
        ii = sampler.indices[i]
        ms[i] = metric_value(y[ii], p[ii], metric)
    ms = ms[np.isfinite(ms)]
    lo, hi = np.percentile(ms, [2.5, 97.5])
    return {"point": float(m0), "ci95_low": float(lo), "ci95_high": float(hi), "resample_unit": sampler.mode}


class StreamingClusterSampler:
    """内存占用 O(n) 的流式 cluster 重采样器（不在内存预存 B*n 索引矩阵）。"""

    def __init__(self, groups, B=10000, seed=20261226):
        groups = np.asarray(groups)
        _, inv = np.unique(groups, return_inverse=True)
        self.G = int(inv.max()) + 1
        order = np.argsort(inv, kind="stable")
        self.flat_idx = order.astype(np.int64)
        inv_sorted = inv[order]
        self.g_len = np.bincount(inv, minlength=self.G).astype(np.int64)
        self.g_start = np.zeros(self.G, dtype=np.int64)
        self.g_start[1:] = np.cumsum(self.g_len)[:-1]
        self.inv_sorted = inv_sorted
        self.B = int(B)
        self.seed = int(seed)

    def sample_index(self, rng: np.random.Generator) -> np.ndarray:
        gi = rng.integers(0, self.G, self.G)
        lens = self.g_len[gi]
        starts_rep = np.repeat(self.g_start[gi], lens)
        seg_starts = np.cumsum(lens) - lens
        pos = np.arange(lens.sum(), dtype=np.int64) - np.repeat(seg_starts, lens)
        return self.flat_idx[starts_rep + pos]


def _fast_metrics_from_pred(y: np.ndarray, pred: np.ndarray, present: np.ndarray) -> tuple[float, float]:
    """固定 present 类别集合的快速 bacc 与 macro-F1（与 sklearn labels=present, zero_division=0 等价）。

    注意：矩阵尺寸必须覆盖预测中可能出现的所有类别索引，而不是仅 present.max()+1（例如 PH2 present={0,1} 但模型可能预测类别 4）。
    """
    n_cls = max(int(present.max()), int(y.max()) if len(y) else 0, int(pred.max()) if len(pred) else 0) + 1
    cm = np.bincount(y * n_cls + pred, minlength=n_cls * n_cls).reshape(n_cls, n_cls).astype(np.float64)
    tp = np.diag(cm)
    true_s = cm.sum(axis=1)
    pred_s = cm.sum(axis=0)
    bacc = float(np.mean([(tp[c] / true_s[c]) if true_s[c] > 0 else 0.0 for c in present]))
    denom_f1 = true_s[present] + pred_s[present]
    f1s = np.where(denom_f1 > 0, 2.0 * tp[present] / np.maximum(denom_f1, 1.0), 0.0)
    return bacc, float(np.mean(f1s))


def _cluster_mats_single(y: np.ndarray, pred: np.ndarray, inv: np.ndarray, G: int, C_full: int, present: np.ndarray):
    """预计算簇级 TP (G,C)、真值类计数 N_true (G,C)、预测类计数 P_pred (G,C) 与汇总表 F (G, 21)。"""
    N_true = np.bincount(inv * C_full + y, minlength=G * C_full).reshape(G, C_full).astype(np.float64)
    TP = np.zeros((G, C_full), dtype=np.float64)
    ok = np.where(pred == y)[0]
    np.add.at(TP, (inv[ok], y[ok]), 1.0)
    P_pred = np.bincount(inv * C_full + pred, minlength=G * C_full).reshape(G, C_full).astype(np.float64)
    # 合并为 21 列: [TP (7 used), P_pred (7 used), N_true (7 used)] —— 只保留 0..6 列
    C7 = 7 if C_full >= 7 else C_full
    F = np.concatenate([TP[:, :7], P_pred[:, :7], N_true[:, :7]], axis=1) if C_full >= 7 else np.concatenate([
        np.pad(TP, ((0, 0), (0, 7 - C_full))), np.pad(P_pred, ((0, 0), (0, 7 - C_full))), np.pad(N_true, ((0, 0), (0, 7 - C_full)))
    ], axis=1)
    return F


def _iter_draw_counts(rng: np.random.Generator, G: int, B: int, chunk: int = 1000):
    """按 i.i.d. 均匀抽 G 个簇索引（有放回），用行偏移单遍 bincount 生成精确簇计数矩阵 Cnt。"""
    arange_off = np.arange(chunk, dtype=np.int64)[:, None] * G
    for s in range(0, B, chunk):
        e = min(s + chunk, B)
        nb = e - s
        gi = rng.integers(0, G, size=(nb, G))
        flat = (gi + arange_off[:nb]).ravel()
        Cnt = np.bincount(flat, minlength=nb * G).reshape(nb, G).astype(np.float64)
        yield Cnt


def _bacc_f1_from_F(F_sum: np.ndarray, present: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tp = F_sum[:, 0:7][:, present]
    pr = F_sum[:, 7:14][:, present]
    nt = F_sum[:, 14:21][:, present]
    bacc = np.where(nt > 0, tp / np.maximum(nt, 1.0), 0.0).mean(axis=1)
    den = nt + pr
    f1 = np.where(den > 0, 2.0 * tp / np.maximum(den, 1.0), 0.0).mean(axis=1)
    return bacc, f1


def paired_bootstrap_fast(p_a, p_b, y, groups=None, metrics=("bacc", "macro_f1"), B=10000, seed=20261226):
    """精确配对 cluster bootstrap（i.i.d. 簇索引重采样 + bincount/BLAS 加速）。

    groups=None 时退化为图像级重采样。返回 dict 键与原实现完全兼容。
    """
    p_a = np.asarray(p_a); p_b = np.asarray(p_b); y = np.asarray(y)
    pa, pb = p_a.argmax(axis=1), p_b.argmax(axis=1)
    present = np.unique(y)
    C_full = max(int(y.max()), int(pa.max()), int(pb.max())) + 1
    grp_arr = np.asarray(groups) if groups is not None else np.arange(len(y))
    assert len(grp_arr) == len(y), f"groups length {len(grp_arr)} != y length {len(y)}"
    _, inv = np.unique(grp_arr, return_inverse=True)
    G = int(inv.max()) + 1

    Fa = _cluster_mats_single(y, pa, inv, G, C_full, present)
    Fb = _cluster_mats_single(y, pb, inv, G, C_full, present)
    # 拼接 [Fa(21), Fb(21)] = 42 列，一次 gemm 算完两个模型
    F2 = np.concatenate([Fa, Fb], axis=1)
    Ft2 = np.ascontiguousarray(F2.T)

    rng = np.random.default_rng(seed)
    ds = {m: np.empty(B, dtype=np.float64) for m in metrics}
    pos = 0
    for Cnt in _iter_draw_counts(rng, G, B):
        nb = Cnt.shape[0]
        S = Cnt @ Ft2.T  # (nb, 42)
        ba_a, f1_a = _bacc_f1_from_F(S[:, 0:21], present)
        ba_b, f1_b = _bacc_f1_from_F(S[:, 21:42], present)
        if "bacc" in metrics:
            ds["bacc"][pos:pos + nb] = ba_a - ba_b
        if "macro_f1" in metrics:
            ds["macro_f1"][pos:pos + nb] = f1_a - f1_b
        pos += nb

    ba0, fa0 = _fast_metrics_from_pred(y, pa, present)
    bb0, fb0 = _fast_metrics_from_pred(y, pb, present)
    unit = "refined_lesion_cluster" if groups is not None else "image"
    out = {}
    for m in metrics:
        d0 = (ba0 - bb0) if m == "bacc" else (fa0 - fb0)
        v = ds[m]
        lo, hi = np.percentile(v, [2.5, 97.5])
        p = min(1.0, 2.0 * min(float((v <= 0).mean()), float((v >= 0).mean())))
        out[m] = {
            "diff": float(d0),
            "ci95_low": float(lo),
            "ci95_high": float(hi),
            "p_two_sided": float(p),
            "bootstrap_mean": float(v.mean()),
            "B": int(B),
            "resample_unit": unit,
        }
    return out


def metric_diff_single(p_a, p_b, y, metric):
    pa, pb = p_a.argmax(axis=1), p_b.argmax(axis=1)
    present = np.unique(y)
    ba, fa = _fast_metrics_from_pred(y, pa, present)
    bb, fb = _fast_metrics_from_pred(y, pb, present)
    return (ba - bb) if metric == "bacc" else (fa - fb)


def single_bootstrap_fast(p, y, groups=None, metrics=("bacc", "macro_f1"), B=10000, seed=20261227):
    p = np.asarray(p); y = np.asarray(y)
    pred = p.argmax(axis=1)
    present = np.unique(y)
    C_full = max(int(y.max()), int(pred.max())) + 1
    grp_arr = np.asarray(groups) if groups is not None else np.arange(len(y))
    assert len(grp_arr) == len(y), f"groups length {len(grp_arr)} != y length {len(y)}"
    _, inv = np.unique(grp_arr, return_inverse=True)
    G = int(inv.max()) + 1
    F1 = _cluster_mats_single(y, pred, inv, G, C_full, present)
    Ft1 = np.ascontiguousarray(F1.T)

    rng = np.random.default_rng(seed)
    vals = {m: np.empty(B, dtype=np.float64) for m in metrics}
    pos = 0
    for Cnt in _iter_draw_counts(rng, G, B):
        nb = Cnt.shape[0]
        S = Cnt @ Ft1.T
        ba, fm = _bacc_f1_from_F(S, present)
        if "bacc" in metrics:
            vals["bacc"][pos:pos + nb] = ba
        if "macro_f1" in metrics:
            vals["macro_f1"][pos:pos + nb] = fm
        pos += nb

    unit = "refined_lesion_cluster" if groups is not None else "image"
    ba0, fm0 = _fast_metrics_from_pred(y, pred, present)
    out = {}
    for m in metrics:
        v = vals[m]
        lo, hi = np.percentile(v, [2.5, 97.5])
        out[m] = {"point": float(ba0 if m == "bacc" else fm0), "ci95_low": float(lo), "ci95_high": float(hi), "B": int(B), "resample_unit": unit}
    return out
