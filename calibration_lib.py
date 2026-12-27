# -*- coding: utf-8 -*-
"""统一后验校准方法库（除明确标注的 Saerens-EM 外，全部严格只用源验证集概率与标签拟合）。

所有返回的 params 均为 JSON 可序列化的 dict，便于冻结协议与审计。
Eq. 等价性说明：p'_c ∝ s_c p_c 等价于对 log p_c 加偏置 b_c = log s_c（不改变样本内相对温度 T=1）。
"""
from __future__ import annotations

import numpy as np
from scipy.special import softmax, logsumexp
from scipy.optimize import minimize, minimize_scalar
from sklearn.model_selection import GroupKFold


LAMBDA_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
TAU_GRID = np.linspace(0.0, 2.0, 401)
CAND_FACTORS = [0.7, 0.85, 1.15, 1.3, 1.5, 0.6, 1.8]  # 与旧 07_testtime.py 完全一致的顺序


def apply_params(params: dict, p: np.ndarray) -> np.ndarray:
    """将拟合好的参数应用到任意概率矩阵 p (N, C)，返回重新归一化后的概率。"""
    p = np.asarray(p, dtype=np.float64)
    p = np.maximum(p, 1e-12)
    name = params["name"]
    if name == "raw":
        q = p
    elif name == "smooth_logb_cv":
        q = p * np.exp(np.asarray(params["b"]) - np.max(params["b"]))[None, :]
    elif name == "prior_logit_tau":
        pi = np.asarray(params["pi_train"], dtype=np.float64)
        q = np.exp(np.log(p) - params["tau"] * np.log(pi)[None, :])
    elif name == "temp_nll":
        q = softmax(np.log(p) / params["T"], axis=1)
    elif name == "vector_scale_nll":
        q = softmax(params["a"] * np.log(p) + np.asarray(params["b"])[None, :], axis=1)
    elif name == "legacy_greedy_bdc":
        q = p * np.asarray(params["s"])[None, :]
    elif name == "saerens_em":
        q = p * (np.asarray(params["q_target"]) / np.asarray(params["pi_src"]))[None, :]
    else:
        raise ValueError(f"unknown calibrator {name}")
    q = np.maximum(q, 1e-300)
    return q / q.sum(axis=1, keepdims=True)


def bacc_fast(pred: np.ndarray, y: np.ndarray) -> float:
    present = np.unique(y)
    return float(np.mean([(pred[y == c] == c).mean() for c in present if (y == c).sum() > 0]))


def _fit_smooth_given_lam(pv: np.ndarray, yv: np.ndarray, lam: float) -> np.ndarray:
    lv = np.log(np.maximum(pv, 1e-12))
    C = lv.shape[1]
    idx = [np.where(yv == c)[0] for c in range(C)]
    nc = np.array([len(ii) for ii in idx], dtype=float)

    def obj(b):
        z = lv + b[None, :]
        logq = z - logsumexp(z, axis=1, keepdims=True)
        q = np.exp(logq)
        lse_c = np.array([logsumexp(logq[idx[c], c]) for c in range(C)])
        loss = np.mean(np.log(nc) - lse_c) + lam * np.sum(b ** 2)
        Gv = np.zeros(C)
        for c in range(C):
            ii = idx[c]
            w = q[ii, c] / q[ii, c].sum()
            Gv += (w[:, None] * q[ii]).sum(0)
        return loss, (Gv - 1.0) / C + 2.0 * lam * b

    r = minimize(obj, np.zeros(C), jac=True, method="L-BFGS-B",
                 options={"maxiter": 2000, "ftol": 1e-14, "gtol": 1e-10, "maxls": 50})
    b = r.x - np.mean(r.x)
    return b


def fit_smooth_logb_cv(pv, yv, groups, lams=LAMBDA_GRID, n_splits=5):
    gkf = GroupKFold(n_splits=n_splits)
    scores = {}
    for lam in lams:
        fold_b = []
        for tr_i, va_i in gkf.split(pv, yv, groups):
            b = _fit_smooth_given_lam(pv[tr_i], yv[tr_i], lam)
            fold_b.append(bacc_fast((pv[va_i] * np.exp(b)).argmax(1), yv[va_i]))
        scores[float(lam)] = float(np.mean(fold_b))
    best_lam = max(lams, key=lambda l: scores[float(l)])
    b = _fit_smooth_given_lam(pv, yv, best_lam)
    return {"name": "smooth_logb_cv", "lam": float(best_lam), "b": [float(x) for x in b], "cv_scores": scores}


def fit_prior_logit_tau(pv, yv, pi_train):
    lp = np.log(np.maximum(pv, 1e-12))
    lpi = np.log(np.asarray(pi_train, dtype=np.float64))
    best_tau, best_b = 0.0, -1.0
    for tau in TAU_GRID:
        b = bacc_fast((lp - tau * lpi[None, :]).argmax(1), yv)
        if b > best_b + 1e-12:
            best_b, best_tau = b, float(tau)
    return {"name": "prior_logit_tau", "tau": float(best_tau), "pi_train": [float(x) for x in pi_train], "val_bacc": float(best_b)}


def fit_temp_nll(pv, yv):
    lp = np.log(np.maximum(pv, 1e-12))

    def obj(log_t):
        z = lp / np.exp(log_t)
        logq = z - logsumexp(z, axis=1, keepdims=True)
        return -float(np.mean(logq[np.arange(len(yv)), yv]))

    r = minimize(obj, [0.0], method="L-BFGS-B", bounds=[(np.log(0.05), np.log(20.0))])
    return {"name": "temp_nll", "T": float(np.exp(r.x[0]))}


def fit_vector_scale_nll(pv, yv):
    lp = np.log(np.maximum(pv, 1e-12))
    n = len(yv)

    def obj(theta):
        a = theta[0]
        b = theta[1:]
        z = a * lp + b[None, :]
        logq = z - logsumexp(z, axis=1, keepdims=True)
        loss = -float(np.mean(logq[np.arange(n), yv])) + 1e-4 * float(np.sum(b ** 2))
        return loss

    theta0 = np.concatenate([[1.0], np.zeros(pv.shape[1])])
    bounds = [(0.05, 20.0)] + [(-15.0, 15.0)] * (pv.shape[1])
    r = minimize(obj, theta0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 1000})
    return {"name": "vector_scale_nll", "a": float(r.x[0]), "b": [float(x) for x in r.x[1:]]}


def fit_legacy_greedy_bdc(pv, yv, order=None):
    if order is None:
        order = list(range(pv.shape[1]))
    s = np.ones(pv.shape[1], dtype=np.float64)
    best = bacc_fast((pv * s).argmax(1), yv)
    for _ in range(20):
        improved = False
        for c in order:
            for f in CAND_FACTORS:
                s[c] *= f
                b = bacc_fast((pv * s).argmax(1), yv)
                if b > best + 1e-5:
                    best = b
                    improved = True
                else:
                    s[c] /= f
        if not improved:
            break
    return {"name": "legacy_greedy_bdc", "s": [float(x) for x in s], "val_bacc": float(best)}


def fit_saerens_em(p_target, pi_src, max_iter=100, tol=1e-7):
    """Saerens et al. (2002) EM 先验估计：仅使用无标签目标预测概率，属于 transductive 方法。"""
    pi = np.asarray(pi_src, dtype=np.float64)
    q = pi.copy()
    N = p_target.shape[0]
    for _ in range(max_iter):
        # p'_c ∝ (q_c / pi_c) * p_c
        w = q / pi
        pw = p_target * w[None, :]
        pw /= pw.sum(axis=1, keepdims=True)
        q_new = pw.mean(axis=0)
        if np.max(np.abs(q_new - q)) < tol:
            q = q_new
            break
        q = q_new
    q = np.maximum(q, 1e-12)
    q /= q.sum()
    return {"name": "saerens_em", "q_target": [float(x) for x in q], "pi_src": [float(x) for x in pi]}


def fit_source_only(name, pv, yv, groups, pi_train):
    if name == "raw":
        return {"name": "raw"}
    if name == "smooth_logb_cv":
        return fit_smooth_logb_cv(pv, yv, groups)
    if name == "prior_logit_tau":
        return fit_prior_logit_tau(pv, yv, pi_train)
    if name == "temp_nll":
        return fit_temp_nll(pv, yv)
    if name == "vector_scale_nll":
        return fit_vector_scale_nll(pv, yv)
    if name == "legacy_greedy_bdc":
        return fit_legacy_greedy_bdc(pv, yv)
    raise ValueError(name)


SOURCE_ONLY_CANDIDATES = ["smooth_logb_cv", "prior_logit_tau", "legacy_greedy_bdc"]


def nested_cv_compare(pv, yv, groups, pi_train, candidates=None):
    """在源验证集上做外层 5 折病灶分组 CV（smooth_logb_cv 内部再用 3 折嵌套选 λ），
    返回每种候选方法在完全未参与拟合的外层折上的 out-of-fold bacc 与 macro-F1。
    """
    from sklearn.metrics import f1_score
    if candidates is None:
        candidates = SOURCE_ONLY_CANDIDATES
    outer = GroupKFold(n_splits=5)
    oof = {m: np.zeros(len(yv)) for m in candidates}
    for tr_i, va_i in outer.split(pv, yv, groups):
        pv_tr, yv_tr = pv[tr_i], yv[tr_i]
        for m in candidates:
            if m == "smooth_logb_cv":
                inner_groups = groups[tr_i]
                gkf_in = GroupKFold(n_splits=3)
                lam_sc = {l: [] for l in LAMBDA_GRID}
                for ti, vi in gkf_in.split(pv_tr, yv_tr, inner_groups):
                    for l in LAMBDA_GRID:
                        b = _fit_smooth_given_lam(pv_tr[ti], yv_tr[ti], l)
                        lam_sc[l].append(bacc_fast((pv_tr[vi] * np.exp(b)).argmax(1), yv_tr[vi]))
                best_l = max(LAMBDA_GRID, key=lambda l: np.mean(lam_sc[l]))
                b_best = _fit_smooth_given_lam(pv_tr, yv_tr, best_l)
                q = apply_params({"name": "smooth_logb_cv", "b": b_best.tolist()}, pv[va_i])
            else:
                par = fit_source_only(m, pv_tr, yv_tr, groups[tr_i], pi_train)
                q = apply_params(par, pv[va_i])
            oof[m][va_i] = q.argmax(axis=1)
    out = {}
    for m in candidates:
        pred = oof[m]
        present = np.unique(yv)
        out[m] = {
            "oof_bacc": float(bacc_fast(pred, yv)),
            "oof_macro_f1": float(f1_score(yv, pred, labels=present, average="macro", zero_division=0)),
        }
    return out
