# -*- coding: utf-8 -*-
"""严格的固定权重、类别直方图完全匹配的泄漏对照实验（只使用 HAM10000 源内数据 + 已公开 3,092 参考测试）。

纠正前一版 leak_control 的混杂：此前 V_same 来自多图病灶（DF 25-27 张），而 V_unseen 来自按组随机抽的 700 组
（几乎全为单图病灶，DF 仅 2-4 张），类别先验与稀有类样本量严重不同。
本实验保证：
1. V_same 与 V_unseen 在每个类别上的样本数【逐一完全相同】（精确整数相等）；
2. 出现在 V_same 中的病灶组均出现在训练集 Tr 中（其同一病灶的其他照片），但与 V_same 图像本身 0 重叠（image_id 不相交）；
3. 出现在 V_unseen 中的任何病灶组与 Tr 的病灶组【0 重叠】（凡贡献图像给 V_unseen 的病灶，其余未选中的照片也一并弃用，绝不混入 Tr）；
4. 每个 seed 训练 1 个模型，用完全相同的最终权重评估 V_same 与 V_unseen，报告 bacc、macro-F1、NLL 与逐类 recall，
   以及两独立病灶簇集合上的簇 bootstrap 配对差值区间（对 V_same 与 V_unseen 分别做簇重采样后求差）。
"""
from __future__ import annotations
import json, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from config import SPLITS, WEIGHT_DECAY, NUM_CLASSES, RESULTS
from common import load_json, compute_metrics, expected_calibration_error, resolve_raw_path, dump_json
from train_unified import NetR34, RecDataset, build_transforms, build_sub_map, class_balanced_weights
from stats_bootstrap import paired_bootstrap_fast

HERE = Path(__file__).resolve().parent
OUT = HERE / "results_v3_clean"


def build_class_matched_split(ham_tr, ham_va, seed: int):
    rng = np.random.default_rng(seed + 2026)
    all_src = list(ham_tr) + list(ham_va)
    by_g = {}
    for r in all_src:
        by_g.setdefault(r["group"], []).append(r)

    # 将病灶组分为两类候选：多图病灶（可切分训练/验证同病灶）与整体保留池
    groups = sorted(by_g.keys())
    rng.shuffle(groups)
    multi_groups = [g for g in groups if len(by_g[g]) >= 2]
    single_groups = [g for g in groups if len(by_g[g]) == 1]

    # 目标类别向量：保证多图病灶的“未训练半边照片”和未见过病灶两边都能足额提供，且稀有类有足够样本
    # 目标向量（MEL, NV, BCC, AK, BKL, DF, VASC）
    target = np.array([100, 240, 40, 25, 80, 10, 12], dtype=int)

    # 第一步：先为 V_unseen 从未见过的病灶中抽取（从随机打乱的全部病灶中抽取，抽满后把这些病灶的所有照片从可训练池剔除）
    unseen_groups_set = set()
    vu_candidates = {c: [] for c in range(7)}
    # 使用随机顺序的所有病灶抽取 V_unseen（不按多图/单图筛选，更接近自然外部病灶分布）
    for g in groups:
        if all(len(vu_candidates[c]) >= target[c] for c in range(7)):
            break
        unseen_groups_set.add(g)
        for r in by_g[g]:
            vu_candidates[r["label_id"]].append(r)
    assert all(len(vu_candidates[c]) >= target[c] for c in range(7)), "not enough candidate images for target in V_unseen"

    # 为每个类精确抽取 target[c] 张进入 V_unseen；凡属 unseen_groups_set 的病灶，其未选中照片一律弃用
    V_unseen = []
    for c in range(7):
        cand = vu_candidates[c]
        idx = rng.choice(len(cand), size=int(target[c]), replace=False)
        V_unseen.extend(cand[i] for i in idx)
    rng.shuffle(V_unseen)

    # 剩余可用于训练的病灶：非 unseen_groups_set 的全部病灶
    rem_groups = [g for g in groups if g not in unseen_groups_set]
    # 将剩余病灶的照片按 image_id 排序奇偶分为 Tr 半边与 Vs 候选半边（针对多图病灶保证两边都有）；
    # 对单图病灶，整组只能去 Tr 或 Vs 候选之一：把单图病灶直接放入 Tr（不放进 Vs 候选，防止同病灶另一张图进入 V_same 时...实际单图病灶放 Tr 不会贡献 V_same，很干净）
    Tr = []
    Vs_pool = {c: [] for c in range(7)}
    for g in rem_groups:
        rs = sorted(by_g[g], key=lambda r: r["image_id"])
        if len(rs) == 1:
            Tr.extend(rs)
        else:
            half_a = rs[0::2]
            half_b = rs[1::2]
            Tr.extend(half_a)
            for r in half_b:
                Vs_pool[r["label_id"]].append(r)
            # 注意：Vs_pool 中的这些病灶在 Tr 中有 half_a 照片，病灶组重叠是【有意的同病灶泄漏对照】，图像本身不重叠！

    for c in range(7):
        assert len(Vs_pool[c]) >= target[c], f"class {c} Vs_pool insufficient: {len(Vs_pool[c])} < {target[c]}"

    V_same = []
    for c in range(7):
        cand = Vs_pool[c]
        idx = rng.choice(len(cand), size=int(target[c]), replace=False)
        V_same.extend(cand[i] for i in idx)
    rng.shuffle(V_same)

    # 严格断言
    ids_tr = {r["image_id"] for r in Tr}
    ids_vs = {r["image_id"] for r in V_same}
    ids_vu = {r["image_id"] for r in V_unseen}
    assert len(ids_vs) == len(V_same) and len(ids_vu) == len(V_unseen)
    assert ids_vs.isdisjoint(ids_tr), "image overlap between V_same and Tr!"
    assert ids_vu.isdisjoint(ids_tr), "image overlap between V_unseen and Tr!"
    assert ids_vs.isdisjoint(ids_vu), "image overlap between V_same and V_unseen!"
    g_tr = {r["group"] for r in Tr}
    g_vs = {r["group"] for r in V_same}
    g_vu = {r["group"] for r in V_unseen}
    assert g_vu.isdisjoint(g_tr), "lesion group leakage into Tr from V_unseen!"
    assert len(g_vs - g_tr) == 0, "V_same contains lesions absent from Tr!"
    cnt_vs = np.bincount([r["label_id"] for r in V_same], minlength=7)
    cnt_vu = np.bincount([r["label_id"] for r in V_unseen], minlength=7)
    assert np.array_equal(cnt_vs, cnt_vu), "class histograms not identical!"
    return Tr, V_same, V_unseen, target


def evaluate_same(p, y):
    m = compute_metrics(y, p)
    m["ece"] = float(expected_calibration_error(y, p))
    # exact NLL
    p_clip = np.clip(p, 1e-12, 1.0)
    m["nll"] = float(-np.mean(np.log(p_clip[np.arange(len(y)), y])))
    return m


def two_sample_cluster_boot_diff(p_vs, y_vs, g_vs, p_vu, y_vu, g_vu, B=10000, seed=7):
    """V_same 与 V_unseen 病灶簇独立（集合互不相交），分别做簇 bootstrap 重采样后相减求差值分布。"""
    rng = np.random.default_rng(seed)

    def sample_set(p, y, g, n_draws):
        ug, inv = np.unique(g, return_inverse=True)
        G = len(ug)
        g2idx = [np.where(inv == k)[0] for k in range(G)]
        present = np.unique(y)
        bs, fs, ns = [], [], []
        for _ in range(n_draws):
            gi = rng.integers(0, G, G)
            ii = np.concatenate([g2idx[k] for k in gi])
            pred = p[ii].argmax(1); yy = y[ii]
            b = np.mean([(pred[yy == c] == c).mean() for c in present if (yy == c).sum() > 0])
            from sklearn.metrics import f1_score
            f = f1_score(yy, pred, labels=present, average="macro", zero_division=0)
            nll = float(-np.mean(np.log(np.clip(p[ii][np.arange(len(ii)), yy], 1e-12, 1.0))))
            bs.append(b); fs.append(f); ns.append(nll)
        return np.array(bs), np.array(fs), np.array(ns)

    b_vs, f_vs, n_vs = sample_set(p_vs, y_vs, g_vs, B)
    b_vu, f_vu, n_vu = sample_set(p_vu, y_vu, g_vu, B)
    out = {}
    for name, a, b in (("bacc", b_vs, b_vu), ("macro_f1", f_vs, f_vu), ("nll", n_vs, n_vu)):
        d = a - b
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = min(1.0, 2.0 * min(float((d <= 0).mean()), float((d >= 0).mean())))
        out[name] = {"diff": float(d.mean()), "ci95_low": float(lo), "ci95_high": float(hi), "p_two_sided": float(p)}
    return out


def main():
    fr = load_json(SPLITS / "frozen_splits.json")
    ham_tr = fr["HAM10000"]["train"]
    ham_va = fr["HAM10000"]["val"]
    test_recs = fr["ISIC2019_excl_HAM"]["val"]
    sub_map = build_sub_map()
    tr_tf, ev_tf = build_transforms("base")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    seeds = [42, 43, 44]
    results = []
    for s in seeds:
        t_start = time.time()
        Tr, V_same, V_unseen, target = build_class_matched_split(ham_tr, ham_va, s)
        print(f"[leak_matched s{s}] Tr={len(Tr)}, V_same={len(V_same)}, V_unseen={len(V_unseen)}, target={target.tolist()}", flush=True)

        torch.manual_seed(s); np.random.seed(s)
        counts = np.bincount([r["label_id"] for r in Tr], minlength=7)
        w_cb = class_balanced_weights(counts).to(device)
        net = NetR34("resnet34", "l2norm").to(device)
        dl_tr = DataLoader(RecDataset(Tr, tr_tf, sub_map), batch_size=8, shuffle=True, num_workers=2,
                           pin_memory=True, generator=torch.Generator().manual_seed(s))
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=5 * len(dl_tr))
        for ep in range(5):
            net.train()
            for x, y, _ in dl_tr:
                x, y = x.to(device), y.to(device)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(net(x), y, weight=w_cb)
                loss.backward(); opt.step(); sched.step()
        torch.save(net.state_dict(), OUT / f"ckpt_leak_matched_s{s}_last.pt")

        @torch.no_grad()
        def pred_of(recs):
            net.eval()
            dl = DataLoader(RecDataset(recs, ev_tf, sub_map), batch_size=32, shuffle=False, num_workers=0)
            P, Y = [], []
            for x, y, _ in dl:
                P.append(torch.softmax(net(x.to(device)), -1).cpu().numpy()); Y.append(y.numpy())
            return np.vstack(P), np.concatenate(Y)

        ps, ys = pred_of(V_same)
        pu, yu = pred_of(V_unseen)
        pt, yt = pred_of(test_recs)
        ms = evaluate_same(ps, ys); mu = evaluate_same(pu, yu); mt = evaluate_same(pt, yt)
        bt = two_sample_cluster_boot_diff(ps, ys, np.array([r["group"] for r in V_same]),
                                          pu, yu, np.array([r["group"] for r in V_unseen]), B=10000, seed=100 + s)
        # overwrite bootstrap diff point estimate with exact point metric difference (not mean of bootstrap diffs)
        for k, mk in (("bacc", "balanced_accuracy"), ("macro_f1", "macro_f1"), ("nll", "nll")):
            bt[k]["diff"] = float(ms[mk] - mu[mk])

        res = {
            "tag": f"leak_matched_s{s}", "seed": s, "train_n": len(Tr),
            "train_unique_lesions": len({r["group"] for r in Tr}),
            "val_same_n": len(V_same), "val_unseen_n": len(V_unseen),
            "target_class_counts": target.tolist(),
            "same_lesion": ms, "unseen_lesion": mu, "common_test": mt,
            "bootstrap_same_minus_unseen": bt,
            "runtime_min": (time.time() - t_start) / 60.0,
        }
        dump_json(res, OUT / f"metrics_leak_matched_s{s}.json")
        np.savez_compressed(OUT / f"probs_leak_matched_s{s}.npz", same_p=ps, same_y=ys, unseen_p=pu, unseen_y=yu, test_p=pt, test_y=yt)
        results.append(res)
        print(f"[leak_matched s{s}] DONE in {(time.time()-t_start)/60:.1f} min: same bacc={ms['balanced_accuracy']:.4f} vs unseen bacc={mu['balanced_accuracy']:.4f} (gap={ms['balanced_accuracy']-mu['balanced_accuracy']:+.4f}); same NLL={ms['nll']:.4f} vs unseen NLL={mu['nll']:.4f}", flush=True)

    # summary file
    b_gaps = [r["same_lesion"]["balanced_accuracy"] - r["unseen_lesion"]["balanced_accuracy"] for r in results]
    nll_gaps = [r["unseen_lesion"]["nll"] - r["same_lesion"]["nll"] for r in results]  # positive means V_unseen worse (higher loss)
    summary = {
        "seeds": seeds,
        "mean_gap_bacc": float(np.mean(b_gaps)), "sd_gap_bacc": float(np.std(b_gaps, ddof=1)),
        "mean_nll_inflation_unseen_minus_same": float(np.mean(nll_gaps)), "sd_nll_inflation": float(np.std(nll_gaps, ddof=1)),
        "runs": results,
    }
    dump_json(summary, OUT / "leak_matched_summary.json")
    print(f"ALL STRATIFIED LEAK CONTROL DONE: mean bacc gap (same-unseen) = {np.mean(b_gaps):+.4f} ± {np.std(b_gaps, ddof=1):.4f}, mean NLL inflation = {np.mean(nll_gaps):+.4f}", flush=True)


if __name__ == "__main__":
    main()
