# -*- coding: utf-8 -*-
"""独立全量去重审计与 11,793 未用目标池预检（绝不计算任何模型标签指标）。

审计内容：
1. MD5 文件字节精确重复（HAM10000 vs 旧测试集 3,092 / 未用池 11,793）。
2. 标准 64-bit dHash 全量穷举最小汉明距离分布（阈值 <=5、<=8、<=10），修正旧分桶检索漏配 bug。
3. 256-bit dHash 全量穷举最小汉明距离（与旧 frozen_splits.json 中的 dhash 字段对齐复核）。
4. 深度特征近重复审计：ImageNet 预训练 ResNet-34 倒数第二层 L2 归一化 512 维特征余弦相似度
   （比含黑色暗角的 dHash 更能反映病灶内容），找出跨集最近邻并保存相似度分布与高分对清单。
5. 未用池（11,793）与旧测试集（3,092）之间的跨子集泄漏审计：
   - 非缺失 lesion_id 的共享组数；
   - 缺失 lesion_id 样本之间的跨子集最近邻余弦相似度；
   - 产出确定性的确认集排除清单 `confirm_pool_audit.json`（仅按相似度阈值排除可疑跨子集近重复样本，
     完全由图像特征决定，不看任何模型分类结果或标签表现）。

输出：results_v3_clean/audit_dedup_report.json、results_v3_clean/confirm_pool_audit.json（本地保留，不上传原始图像）。
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image

from config import SPLITS, RAW, IMG_SIZE
from common import (
    resolve_raw_path, dhash64_of_image, exhaustive_hamming_matrix, load_json, dump_json,
)

HERE = Path(__file__).resolve().parent
OUT = HERE / "results_v3_clean"
OUT.mkdir(parents=True, exist_ok=True)

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class ImgDS(Dataset):
    def __init__(self, recs):
        self.recs = recs
        self.tf = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        r = self.recs[i]
        with Image.open(resolve_raw_path(RAW, r["path"])) as im:
            return self.tf(im.convert("RGB"))


@torch.no_grad()
def extract_features(recs, device):
    m = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
    feat = torch.nn.Sequential(*list(m.children())[:-1]).to(device).eval()
    dl = DataLoader(ImgDS(recs), batch_size=64, shuffle=False, num_workers=2)
    feats = []
    for x in dl:
        f = F.normalize(feat(x.to(device)).flatten(1), p=2, dim=1)
        feats.append(f.cpu().numpy())
    return np.vstack(feats)


def nearest_cosine(A: np.ndarray, B: np.ndarray, chunk: int = 1024):
    """对 A (Na,d), B (Nb,d)（已 L2 归一化）求每个 A 在 B 中的最大余弦相似度与索引。"""
    best_s = np.full(len(A), -2.0, dtype=np.float32)
    best_i = np.zeros(len(A), dtype=np.int64)
    for s in range(0, len(A), chunk):
        e = min(s + chunk, len(A))
        sim = A[s:e] @ B.T  # (chunk, Nb)
        bi = sim.argmax(axis=1)
        bs = sim[np.arange(e - s), bi]
        best_s[s:e] = bs
        best_i[s:e] = bi
    return best_s, best_i


def summarize_nearest(name: str, recs_q, recs_ref, s, idx):
    top_order = np.argsort(-s)[:30]
    pairs = []
    for i in top_order:
        pairs.append({
            "query_image_id": recs_q[i]["image_id"],
            "ref_image_id": recs_ref[idx[i]]["image_id"],
            "cosine_sim": float(s[i]),
            "query_label": recs_q[i].get("label"),
            "ref_label": recs_ref[idx[i]].get("label"),
            "query_missing_lesion_id": recs_q[i]["group"] == recs_q[i]["image_id"],
            "same_lesion_id": (recs_q[i]["group"] == recs_ref[idx[i]]["group"] and recs_q[i]["group"] != recs_q[i]["image_id"]),
        })
    thresholds = {}
    for thr in (0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99):
        thresholds[str(thr)] = int((s >= thr).sum())
    return {
        "name": name,
        "n_query": int(len(s)),
        "min_max_cosine": float(s.min()),
        "median_max_cosine": float(np.median(s)),
        "p95_max_cosine": float(np.percentile(s, 95)),
        "p99_max_cosine": float(np.percentile(s, 99)),
        "max_cosine": float(s.max()),
        "counts_ge_thresholds": thresholds,
        "top30_pairs": pairs,
    }


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fr = load_json(SPLITS / "frozen_splits.json")
    ham = fr["HAM10000"]["train"] + fr["HAM10000"]["val"]
    test_old = fr["ISIC2019_excl_HAM"]["val"]          # 3,092
    pool_unused = fr["ISIC2019_excl_HAM"]["train"]     # 11,793
    print(f"counts: ham={len(ham)}, old_test={len(test_old)}, unused_pool={len(pool_unused)}", flush=True)

    # 1. MD5 exact check
    ham_md5 = {r["md5"] for r in ham}
    exact_old = sum(1 for r in test_old if r.get("md5") in ham_md5)
    exact_unused = sum(1 for r in pool_unused if r.get("md5") in ham_md5)
    print(f"MD5 overlaps: old_test={exact_old}, unused_pool={exact_unused}", flush=True)

    # 2/3. dHash64 & dHash256 exhaustive nearest Hamming
    ham_d64 = [dhash64_of_image(resolve_raw_path(RAW, r["path"])) for r in ham]
    out_dhash = {}
    for name, recs in (("old_test_3092", test_old), ("unused_pool_11793", pool_unused)):
        q_d64 = [dhash64_of_image(resolve_raw_path(RAW, r["path"])) for r in recs]
        m64 = exhaustive_hamming_matrix(q_d64, ham_d64).min(axis=1)
        h256_map = {r["image_id"]: int(r["dhash"]) for r in ham}
        h256 = exhaustive_hamming_matrix([int(r["dhash"]) for r in recs], list(h256_map.values())).min(axis=1)
        out_dhash[name] = {
            "dhash64_min_dist_histogram_le20": {str(k): int((m64 == k).sum()) for k in range(21)},
            "dhash64_min": int(m64.min()),
            "dhash64_count_le5": int((m64 <= 5).sum()),
            "dhash64_count_le8": int((m64 <= 8).sum()),
            "dhash64_count_le10": int((m64 <= 10).sum()),
            "dhash256_min": int(h256.min()),
            "dhash256_count_le5": int((h256 <= 5).sum()),
            "dhash256_count_le10": int((h256 <= 10).sum()),
        }
        print(name, out_dhash[name], flush=True)

    # 4. Deep feature cosine audit (HAM vs old_test and HAM vs unused_pool)
    print("extracting ImageNet ResNet-34 features...", flush=True)
    f_ham = extract_features(ham, device)
    f_old = extract_features(test_old, device)
    f_un = extract_features(pool_unused, device)
    print(f"features done in {time.time()-t0:.0f}s", flush=True)

    s_old_ham, i_old_ham = nearest_cosine(f_old, f_ham)
    s_un_ham, i_un_ham = nearest_cosine(f_un, f_ham)
    rep_ham_old = summarize_nearest("old_test_vs_HAM_cosine", test_old, ham, s_old_ham, i_old_ham)
    rep_un_ham = summarize_nearest("unused_pool_vs_HAM_cosine", pool_unused, ham, s_un_ham, i_un_ham)
    print("old_test vs HAM counts_ge_thr:", rep_ham_old["counts_ge_thresholds"], flush=True)
    print("unused vs HAM counts_ge_thr:", rep_un_ham["counts_ge_thresholds"], flush=True)
    for p in rep_un_ham["top30_pairs"][:10]:
        print("  top unused-vs-HAM pair:", p, flush=True)

    # 5. Cross-subset leakage between unused_pool (11,793) and old_test (3,092)
    g_un = {r["group"] for r in pool_unused if r["group"] != r["image_id"]}
    g_old = {r["group"] for r in test_old if r["group"] != r["image_id"]}
    shared_groups = len(g_un & g_old)

    # 仅对缺失 lesion_id 的未用池样本，检查它们在旧测试集中的最近邻（判断是否为同病灶另一张照片）
    miss_un_mask = np.array([r["group"] == r["image_id"] for r in pool_unused])
    miss_old_mask = np.array([r["group"] == r["image_id"] for r in test_old])
    f_un_miss = f_un[miss_un_mask]
    recs_un_miss = [r for r, m in zip(pool_unused, miss_un_mask) if m]

    # 所有旧测试集作参考（含真实 lesion_id 的旧测试图，若同病灶则说明跨组重叠）
    s_un_vs_old, i_un_vs_old = nearest_cosine(f_un_miss, f_old)
    rep_miss_cross = summarize_nearest("unused_missing_lid_vs_all_old_test_cosine", recs_un_miss, test_old, s_un_vs_old, i_un_vs_old)
    print("unused missing-lid vs old_test cosine counts_ge_thr:", rep_miss_cross["counts_ge_thresholds"], flush=True)
    for p in rep_miss_cross["top30_pairs"][:15]:
        print("  top missing-lid cross pair:", p, flush=True)

    # 决定确认集排除规则（仅基于无监督图像相似度，与标签/分类结果无关）：
    # 阈值选取原则：跨子集（同一目标池 80/20 切分）正常不同病灶的最大相似度尾部与“同病灶/同图重编码”分布的间隙。
    # 记录 >=0.96 与 >=0.97 两组候选排除规模，最终主确认集排除 >=0.96 的跨子集高相似样本（保守防泄漏），
    # 同时保留全量 11,793 的敏感性对照结果（在终局一次性确认脚本中两者并列报告，不做任何挑选）。
    EXCL_COS_THR = 0.96
    excl_idx_cross = np.where(s_un_vs_old >= EXCL_COS_THR)[0]
    excl_ids_cross = [recs_un_miss[i]["image_id"] for i in excl_idx_cross]
    # 同理对未用池 vs HAM 的极高相似（>=0.96）记录候选（跨数据集同病灶可能性极低，单独列出供透明披露）
    excl_ham_mask = s_un_ham >= EXCL_COS_THR
    excl_ids_ham = [pool_unused[i]["image_id"] for i in np.where(excl_ham_mask)[0]]

    audit_pool = {
        "note": "本审计只使用图像哈希与 ImageNet 视觉特征余弦相似度，从未计算任何模型在该池上的标签预测指标。",
        "cross_subset_shared_nonempty_lesion_ids": int(shared_groups),
        "n_unused_missing_lesion_id": int(miss_un_mask.sum()),
        "n_old_test_missing_lesion_id": int(miss_old_mask.sum()),
        "unused_missing_lid_vs_old_test_nearest": rep_miss_cross,
        "exclusion_rule_unsupervised": f"exclude unused-pool images whose group==image_id (missing lesion_id) and cosine similarity to any old-test image >= {EXCL_COS_THR}",
        "excluded_from_confirm_for_cross_subset_similarity": sorted(excl_ids_cross),
        "excluded_count_cross": len(excl_ids_cross),
        "n_unused_with_cross_cos_ge_097": int((s_un_vs_old >= 0.97).sum()),
        "n_unused_with_cross_cos_ge_098": int((s_un_vs_old >= 0.98).sum()),
        "unused_vs_ham_cos_ge_096_ids": sorted(excl_ids_ham),
        "confirm_pool_ids_excluded_primary": sorted(set(excl_ids_cross)),
    }
    dump_json(audit_pool, OUT / "confirm_pool_audit.json")

    full_report = {
        "md5_exact_overlap_old_test": int(exact_old),
        "md5_exact_overlap_unused_pool": int(exact_unused),
        "dhash_exhaustive": out_dhash,
        "cosine_nearest_old_test_vs_HAM": rep_ham_old,
        "cosine_nearest_unused_vs_HAM": rep_un_ham,
        "confirm_pool_precheck_summary": {k: v for k, v in audit_pool.items() if not isinstance(v, list) or len(v) < 100},
        "runtime_sec": time.time() - t0,
    }
    dump_json(full_report, OUT / "audit_dedup_report.json")
    np.savez_compressed(OUT / "audit_hashes_and_cos.npz",
                        s_un_vs_old=s_un_vs_old, i_un_vs_old=i_un_vs_old,
                        s_un_ham=s_un_ham, s_old_ham=s_old_ham)
    print(f"[saved] audit reports in {OUT} ({time.time()-t0:.0f}s total)", flush=True)


if __name__ == "__main__":
    main()
