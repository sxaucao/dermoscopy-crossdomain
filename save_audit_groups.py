# -*- coding: utf-8 -*-
"""保存审计用的 ImageNet 特征，并构造合并同病灶视觉近重复簇后的 bootstrap 重采样组。"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from PIL import Image

from config import SPLITS, RAW, IMG_SIZE
from common import load_json, dump_json, resolve_raw_path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results_v3_clean"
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
def extract_features_fast(recs, device):
    m = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
    feat = torch.nn.Sequential(*list(m.children())[:-1]).to(device).eval()
    dl = DataLoader(ImgDS(recs), batch_size=96, shuffle=False, num_workers=4)
    feats = []
    for x in dl:
        f = torch.nn.functional.normalize(feat(x.to(device)).flatten(1), p=2, dim=1)
        feats.append(f.cpu().numpy())
    return np.vstack(feats)


def nearest_cosine(A, B, chunk=1024):
    best_s = np.full(len(A), -2.0, dtype=np.float32)
    best_i = np.zeros(len(A), dtype=np.int64)
    for s in range(0, len(A), chunk):
        e = min(s + chunk, len(A))
        sim = A[s:e] @ B.T
        bi = sim.argmax(axis=1)
        best_s[s:e] = sim[np.arange(e - s), bi]
        best_i[s:e] = bi
    return best_s, best_i


def build_refined_groups(recs, feats, thr=0.96):
    n = len(recs)
    parent = list(range(n))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[max(ra, rb)] = min(ra, rb)
    g2first = {}
    for i, r in enumerate(recs):
        g = r["group"]
        if g != r["image_id"]:
            if g in g2first:
                union(i, g2first[g])
            else:
                g2first[g] = i
    for s in range(0, n, 512):
        e = min(s + 512, n)
        sim = feats[s:e] @ feats.T
        rows, cols = np.where(sim >= thr)
        for rr, cc in zip(rows, cols):
            i = s + int(rr)
            j = int(cc)
            if i < j:
                union(i, j)
    roots = np.array([find(i) for i in range(n)])
    ug, inv = np.unique(roots, return_inverse=True)
    return inv, len(ug), len({r["group"] for r in recs})


def main():
    fr = load_json(SPLITS / "frozen_splits.json")
    ham = fr["HAM10000"]["train"] + fr["HAM10000"]["val"]
    t_old = fr["ISIC2019_excl_HAM"]["val"]
    t_un = fr["ISIC2019_excl_HAM"]["train"]
    print("HAM missing lesion_id:", sum(r["group"] == r["image_id"] for r in ham), flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    f_ham = extract_features_fast(ham, device)
    print("f_ham done", flush=True)
    f_old = extract_features_fast(t_old, device)
    print("f_old done", flush=True)
    f_un = extract_features_fast(t_un, device)
    print("f_un done", flush=True)
    np.savez_compressed(OUT / "audit_features.npz", f_ham=f_ham, f_old=f_old, f_un=f_un,
                        ids_ham=np.array([r["image_id"] for r in ham]),
                        ids_old=np.array([r["image_id"] for r in t_old]),
                        ids_un=np.array([r["image_id"] for r in t_un]))

    g_old_ref, n_g_old_ref, n_g_old_naive = build_refined_groups(t_old, f_old)
    g_un_ref, n_g_un_ref, n_g_un_naive = build_refined_groups(t_un, f_un)
    np.savez_compressed(OUT / "refined_bootstrap_groups.npz",
                        old_test_groups=g_old_ref, unused_groups=g_un_ref)
    print(f"old_test groups: naive={n_g_old_naive}, refined={n_g_old_ref}", flush=True)
    print(f"unused groups: naive={n_g_un_naive}, refined={n_g_un_ref}", flush=True)

    aud = json.load(open(OUT / "confirm_pool_audit.json"))
    excl = set(aud["confirm_pool_ids_excluded_primary"])
    keep_un = np.array([r["image_id"] not in excl for r in t_un])
    s_max, i_max = nearest_cosine(f_un[keep_un], f_old)
    print(f"after excluding {len(excl)} ids: max cross cosine={s_max.max():.4f}, >=0.96: {(s_max>=0.96).sum()}, >=0.95: {(s_max>=0.95).sum()}", flush=True)
    aud["post_exclusion_max_cross_cosine"] = float(s_max.max())
    aud["post_exclusion_count_ge_096"] = int((s_max >= 0.96).sum())
    aud["old_test_refined_cluster_count"] = int(n_g_old_ref)
    aud["unused_refined_cluster_count"] = int(n_g_un_ref)
    dump_json(aud, OUT / "confirm_pool_audit.json")
    print("DONE save_audit_groups", flush=True)


if __name__ == "__main__":
    main()
