# -*- coding: utf-8 -*-
"""统一、可复现的训练器（v3 补实验专用）。

输出全部写入独立目录 results_v3_clean/，不覆盖任何历史 results/ 文件。
所有模型训练与 checkpoint 选择只使用 HAM10000（源域）数据；PH2/Derm7pt 只在训练结束后用于一次评估；
绝不读取或使用未使用的 11,793 张目标池图像做训练、选择或标签指标评估。

支持模式：
  single      : 单模型（anchor_p=0 为普通 shuffle 无锚定单模型）
  anchored4   : 4 个锚定专家（专家 k 的锚定子域采样质量为 anchor_p），输出 4 专家概率平均
  leak_control: 固定模型泄漏诊断（同一组训练权重在同病灶未见过照片 vs 完全未见病灶上评估，末 epoch 权重）

支持骨干头/目标：
  head       : l2norm（现状） | standard（普通线性头） | temp（L2 归一化 + 可学习 logit_scale，初值 ln(10)）
  model_type : resnet34 | mixstyle | groupdro | dann | evidential
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms
from PIL import Image

from config import RAW, SPLITS, IMG_SIZE, NUM_CLASSES, WEIGHT_DECAY
from common import (
    load_json, dump_json, compute_metrics, expected_calibration_error,
    resolve_raw_path, risk_coverage,
)

HERE = Path(__file__).resolve().parent
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
SUB_NAMES = ["rosendahl", "vidir_modern", "vidir_molemax", "vienna_dias"]  # 与 sorted(keys) 一致


def build_sub_map():
    meta = list(csv.DictReader(open(RAW / "ham10000/HAM10000_metadata.tab", encoding="utf-8-sig"), delimiter="\t"))
    return {r["image_id"].strip(): r["dataset"].strip() for r in meta}


class RecDataset(Dataset):
    def __init__(self, records, transform, sub_map=None):
        self.records = list(records)
        self.tf = transform
        self.sub_map = sub_map or {}

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        with Image.open(resolve_raw_path(RAW, r["path"])) as im:
            x = self.tf(im.convert("RGB"))
        sd_name = self.sub_map.get(r["image_id"], "")
        g_idx = SUB_NAMES.index(sd_name) if sd_name in SUB_NAMES else -1
        return x, int(r["label_id"]), g_idx


def build_transforms(aug: str):
    if aug == "strong":
        tr = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
            transforms.ToTensor(), transforms.Normalize(MEAN, STD),
        ])
    else:
        tr = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
            transforms.ToTensor(), transforms.Normalize(MEAN, STD),
        ])
    ev = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD),
    ])
    return tr, ev


def class_balanced_weights(counts, beta=0.9999):
    counts = np.asarray(counts, dtype=np.float64)
    eff = (1.0 - beta ** counts) / (1.0 - beta)
    w = 1.0 / np.maximum(eff, 1e-8)
    return torch.tensor(w / w.mean(), dtype=torch.float32)


# ---------------- 模型 ---------------- #
class MixStyle(nn.Module):
    def __init__(self, p=0.5, alpha=0.1, eps=1e-6):
        super().__init__()
        self.p, self.alpha, self.eps = p, alpha, eps

    def forward(self, x):
        if not self.training or random.random() > self.p:
            return x
        B, C, H, W = x.shape
        x_ = x.reshape(B, C, -1)
        mu = x_.mean(-1, keepdim=True)
        sig = (x_.var(-1, keepdim=True) + self.eps).sqrt()
        xn = (x_ - mu) / sig
        lam = np.random.beta(self.alpha, self.alpha)
        perm = torch.randperm(B, device=x.device)
        mu_m = lam * mu + (1 - lam) * mu[perm]
        sig_m = lam * sig + (1 - lam) * sig[perm]
        return (xn * sig_m + mu_m).reshape(B, C, H, W)


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lamb):
        ctx.lamb = lamb
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lamb, None


def grad_reverse(x, lamb):
    return GradReverse.apply(x, lamb)


class NetR34(nn.Module):
    def __init__(self, model_type="resnet34", head="l2norm", ms_p=0.5, ms_alpha=0.1, n_domains=4, dann_lambda=1.0):
        super().__init__()
        m = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        self.model_type = model_type
        self.head_mode = head
        self.dann_lambda = dann_lambda
        self.dim = m.fc.in_features
        if model_type == "mixstyle":
            self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool)
            self.layer1, self.ms1 = m.layer1, MixStyle(ms_p, ms_alpha)
            self.layer2, self.ms2 = m.layer2, MixStyle(ms_p, ms_alpha)
            self.layer3, self.layer4 = m.layer3, m.layer4
            self.avgpool = m.avgpool
        else:
            self.backbone = nn.Sequential(*list(m.children())[:-1])
        self.head = nn.Linear(self.dim, NUM_CLASSES, bias=(head != "temp"))
        if head == "temp":
            self.logit_scale = nn.Parameter(torch.tensor(float(np.log(10.0))))
        if model_type == "dann":
            self.domain_head = nn.Sequential(nn.Linear(self.dim, 256), nn.ReLU(inplace=True), nn.Linear(256, n_domains))

    def features(self, x):
        if self.model_type == "mixstyle":
            x = self.stem(x)
            x = self.ms1(self.layer1(x))
            x = self.ms2(self.layer2(x))
            x = self.layer3(x)
            x = self.layer4(x)
            return self.avgpool(x).flatten(1)
        return self.backbone(x).flatten(1)

    def classify_from_feat(self, f):
        if self.head_mode == "l2norm":
            return self.head(F.normalize(f, p=2, dim=1))
        if self.head_mode == "standard":
            return self.head(f)
        fn = F.normalize(f, p=2, dim=1)
        wn = F.normalize(self.head.weight, p=2, dim=1)
        return (fn @ wn.t()) * self.logit_scale.exp()

    def forward(self, x, p_progress=0.0, return_domain=False):
        f = self.features(x)
        lg = self.classify_from_feat(f)
        if return_domain and self.model_type == "dann":
            grl_p = 2.0 / (1.0 + math.exp(-10.0 * min(max(p_progress, 0.0), 1.0))) - 1.0
            dlog = self.domain_head(grad_reverse(f, self.dann_lambda * grl_p))
            return lg, dlog
        return lg


# ---------------- EDL 标准损失 ---------------- #
def edl_loss_sensoy(logits, y, weight=None, lam_kl=1.0):
    """Sensoy et al. (2018) 标准 Bayes 风险期望平方误差 + KL 退火项。

    alpha_c = softplus(z_c) + 1（与稿件 2.6 节参数化一致），p_c = alpha_c / S。
    期望平方误差：E_{Dir}[sum_j (y_j - p_j)^2] = sum_j [(y_j - p_j)^2 + alpha_j(S-alpha_j)/(S^2 (S+1))]。
    KL 使用经验证的正确公式 KL(Dir(alpha_tilde) || Dir(1))，alpha_tilde = y + (1-y)*alpha。
    """
    alpha = F.softplus(logits) + 1.0
    S = alpha.sum(dim=1, keepdim=True)
    p = alpha / S
    y1 = F.one_hot(y, NUM_CLASSES).float()
    bayes_mse = ((y1 - p) ** 2 + alpha * (S - alpha) / (S * S * (S + 1.0))).sum(dim=1)
    alpha_t = y1 + (1.0 - y1) * alpha
    S_t = alpha_t.sum(dim=1, keepdim=True)
    C = NUM_CLASSES
    kl = (torch.lgamma(S_t) - torch.lgamma(alpha_t).sum(dim=1, keepdim=True)
          - math.lgamma(C)
          + ((alpha_t - 1.0) * (torch.digamma(alpha_t) - torch.digamma(S_t))).sum(dim=1, keepdim=True)).squeeze(1)
    per_sample = bayes_mse + lam_kl * kl.clamp_min(0.0)
    if weight is not None:
        per_sample = per_sample * weight[y]
    return per_sample.mean()


@torch.no_grad()
def predict_probs(model, loader, device, p_tta=False):
    model.eval()
    P, Y = [], []
    for x, y, _ in loader:
        z = model(x.to(device))
        p = torch.softmax(z, dim=-1).cpu().numpy()
        P.append(p)
        Y.append(y.numpy())
    return np.vstack(P), np.concatenate(Y)


@torch.no_grad()
def predict_anchored_probs(model, loader, device):
    model.eval()
    P_all, Y = [], []
    for x, y, _ in loader:
        z = model.view_logits(x.to(device))
        p = torch.softmax(z, dim=-1).cpu().numpy()  # (B, K, C)
        P_all.append(p)
        Y.append(y.numpy())
    P = np.concatenate(P_all, axis=0)  # (N, K, C)
    return P.mean(axis=1), np.concatenate(Y), P


class AnchoredWrapper(nn.Module):
    def __init__(self, experts):
        super().__init__()
        self.experts = nn.ModuleList(experts)

    def view_logits(self, x):
        return torch.stack([e(x) for e in self.experts], dim=1)

    def forward(self, x):
        return torch.softmax(self.view_logits(x), dim=-1).mean(dim=1)


def load_external_recs():
    ph2 = [r for r in load_json(SPLITS / "external_ph2.json") if r["label_id"] >= 0]
    d7 = [r for r in load_json(SPLITS / "external_derm7pt.json") if r["label_id"] >= 0]
    return ph2, d7


def summarize_split(y, p):
    m = compute_metrics(y, p)
    m["ece"] = float(expected_calibration_error(y, p))
    m["aurc"] = float(np.mean([r["risk"] for r in risk_coverage(y, p)]))
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["single", "anchored4", "leak_control"], default="single")
    ap.add_argument("--model-type", choices=["resnet34", "mixstyle", "groupdro", "dann", "evidential"], default="resnet34")
    ap.add_argument("--head", choices=["l2norm", "standard", "temp"], default="l2norm")
    ap.add_argument("--aug", choices=["base", "strong"], default="strong")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--class-balanced", type=int, default=1)
    ap.add_argument("--anchor-p", type=float, default=0.0)
    ap.add_argument("--subdomain-uniform", type=int, default=0)
    ap.add_argument("--ckpt-select", choices=["full_val", "own_subdomain"], default="full_val")
    ap.add_argument("--edl-kl-weight", type=float, default=1.0)
    ap.add_argument("--edl-anneal-epochs", type=int, default=10)
    ap.add_argument("--groupdro-eta", type=float, default=0.01)
    ap.add_argument("--dann-lambda", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tag", type=str, required=True)
    ap.add_argument("--out-dir", type=str, default="results_v3_clean")
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-eval", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = HERE / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / f"metrics_{args.tag}.json"
    if metrics_path.exists() and not args.force:
        print(f"[skip] {args.tag} already finished ({metrics_path})", flush=True)
        return

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t_start = time.time()

    fr = load_json(SPLITS / "frozen_splits.json")
    sub_map = build_sub_map()
    ham_tr_all = list(fr["HAM10000"]["train"])
    ham_va_all = list(fr["HAM10000"]["val"])
    test_recs = list(fr["ISIC2019_excl_HAM"]["val"])
    ph2_recs, d7_recs = load_external_recs()
    if args.limit_eval > 0:
        ham_va_all = ham_va_all[:args.limit_eval]
        test_recs = test_recs[:args.limit_eval]
        ph2_recs = ph2_recs[:args.limit_eval]
        d7_recs = d7_recs[:args.limit_eval]

    tr_tf, ev_tf = build_transforms(args.aug)
    counts = [sum(1 for r in ham_tr_all if r["label_id"] == c) for c in range(NUM_CLASSES)]
    w_cb = class_balanced_weights(counts).to(device)
    loss_weight = w_cb if args.class_balanced == 1 else None

    def make_tr_loader(recs, seed, anchor=None, anchor_p=0.0, subdomain_uniform=False):
        if subdomain_uniform:
            sub_counts = {s: sum(1 for r in recs if sub_map.get(r["image_id"]) == s) for s in SUB_NAMES}
            n_sub = max(len(SUB_NAMES), 1)
            w = []
            for r in recs:
                s_name = sub_map.get(r["image_id"], "")
                if s_name in SUB_NAMES:
                    w.append((1.0 / n_sub) / max(sub_counts[s_name], 1))
                else:
                    w.append(0.0)
            w = np.asarray(w, dtype=np.float64)
            w = w / w.sum()
            n = len(recs)
            sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.float64), num_samples=n, replacement=True,
                                            generator=torch.Generator().manual_seed(seed))
            return DataLoader(RecDataset(recs, tr_tf, sub_map), batch_size=args.batch, sampler=sampler,
                              num_workers=2, pin_memory=True, persistent_workers=True)
        if anchor is not None and anchor_p > 0:
            sub_counts = {s: sum(1 for r in recs if sub_map.get(r["image_id"]) == s) for s in SUB_NAMES}
            n = len(recs)
            w = []
            for r in recs:
                if sub_map.get(r["image_id"]) == anchor:
                    w.append(anchor_p / max(sub_counts[anchor], 1))
                else:
                    w.append((1.0 - anchor_p) / max(n - sub_counts[anchor], 1))
            sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.float64), num_samples=n, replacement=True,
                                            generator=torch.Generator().manual_seed(seed))
            return DataLoader(RecDataset(recs, tr_tf, sub_map), batch_size=args.batch, sampler=sampler,
                              num_workers=2, pin_memory=True, persistent_workers=True)
        g = torch.Generator().manual_seed(seed)
        return DataLoader(RecDataset(recs, tr_tf, sub_map), batch_size=args.batch, shuffle=True,
                          num_workers=2, pin_memory=True, generator=g, persistent_workers=True)

    def eval_loader(recs, persistent=False):
        return DataLoader(RecDataset(recs, ev_tf, sub_map), batch_size=32, shuffle=False, num_workers=2,
                          persistent_workers=persistent)

    if args.mode == "leak_control":
        # 构造固定训练集：同一模型在“同病灶未见过照片” vs “完全未见病灶”上对比
        by_g = {}
        for r in ham_tr_all + ham_va_all:
            by_g.setdefault(r["group"], []).append(r)
        multi = sorted([g for g, rs in by_g.items() if len(rs) >= 2])
        rng = np.random.default_rng(args.seed + 999)
        multi_arr = np.array(multi)
        rng.shuffle(multi_arr)
        n_ov = min(1800, int(len(multi_arr) * 0.75))
        ov_groups = set(multi_arr[:n_ov].tolist())
        remaining_groups = [g for g in sorted(by_g.keys()) if g not in ov_groups]
        rng.shuffle(remaining_groups)
        unseen_groups = set(remaining_groups[:700])
        # 训练组 = 非 unseen_groups 的全部病灶（其中 ov_groups 提供一半照片给训练集、另一半给 V_same）
        tr_groups = set(by_g.keys()) - unseen_groups
        Tr, V_same, V_unseen = [], [], []
        for g, rs in by_g.items():
            if g in unseen_groups:
                V_unseen.extend(rs)
            elif g in ov_groups:
                # 按 image_id 排序后按 index 奇偶分配，保证 Tr 与 V_same 各至少 1 张
                srt = sorted(rs, key=lambda r: r["image_id"])
                Tr.extend(srt[0::2])
                V_same.extend(srt[1::2])
            else:
                Tr.extend(rs)
        if args.limit_train > 0:
            Tr = Tr[:args.limit_train]
        print(f"[{args.tag}] leak_control fixed train_n={len(Tr)}, V_same={len(V_same)}, V_unseen={len(V_unseen)}", flush=True)
        model = NetR34("resnet34", args.head).to(device)
        dl_tr = make_tr_loader(Tr, args.seed)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs * len(dl_tr)))
        hist = []
        for ep in range(1, args.epochs + 1):
            model.train()
            ls, n_s = 0.0, 0
            for x, y, _ in dl_tr:
                x, y = x.to(device), y.to(device)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(x), y, weight=loss_weight)
                loss.backward(); opt.step(); sched.step()
                ls += loss.item() * y.size(0); n_s += y.size(0)
            hist.append({"epoch": ep, "loss": ls / max(n_s, 1)})
            print(f"  [{args.tag}] ep {ep} loss={hist[-1]['loss']:.4f}", flush=True)
        torch.save(model.state_dict(), out_dir / f"ckpt_{args.tag}_last.pt")
        ps, ys = predict_probs(model, eval_loader(V_same), device)
        pu, yu = predict_probs(model, eval_loader(V_unseen), device)
        pt, yt = predict_probs(model, eval_loader(test_recs), device)
        out = {
            "cfg": args.tag, "args": vars(args), "train_n": len(Tr), "val_same_n": len(V_same), "val_unseen_n": len(V_unseen),
            "n_unique_lesions_train": len({r["group"] for r in Tr}),
            "n_unique_lesions_val_same": len({r["group"] for r in V_same}),
            "n_unique_lesions_val_unseen": len({r["group"] for r in V_unseen}),
            "same_lesion_eval": summarize_split(ys, ps),
            "unseen_lesion_eval": summarize_split(yu, pu),
            "common_test": summarize_split(yt, pt),
            "history": hist, "runtime_sec": time.time() - t_start,
        }
        dump_json(out, metrics_path)
        np.savez_compressed(out_dir / f"probs_{args.tag}.npz", same_p=ps, same_y=ys, unseen_p=pu, unseen_y=yu, test_p=pt, test_y=yt)
        print(f"[done] {args.tag} same bacc={out['same_lesion_eval']['balanced_accuracy']:.4f} unseen bacc={out['unseen_lesion_eval']['balanced_accuracy']:.4f}", flush=True)
        return

    # 常规 single / anchored4 训练
    is_anchored = (args.mode == "anchored4")
    n_exp = 4 if is_anchored else 1
    model = AnchoredWrapper([NetR34(args.model_type, args.head, dann_lambda=args.dann_lambda).to(device) for _ in range(n_exp)]).to(device)
    hist_all = {}
    best_states = {}
    reliability = None

    for k in range(n_exp):
        torch.manual_seed(args.seed * 1000 + k)
        np.random.seed(args.seed * 1000 + k)
        random.seed(args.seed * 1000 + k)
        sub_k = SUB_NAMES[k] if is_anchored else None
        tr_loader = make_tr_loader(ham_tr_all, args.seed + k, anchor=sub_k,
                                   anchor_p=(args.anchor_p if is_anchored else 0.0),
                                   subdomain_uniform=(args.subdomain_uniform == 1 and not is_anchored))
        if is_anchored and args.ckpt_select == "own_subdomain":
            va_sel = [r for r in ham_va_all if sub_map.get(r["image_id"]) == sub_k]
        else:
            va_sel = ham_va_all
        va_loader = eval_loader(va_sel, persistent=True)
        net = model.experts[k]
        opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.epochs * len(tr_loader)))
        best, best_state, hist = -1.0, None, []
        n_q = len(SUB_NAMES)
        q_gdro = torch.ones(n_q, device=device) / n_q

        for ep in range(1, args.epochs + 1):
            t0 = time.time()
            net.train()
            ls, n_s = 0.0, 0
            for x, y, gidx in tr_loader:
                x, y, gidx = x.to(device), y.to(device), gidx.to(device)
                opt.zero_grad(set_to_none=True)
                if args.model_type == "dann":
                    progress = ((ep - 1) * len(tr_loader) + (n_s // args.batch)) / max(1, args.epochs * len(tr_loader))
                    lg, dlog = net(x, p_progress=progress, return_domain=True)
                    cls_loss = F.cross_entropy(lg, y, weight=loss_weight)
                    dom_mask = gidx >= 0
                    dom_loss = F.cross_entropy(dlog[dom_mask], gidx[dom_mask]) if dom_mask.any() else torch.tensor(0.0, device=device)
                    loss = cls_loss + args.dann_lambda * dom_loss
                elif args.model_type == "groupdro":
                    lg = net(x)
                    per_l = F.cross_entropy(lg, y, weight=loss_weight, reduction="none")
                    groups_present = torch.unique(gidx)
                    Lg_list, qg_list = [], []
                    for g in groups_present:
                        mg = gidx == g
                        Lg_list.append(per_l[mg].mean())
                        qg_list.append(q_gdro[g])
                    Lg = torch.stack(Lg_list)
                    qg = torch.stack(qg_list)
                    loss = ((qg / qg.sum()) * Lg).sum()
                    with torch.no_grad():
                        q_new = q_gdro.clone()
                        q_new[groups_present] = q_gdro[groups_present] * torch.exp(args.groupdro_eta * Lg.detach())
                        q_gdro.copy_(q_new / q_new.sum())
                elif args.model_type == "evidential":
                    lam_kl = args.edl_kl_weight * min(1.0, (ep - 1) / max(args.edl_anneal_epochs, 1))
                    loss = edl_loss_sensoy(net(x), y, weight=loss_weight, lam_kl=lam_kl)
                else:
                    loss = F.cross_entropy(net(x), y, weight=loss_weight)
                loss.backward(); opt.step(); sched.step()
                ls += loss.item() * y.size(0); n_s += y.size(0)
            # 验证：EDL 用 Dirichlet 期望概率 alpha/S 评估
            net.eval()
            pv_list, yv_list = [], []
            with torch.no_grad():
                for x, y, _ in va_loader:
                    z = net(x.to(device))
                    if args.model_type == "evidential":
                        a = F.softplus(z) + 1.0
                        pv_list.append((a / a.sum(1, keepdim=True)).cpu().numpy())
                    else:
                        pv_list.append(torch.softmax(z, -1).cpu().numpy())
                    yv_list.append(y.numpy())
            pv = np.vstack(pv_list); yv = np.concatenate(yv_list)
            vb = compute_metrics(yv, pv)["balanced_accuracy"]
            hist.append({"epoch": ep, "loss": ls / max(n_s, 1), "val_bacc": vb, "time_s": time.time() - t0})
            print(f"  [{args.tag} exp{k}] ep {ep:02d}/{args.epochs} loss={hist[-1]['loss']:.4f} val_bacc={vb:.4f} ({hist[-1]['time_s']:.0f}s)", flush=True)
            if vb > best:
                best = vb
                best_state = {kk: vv.detach().cpu().clone() for kk, vv in net.state_dict().items()}
        if best_state is not None:
            net.load_state_dict(best_state)
        if n_exp == 1:
            torch.save(best_state if best_state is not None else net.state_dict(), out_dir / f"ckpt_{args.tag}_best.pt")
        else:
            torch.save(best_state if best_state is not None else net.state_dict(), out_dir / f"ckpt_{args.tag}_expert{k}_best.pt")
        hist_all[sub_k or "single"] = {"best_sel_bacc": best, "history": hist}

    # 源侧可靠性（仅 evidential 模式，用于折扣融合对照）：专家 k 在其余 3 个子域 val 上的平均 bacc
    if args.model_type == "evidential":
        rel_vals = []
        for k in range(4):
            scores = []
            for s2 in SUB_NAMES:
                if s2 == SUB_NAMES[k]:
                    continue
                va2 = [r for r in ham_va_all if sub_map.get(r["image_id"]) == s2]
                _, p_ex = eval_expert_probs(model.experts[k], eval_loader(va2), device)
                y2 = np.array([r["label_id"] for r in va2])
                scores.append(compute_metrics(y2, p_ex)["balanced_accuracy"])
            rel_vals.append(float(np.mean(scores)))
        reliability = np.array(rel_vals, dtype=float)

    # 最终推理（保存概率，不碰 11,793 未用池）
    result_probs = {}
    metrics_summary = {}
    for sp_name, recs in (("val", ham_va_all), ("test", test_recs), ("ph2", ph2_recs), ("d7", d7_recs)):
        loader = eval_loader(recs)
        if n_exp == 1:
            p_mean, y_arr = predict_probs(model.experts[0], loader, device)
            p_ex = p_mean[:, None, :]
        else:
            p_mean, y_arr, p_ex = predict_anchored_probs(model, loader, device)
        result_probs[f"{sp_name}_p"] = p_mean
        result_probs[f"{sp_name}_y"] = y_arr
        result_probs[f"{sp_name}_groups"] = np.array([r["group"] for r in recs])
        result_probs[f"{sp_name}_image_ids"] = np.array([r["image_id"] for r in recs])
        result_probs[f"{sp_name}_p_experts"] = p_ex
        metrics_summary[sp_name] = summarize_split(y_arr, p_mean)

    out = {
        "cfg": args.tag, "args": vars(args), "sub_order": SUB_NAMES,
        "checkpoint_selection": args.ckpt_select if is_anchored else "full_val",
        "class_counts_train": counts, "class_weights": w_cb.cpu().tolist(),
        "reliability": reliability.tolist() if reliability is not None else None,
        "per_expert": hist_all, "metrics": metrics_summary, "runtime_sec": time.time() - t_start,
    }
    dump_json(out, metrics_path)
    np.savez_compressed(out_dir / f"probs_{args.tag}.npz", **result_probs)
    print(f"[done] {args.tag}: val bacc={metrics_summary['val']['balanced_accuracy']:.4f} "
          f"test bacc={metrics_summary['test']['balanced_accuracy']:.4f} F1={metrics_summary['test']['macro_f1']:.4f} "
          f"PH2={metrics_summary['ph2']['balanced_accuracy']:.4f} D7={metrics_summary['d7']['balanced_accuracy']:.4f} "
          f"({(time.time()-t_start)/60:.1f} min)", flush=True)


@torch.no_grad()
def eval_expert_probs(net, loader, device):
    net.eval()
    P, Y = [], []
    for x, y, _ in loader:
        z = net(x.to(device))
        a = F.softplus(z) + 1.0
        P.append((a / a.sum(1, keepdim=True)).cpu().numpy())
        Y.append(y.numpy())
    return np.concatenate(Y), np.vstack(P)


if __name__ == "__main__":
    main()
