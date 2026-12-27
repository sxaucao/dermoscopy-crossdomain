# -*- coding: utf-8 -*-
"""统一模型家族注册表：把新实验 (results_v3_clean/) 与精选历史实验 (results/) 转成同构数据字典。

每个 run 字典包含：tag, val_p, val_y, val_groups, test_p, test_y, ph2_p, ph2_y, d7_p, d7_y。
每个 family 字典包含：name, label, kind, runs (list of run dicts), 可选 confirm 推理的 checkpoint 描述。
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax

from common import load_json

HERE = Path(__file__).resolve().parent
RES_NEW = HERE / "results_v3_clean"
RES_OLD = HERE / "results"


def _ham_sub_map():
    meta = list(csv.DictReader(open(HERE / "data/raw/ham10000/HAM10000_metadata.tab", encoding="utf-8-sig"), delimiter="\t"))
    return {r["image_id"].strip(): r["dataset"].strip() for r in meta}


def _val_group_candidates(fr):
    va = fr["HAM10000"]["val"]
    sub_map = _ham_sub_map()
    sub_names = sorted(sub_map.values())
    sorted_keys = sorted(set(sub_map.values()))
    # insertion order of sub_splits in 05.build_subdomain_splits (driven by train records first appearance)
    ins_keys = []
    for r in fr["HAM10000"]["train"]:
        sd = sub_map.get(r["image_id"], "unknown")
        if sd not in ins_keys:
            ins_keys.append(sd)
    for r in va:
        sd = sub_map.get(r["image_id"], "unknown")
        if sd not in ins_keys:
            ins_keys.append(sd)
    cands = {
        "frozen_order": va,
        "sorted_sub_concat": [r for sd in sorted_keys for r in va if sub_map.get(r["image_id"]) == sd],
        "insertion_sub_concat": [r for sd in ins_keys for r in va if sub_map.get(r["image_id"]) == sd],
    }
    return cands


def _match_groups(val_y, cands):
    matched = [k for k, recs in cands.items() if np.array_equal(np.array([r["label_id"] for r in recs], dtype=int), np.asarray(val_y))]
    if not matched:
        raise RuntimeError(f"Cannot match val_y order to any known source-val record ordering (len={len(val_y)})")
    recs = cands[matched[0]]
    return np.array([r["group"] for r in recs])


def _canonicalize_new_val(z, fr):
    """将 train_unified.py 保存的 val_p/val_y/val_groups 按 val_image_ids 重排到 canonical frozen val 顺序。"""
    canon_recs = fr["HAM10000"]["val"]
    canon_ids = [r["image_id"] for r in canon_recs]
    pos = {iid: i for i, iid in enumerate(canon_ids)}
    ids = [str(x) for x in z["val_image_ids"]]
    assert len(ids) == len(canon_ids) and set(ids) == set(canon_ids), "val_image_ids not a permutation of canonical source val"
    order = np.array([ids.index(iid) for iid in canon_ids], dtype=np.int64)
    pv = z["val_p"][order]
    yv = z["val_y"][order]
    vg = z["val_groups"][order]
    assert np.array_equal(yv, np.array([r["label_id"] for r in canon_recs])), "reordered val_y mismatch"
    assert np.array_equal(vg, np.array([r["group"] for r in canon_recs])), "reordered val_groups mismatch"
    return pv, yv, vg


def _canonicalize_legacy_val(pv, yv, groups, fr):
    """将历史按子域拼接顺序保存的 val_p 按匹配候选顺序的 image_id 重排到 frozen val 顺序。"""
    cands = _val_group_candidates(fr)
    matched = [k for k, recs in cands.items() if np.array_equal(np.array([r["label_id"] for r in recs], dtype=int), np.asarray(yv))]
    assert matched, "legacy val_y could not be matched to known source val ordering"
    recs = cands[matched[0]]
    canon_recs = fr["HAM10000"]["val"]
    canon_ids = [r["image_id"] for r in canon_recs]
    id_to_row = {r["image_id"]: i for i, r in enumerate(recs)}
    assert len(id_to_row) == len(canon_recs) and set(id_to_row) == set(canon_ids), "candidate records do not match canonical image_ids"
    order = np.array([id_to_row[iid] for iid in canon_ids], dtype=np.int64)
    pv2 = pv[order]
    yv2 = yv[order]
    vg2 = groups[order]
    assert np.array_equal(yv2, np.array([r["label_id"] for r in canon_recs]))
    assert np.array_equal(vg2, np.array([r["group"] for r in canon_recs]))
    return pv2, yv2, vg2


def load_new_single_or_ens(tag: str) -> dict:
    z = np.load(RES_NEW / f"probs_{tag}.npz", allow_pickle=False)
    fr = load_json(HERE / "data/splits/frozen_splits.json")
    pv, yv, vg = _canonicalize_new_val(z, fr)
    return {
        "tag": tag,
        "val_p": pv, "val_y": yv, "val_groups": vg,
        "test_p": z["test_p"], "test_y": z["test_y"],
        "ph2_p": z["ph2_p"], "ph2_y": z["ph2_y"],
        "d7_p": z["d7_p"], "d7_y": z["d7_y"],
        "ckpt": str(RES_NEW / f"ckpt_{tag}_best.pt"),
        "ckpt_kind": "single",
        "metrics_json": str(RES_NEW / f"metrics_{tag}.json"),
    }


def load_new_anchored(tag: str) -> dict:
    d = load_new_single_or_ens(tag)
    # overwrite ckpt list for anchored4
    d["ckpt"] = [str(RES_NEW / f"ckpt_{tag}_expert{k}_best.pt") for k in range(4)]
    d["ckpt_kind"] = "anchored4"
    return d


def load_legacy_m2_base_s42() -> dict:
    fr = load_json(HERE / "data/splits/frozen_splits.json")
    zv = np.load(RES_OLD / "logits_M2_val.npz")
    zt = np.load(RES_OLD / "logits_M2_test.npz")
    pv = softmax(zv["logits"][0], axis=-1).mean(axis=1)
    pt = softmax(zt["logits"][0], axis=-1).mean(axis=1)
    yv, yt = zv["y"], zt["y"]
    assert np.array_equal(yt, np.array([r["label_id"] for r in fr["ISIC2019_excl_HAM"]["val"]]))
    pv, yv, groups = _canonicalize_legacy_val(pv, yv, _match_groups(yv, _val_group_candidates(fr)), fr)
    pe = np.load(RES_OLD / "probs_external.npz")
    ph2_recs = [r for r in load_json(HERE / "data/splits/external_ph2.json") if r["label_id"] >= 0]
    d7_recs = [r for r in load_json(HERE / "data/splits/external_derm7pt.json") if r["label_id"] >= 0]
    assert np.array_equal(pe["PH2_y"], np.array([r["label_id"] for r in ph2_recs]))
    assert np.array_equal(pe["Derm7pt_y"], np.array([r["label_id"] for r in d7_recs]))
    return {
        "tag": "legacy_M2_s42", "val_p": pv, "val_y": yv, "val_groups": groups,
        "test_p": pt, "test_y": yt,
        "ph2_p": pe["PH2_p"], "ph2_y": pe["PH2_y"],
        "d7_p": pe["Derm7pt_p"], "d7_y": pe["Derm7pt_y"],
        "ckpt": str(RES_OLD / "m_M2_best.pt"), "ckpt_kind": "anchored4",
        "metrics_json": None,
    }


def load_legacy_ref_seed(seed: int) -> dict:
    fr = load_json(HERE / "data/splits/frozen_splits.json")
    tname = "v2_r34_aug10" if seed == 42 else f"v2_r34_aug10_s{seed}"
    zv = np.load(RES_OLD / f"logits_{tname}_val.npz")
    zt = np.load(RES_OLD / f"logits_{tname}_test.npz")
    pv, yv = zv["logits"][0], zv["y"]
    pt, yt = zt["logits"][0], zt["y"]
    assert np.array_equal(yt, np.array([r["label_id"] for r in fr["ISIC2019_excl_HAM"]["val"]]))
    pv, yv, groups = _canonicalize_legacy_val(pv, yv, _match_groups(yv, _val_group_candidates(fr)), fr)
    pe = np.load(RES_OLD / "multiseed_v2_external_probs.npz")
    ph2_recs = [r for r in load_json(HERE / "data/splits/external_ph2.json") if r["label_id"] >= 0]
    d7_recs = [r for r in load_json(HERE / "data/splits/external_derm7pt.json") if r["label_id"] >= 0]
    php, d7p = pe[f"PH2_{seed}"], pe[f"Derm7pt_{seed}"]
    assert np.array_equal(pe[f"PH2_{seed}_y"], np.array([r["label_id"] for r in ph2_recs]))
    assert np.array_equal(pe[f"Derm7pt_{seed}_y"], np.array([r["label_id"] for r in d7_recs]))
    cpath = RES_OLD / ("m_v2_r34_aug10_best.pt" if seed == 42 else f"m_v2_r34_aug10_s{seed}_best.pt")
    return {
        "tag": f"legacy_ref_s{seed}", "val_p": pv, "val_y": yv, "val_groups": groups,
        "test_p": pt, "test_y": yt, "ph2_p": php, "ph2_y": pe[f"PH2_{seed}_y"],
        "d7_p": d7p, "d7_y": pe[f"Derm7pt_{seed}_y"],
        "ckpt": str(cpath), "ckpt_kind": "anchored4", "metrics_json": str(RES_OLD / f"ablation_{tname}.json"),
    }


def family_mean_arrays(runs: list[dict]) -> dict:
    """将多个 run（同尺寸同测试集顺序）按概率平均合并为单个代表性概率矩阵。"""
    out = {}
    for k in ("val_p", "test_p", "ph2_p", "d7_p"):
        out[k] = np.mean([r[k] for r in runs], axis=0)
    for k in ("val_y", "val_groups", "test_y", "ph2_y", "d7_y"):
        ref = runs[0][k]
        for r in runs[1:]:
            assert np.array_equal(ref, r[k]), f"label/group mismatch across runs for {k}"
        out[k] = ref
    return out


def get_families(available_only: bool = True) -> dict:
    """定义全部预注册模型家族；available_only=True 时跳过尚未完成训练的新家族（保留 legacy 部分）。"""
    fams = {}

    def add(name, label, kind, runs, note=""):
        if not runs:
            return
        fams[name] = {"name": name, "label": label, "kind": kind, "runs": runs, "note": note,
                      "seed_metrics_tags": [r["tag"] for r in runs]}

    def multi_single(name, label, tags):
        have = [t for t in tags if (RES_NEW / f"metrics_{t}.json").exists()]
        if (not available_only) or len(have) == len(tags):
            if have:
                add(name, label, "multi_seed_single", [load_new_single_or_ens(t) for t in have])

    multi_single("M0_CE", "M0: single model, cross-entropy (ResNet-34, base aug)", [f"m0_s{s}" for s in (42, 43, 44)])
    multi_single("M1_CB", "M1: single model + CB loss (ResNet-34, base aug)", [f"unbase_s{s}" for s in (42, 43, 44)])

    # 无锚定 4 模型普通集成（4 seeds 42-45 概率平均，对应 4 专家规模）
    if (not available_only) or all((RES_NEW / f"metrics_unbase_s{s}.json").exists() for s in (42, 43, 44, 45)):
        runs = [load_new_single_or_ens(f"unbase_s{s}") for s in (42, 43, 44, 45)]
        add("unanchored4_base", "Unanchored 4-model ensemble (CB loss, base aug)", "fixed_4model_ensemble", runs,
            note="probability average of four independently shuffled single models (seeds 42-45); 4 constituent single models also summarize M1")

    # 历史 M2（原子域选模）3 个 seed（42 历史 + 43/44 新跑）
    m2b_runs = []
    if not available_only or True:
        m2b_runs.append(load_legacy_m2_base_s42())
        for s in (43, 44):
            fjson = RES_NEW / f"metrics_m2base_subval_s{s}.json"
            if fjson.exists():
                m2b_runs.append(load_new_anchored(f"m2base_subval_s{s}"))
        if m2b_runs:
            add("M2_base", "M2: four subdomain-anchored experts (base aug, 5 epochs)", "multi_seed_ensemble", m2b_runs,
                note=f"n_seeds_available={len(m2b_runs)}; per-subdomain validation checkpoint selection")

    # 子域均匀采样单模型
    multi_single("subbal_base", "Single model with uniform subdomain sampling + CB (base aug, seed 42)", ["subbal5_s42"])
    multi_single("subbal_ref", "Single model with uniform subdomain sampling + CB (RandAugment, 10 ep)", [f"subbal10_s{s}" for s in (42, 43, 44)])

    multi_single("ref_single", "Single model + CB + RandAugment, 10 epochs (unanchored)", [f"unref_s{s}" for s in (42, 43, 44)])
    if (not available_only) or all((RES_NEW / f"metrics_unref_s{s}.json").exists() for s in (42, 43, 44, 45)):
        add("unanchored4_ref", "Unanchored 4-model ensemble (CB + RandAugment, 10 ep)", "fixed_4model_ensemble",
            [load_new_single_or_ens(f"unref_s{s}") for s in (42, 43, 44, 45)])

    # 历史 refined 锚定集成（原子域选模）3 个 seed（全部已有）
    add("M2_ref_subval", "Anchored ensemble (RandAugment, 10 ep, per-subdomain ckpt sel.)", "multi_seed_ensemble",
        [load_legacy_ref_seed(s) for s in (42, 43, 44)])

    # 新 refined 锚定集成（统一全量源 val 选模）3 个 seed
    multi_single("M2_ref_fullval", "Anchored ensemble (RandAugment, 10 ep, full-val ckpt sel.)", [f"m2r_fullval_s{s}" for s in (42, 43, 44)])
    # 把 multi_single 对 anchored 的 ckpt 信息修正
    if "M2_ref_fullval" in fams:
        for r in fams["M2_ref_fullval"]["runs"]:
            t = r["tag"]
            r["ckpt"] = [str(RES_NEW / f"ckpt_{t}_expert{k}_best.pt") for k in range(4)]
            r["ckpt_kind"] = "anchored4"
        fams["M2_ref_fullval"]["kind"] = "multi_seed_ensemble"

    multi_single("MixStyle", "MixStyle single model (CB loss, RandAugment, 10 ep)", [f"mix_s{s}" for s in (42, 43, 44)])
    multi_single("GroupDRO", "GroupDRO (subdomain groups, CB loss, RandAugment, 10 ep)", [f"gdro_s{s}" for s in (42, 43, 44)])
    multi_single("DANN", "Domain-adversarial training (GRL across subdomains, CB loss)", [f"dann_s{s}" for s in (42, 43, 44)])

    multi_single("head_standard", "Single model with standard (non-L2-norm) linear head", [f"headstd_ref_s{s}" for s in (42, 43, 44)])
    multi_single("head_temp", "Single model with cosine head + learnable temperature", [f"headtemp_ref_s{s}" for s in (42, 43, 44)])

    return fams
