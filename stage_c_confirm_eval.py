# -*- coding: utf-8 -*-
"""Stage C：冻结后一次性终局确认与全套统计表生成（仅在 protocol_frozen.json 存在后运行）。

严格保障：
1. 若 protocol_frozen.json 不存在，拒绝运行。
2. 确认池（11,233 张）标签指标若已存在 final_results_summary.json，则默认拒绝重跑（防止二次查看后挑选）。
3. 确认池推理只运行一次，原始概率缓存到 confirm_probs_cache.npz（供生成图表/重排 CSV 时无需重算）。
4. 所有主校准器参数在源验证集概率上拟合；外部测试集（11,233 确认池、3,092、PH2、Derm7pt）只用于评估。
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from scipy.special import softmax
from sklearn.metrics import roc_auc_score

from common import load_json, dump_json, compute_metrics, expected_calibration_error, risk_coverage
from train_unified import NetR34, AnchoredWrapper, RecDataset, build_transforms, SUB_NAMES, build_sub_map
from model_families_v3 import get_families, family_mean_arrays, RES_NEW, HERE
from calibration_lib import fit_source_only, apply_params, fit_legacy_greedy_bdc, fit_saerens_em
from stats_bootstrap import paired_bootstrap_fast, single_bootstrap_fast

CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC"]


def full_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    m = compute_metrics(y, p)
    m["ece"] = float(expected_calibration_error(y, p))
    m["aurc"] = float(np.mean([r["risk"] for r in risk_coverage(y, p)]))
    m["mean_confidence"] = float(np.asarray(p).max(axis=1).mean())
    m["conf_minus_acc"] = float(m["mean_confidence"] - m["accuracy"])
    # Wilson 95% CI for each class recall (sensitivity)
    from scipy.stats import norm
    z = 1.959963984540054
    y_pred = p.argmax(axis=1)
    for c, name in enumerate(CLASSES):
        n_c = int((y == c).sum())
        if n_c > 0:
            k = int((y_pred[y == c] == c).sum())
            ph = k / n_c
            denom = 1.0 + z * z / n_c
            center = (ph + z * z / (2 * n_c)) / denom
            half = z * math.sqrt(ph * (1 - ph) / n_c + z * z / (4 * n_c * n_c)) / denom
            m[f"sens_ci95_{name}"] = [float(max(0.0, center - half)), float(min(1.0, center + half))]
    return m


def fmt_ms(sd_dict_list, key, decimals=4):
    vals = [d[key] for d in sd_dict_list if key in d and d[key] is not None]
    if not vals:
        return "NA"
    if len(vals) == 1:
        return f"{vals[0]:.{decimals}f}"
    return f"{np.mean(vals):.{decimals}f} ± {np.std(vals, ddof=1):.{decimals}f}"


@torch.no_grad()
def run_inference_on_records(ckpts, ckpt_kind, head, model_type, recs, device):
    tf_ev = build_transforms("base")[1]
    dl = DataLoader(RecDataset(recs, tf_ev, build_sub_map()), batch_size=32, shuffle=False, num_workers=0)
    if ckpt_kind == "single":
        net = NetR34(model_type, head).to(device)
        net.load_state_dict(torch.load(ckpts, map_location="cpu"), strict=True)
        net.eval()
        P, Y = [], []
        for x, y, _ in dl:
            P.append(torch.softmax(net(x.to(device)), -1).cpu().numpy())
            Y.append(y.numpy())
        return np.vstack(P).astype(np.float32), np.concatenate(Y)
    else:
        model = AnchoredWrapper([NetR34(model_type, head).to(device) for _ in range(4)]).to(device)
        if isinstance(ckpts, (list, tuple)):
            for k, ck in enumerate(ckpts):
                model.experts[k].load_state_dict(torch.load(ck, map_location="cpu"), strict=True)
        else:
            sd_all = torch.load(ckpts, map_location="cpu")
            clean = {k: v for k, v in sd_all.items() if k in model.state_dict()}
            model.load_state_dict(clean, strict=True)
        model.eval()
        P, Y = [], []
        for x, y, _ in dl:
            z = model.view_logits(x.to(device))
            P.append(torch.softmax(z, -1).mean(1).cpu().numpy())
            Y.append(y.numpy())
        return np.vstack(P).astype(np.float32), np.concatenate(Y)


@torch.no_grad()
def edl_logits_for_ckpts(ckpts, recs, device):
    tf_ev = build_transforms("base")[1]
    dl = DataLoader(RecDataset(recs, tf_ev, build_sub_map()), batch_size=32, shuffle=False, num_workers=0)
    nets = []
    for ck in ckpts:
        n = NetR34("resnet34", "l2norm").to(device)
        n.load_state_dict(torch.load(ck, map_location="cpu"), strict=True)
        n.eval()
        nets.append(n)
    Z = []
    for x, y, _ in dl:
        Z.append(torch.stack([n(x.to(device)) for n in nets], dim=1).cpu().numpy())  # (B, 4, 7)
    return np.concatenate(Z, axis=0)  # (N, 4, 7)


def dem_pignistic_from_evidence(E_discounted: np.ndarray) -> np.ndarray:
    """E_discounted: (N, K, C) 折扣后的证据。返回 Dempster 组合后的 pignistic 概率。"""
    K, C = E_discounted.shape[1], E_discounted.shape[2]
    S = E_discounted.sum(axis=-1, keepdims=True) + C  # (N, K, 1)
    B = E_discounted / np.maximum(S, 1e-12)
    U = C / np.maximum(S[:, :, 0], 1e-12)  # (N, K)
    b = B[:, 0, :].copy()
    u = U[:, 0].copy()
    for k in range(1, K):
        bk, uk = B[:, k, :], U[:, k]
        non_c = (b * bk).sum(1) + u * bk.sum(1) + uk * b.sum(1) + u * uk
        den = np.maximum(non_c, 1e-12)[:, None]
        b = (b * bk + b * uk[:, None] + u[:, None] * bk) / den
        u = (u * uk) / den[:, 0]
    p = b + u[:, None] / C
    return p / p.sum(axis=1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Use cached confirm probabilities instead of GPU inference (for table regeneration)")
    ap.add_argument("--skip-exists-guard", action="store_true", help="Internal flag for regenerating CSV tables from cached probabilities without new confirm evaluation")
    args = ap.parse_args()

    frozen_path = RES_NEW / "protocol_frozen.json"
    if not frozen_path.exists():
        raise RuntimeError("Refusing Stage C: protocol_frozen.json does not exist (protocol not frozen).")
    summary_path = RES_NEW / "final_results_summary.json"
    cache_path = RES_NEW / "confirm_probs_cache.npz"

    if summary_path.exists() and not (args.dry_run or args.skip_exists_guard):
        raise RuntimeError("Refusing Stage C: final_results_summary.json already exists. Confirmatory pool has already been evaluated once.")

    frozen = load_json(frozen_path)
    primary_cal = frozen["primary_calibration_method"]
    pi_train = np.array(frozen["pi_train_source"], dtype=np.float64)
    fr = load_json(HERE / "data/splits/frozen_splits.json")

    # Confirm records in exact order of confirm_keep_ids
    zc = np.load(RES_NEW / "confirm_split_arrays.npz")
    keep_ids = [str(x) for x in zc["confirm_keep_ids"]]
    rec_map = {r["image_id"]: r for r in fr["ISIC2019_excl_HAM"]["train"]}
    confirm_recs = [rec_map[i] for i in keep_ids]
    confirm_y_true = np.array([r["label_id"] for r in confirm_recs], dtype=int)
    confirm_groups = zc["confirm_refined_groups"]
    assert len(confirm_groups) == len(confirm_recs)

    # old test refined groups (aligned with frozen ISIC2019_excl_HAM val order)
    old_test_groups_refined = zc["old_test_refined_groups"]
    old_test_groups_meta = np.array([r["group"] for r in fr["ISIC2019_excl_HAM"]["val"]])
    ph2_recs = [r for r in load_json(HERE / "data/splits/external_ph2.json") if r["label_id"] >= 0]
    d7_recs = [r for r in load_json(HERE / "data/splits/external_derm7pt.json") if r["label_id"] >= 0]
    ph2_groups = np.array([r["group"] for r in ph2_recs])
    d7_groups = np.array([r["group"] for r in d7_recs])

    fams = get_families(available_only=True)
    # Verify frozen family tags still available (allow extra check)
    print(f"[stage C] loaded {len(fams)} families; primary calibration = {primary_cal}", flush=True)

    # ---- C1: confirm pool inference (once, cached) ----
    all_confirm_p = {}
    if cache_path.exists():
        zcache = np.load(cache_path)
        for k in zcache.files:
            if k.startswith("P__"):
                all_confirm_p[k[3:]] = zcache[k]
        cached_confirm_y = zcache["confirm_y"]
        assert np.array_equal(cached_confirm_y, confirm_y_true), "confirm_y mismatch in cache!"
        print(f"[stage C] loaded cached confirm probabilities for {len(all_confirm_p)} run tags", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    needed_runs = {}
    for fname, f in fams.items():
        for r in f["runs"]:
            needed_runs[r["tag"]] = r
    missing_tags = [t for t in needed_runs if t not in all_confirm_p]
    if missing_tags:
        print(f"[stage C] running confirm inference for {len(missing_tags)} model runs (one-time)...", flush=True)
        for i, t in enumerate(missing_tags):
            r = needed_runs[t]
            head = "l2norm"; mtype = "resnet34"
            mj = r.get("metrics_json")
            if mj and Path(mj).exists():
                try:
                    mj_d = load_json(mj)
                    if "args" in mj_d:
                        head = mj_d["args"].get("head", "l2norm")
                        mtype = mj_d["args"].get("model_type", "resnet34")
                except Exception:
                    pass
            pc, yc = run_inference_on_records(r["ckpt"], r["ckpt_kind"], head, mtype, confirm_recs, device)
            assert np.array_equal(yc, confirm_y_true), f"confirm inference label mismatch for {t}"
            all_confirm_p[t] = pc
            print(f"  [{i+1}/{len(missing_tags)}] inferred {t} on confirm pool", flush=True)
        save_dict = {f"P__{k}": v for k, v in all_confirm_p.items()}
        save_dict["confirm_y"] = confirm_y_true
        np.savez_compressed(cache_path, **save_dict)
        print(f"[stage C] cached confirm probabilities -> {cache_path}", flush=True)

    # ---- C2: fit source-only calibrations on source val, evaluate everywhere ----
    t_cal_start = time.time()
    eval_sets = {
        "confirm": (confirm_y_true, confirm_groups),
        "test3092": (np.array([r["label_id"] for r in fr["ISIC2019_excl_HAM"]["val"]]), old_test_groups_refined),
        "ph2": (np.array([r["label_id"] for r in ph2_recs]), ph2_groups),
        "d7": (np.array([r["label_id"] for r in d7_recs]), d7_groups),
    }
    key_map = {"confirm": "confirm_p", "test3092": "test_p", "ph2": "ph2_p", "d7": "d7_p"}

    source_only_methods = ["raw", "smooth_logb_cv", "prior_logit_tau", "temp_nll", "vector_scale_nll", "legacy_greedy_bdc"]

    # Cache fitted params per (family, cal_method) on family ensemble mean source val probs
    family_results = {}
    timing_records = {}

    for fname, f in fams.items():
        runs = f["runs"]
        ens = family_mean_arrays(runs)
        # mean source val probs
        pv = ens["val_p"]; yv = ens["val_y"]; vg = ens["val_groups"]

        # per-seed metrics (for multi-seed mean±SD) under raw and primary_cal
        per_seed_metrics = {m: {sk: [] for sk in eval_sets} for m in ("raw", primary_cal)}
        for r in runs:
            # raw (keys aligned via key_map: confirm -> confirm_p, test3092 -> test_p, ph2 -> ph2_p, d7 -> d7_p)
            ps = {"confirm_p": all_confirm_p[r["tag"]], "test_p": r["test_p"], "ph2_p": r["ph2_p"], "d7_p": r["d7_p"]}
            for sk in eval_sets:
                yk = eval_sets[sk][0]
                per_seed_metrics["raw"][sk].append(full_metrics(yk, ps[key_map[sk]]))
            # primary cal fitted on this seed's own source val
            par_s = fit_source_only(primary_cal, r["val_p"], r["val_y"], r["val_groups"], pi_train)
            ps_c = {k: apply_params(par_s, v) for k, v in ps.items()}
            for sk in eval_sets:
                yk = eval_sets[sk][0]
                per_seed_metrics[primary_cal][sk].append(full_metrics(yk, ps_c[key_map[sk]]))

        # fitted calibrators on family ensemble-mean source val probs
        cal_params = {}
        for m in source_only_methods:
            t0 = time.time()
            cal_params[m] = fit_source_only(m, pv, yv, vg, pi_train)
            timing_records[f"{fname}__{m}"] = time.time() - t0

        ens_ps = {"confirm_p": np.mean([all_confirm_p[r["tag"]] for r in runs], axis=0),
                  "test_p": ens["test_p"], "ph2_p": ens["ph2_p"], "d7_p": ens["d7_p"]}

        family_results[fname] = {
            "label": f["label"], "kind": f["kind"], "n_seeds": len(runs),
            "run_tags": [r["tag"] for r in runs], "note": f["note"],
            "ensemble_cal_params": cal_params,
            "ensemble_probs_by_method": {},
            "per_seed_metrics": per_seed_metrics,
            "metrics_by_method": {},
        }

        for m in source_only_methods + ["saerens_em"]:
            mp = {}
            met_out = {}
            for sk in eval_sets:
                pk = key_map[sk]
                yk = eval_sets[sk][0]
                if m == "saerens_em":
                    par = fit_saerens_em(ens_ps[pk], pi_train)
                    q = apply_params(par, ens_ps[pk])
                else:
                    q = apply_params(cal_params[m], ens_ps[pk])
                mp[sk] = q
                met_out[sk] = full_metrics(yk, q)
            family_results[fname]["ensemble_probs_by_method"][m] = mp
            family_results[fname]["metrics_by_method"][m] = met_out

    print(f"[stage C] source-val calibrations fitted & evaluated in {(time.time()-t_cal_start)/60:.1f} min", flush=True)

    # ---- C3: cluster bootstrap for key comparisons ----
    print("[stage C] running cluster bootstrap comparisons...", flush=True)
    boot_results = {"confirm": {}, "test3092": {}, "ph2": {}, "d7": {}}
    single_ci = {fname: {m: {} for m in list(source_only_methods) + ["saerens_em"]} for fname in family_results}
    fam_names = list(fams.keys())

    # primary comparisons list
    comp_pairs = [
        ("M1_CB", "M0_CE", "M1 - M0 (CB loss gain, raw)"),
        ("M2_base", "M1_CB", "M2 base - M1 (anchoring vs single CB, raw)"),
        ("unanchored4_base", "M1_CB", "Unanchored4 base - M1 (pure ensemble gain, raw)"),
        ("M2_base", "unanchored4_base", "M2 base - unanchored4 base (anchoring net of ensemble)"),
        ("M2_base", "subbal_base", "M2 base - subdomain-uniform single (base)"),
        ("ref_single", "M1_CB", "Refined single - base single (recipe refinement)"),
        ("unanchored4_ref", "ref_single", "Unanchored4 ref - single ref (ensembling gain)"),
        ("M2_ref_fullval", "unanchored4_ref", "Anchored ref (full-val ckpt) - unanchored4 ref"),
        ("M2_ref_subval", "unanchored4_ref", "Anchored ref (sub-val ckpt) - unanchored4 ref"),
        ("M2_ref_fullval", "subbal_ref", "Anchored ref - subdomain-uniform single ref"),
        ("subbal_ref", "ref_single", "Subdomain-uniform single - standard single (ref)"),
        ("MixStyle", "ref_single", "MixStyle - single ref"),
        ("GroupDRO", "MixStyle", "GroupDRO - MixStyle"),
        ("DANN", "MixStyle", "DANN - MixStyle"),
        ("M2_ref_fullval", "MixStyle", "Anchored ref (full-val) - MixStyle"),
        ("M2_ref_subval", "MixStyle", "Anchored ref (sub-val) - MixStyle"),
        ("unanchored4_ref", "MixStyle", "Unanchored4 ref - MixStyle"),
        ("head_standard", "ref_single", "Standard head - L2-norm head (ref)"),
        ("head_temp", "ref_single", "Cosine temp head - L2-norm head (ref)"),
    ]
    for sk in ("confirm", "test3092", "ph2", "d7"):
        B_sk = 10000
        for sk_set in ("raw", "primary"):
            mname = "raw" if sk_set == "raw" else primary_cal
            for a, b, desc in comp_pairs:
                if a not in family_results or b not in family_results:
                    continue
                pa = family_results[a]["ensemble_probs_by_method"][mname][sk]
                pb = family_results[b]["ensemble_probs_by_method"][mname][sk]
                yk, gk = eval_sets[sk]
                seed = 101 if sk == "confirm" else 202
                boot_results[sk][f"{desc} [{mname}]"] = paired_bootstrap_fast(pa, pb, yk, gk, metrics=("bacc", "macro_f1"), B=B_sk, seed=seed)
        # all source-only calibration vs raw on each family (for all 4 external sets)
        src_cals = ["smooth_logb_cv", "prior_logit_tau", "temp_nll", "vector_scale_nll", "legacy_greedy_bdc"]
        for i_f, fname in enumerate(fam_names):
            yk, gk = eval_sets[sk]
            for j_m, mname in enumerate(src_cals):
                pa = family_results[fname]["ensemble_probs_by_method"][mname][sk]
                pb = family_results[fname]["ensemble_probs_by_method"]["raw"][sk]
                seed = (303 if sk == "confirm" else 404) + 17 * i_f + 101 * j_m
                boot_results[sk][f"{fname}: {mname} - raw"] = paired_bootstrap_fast(pa, pb, yk, gk, metrics=("bacc", "macro_f1"), B=B_sk, seed=seed)
            # key calibration head-to-head comparisons vs primary_cal and vs prior_logit_tau
            for m_other in ("smooth_logb_cv", "prior_logit_tau", "temp_nll"):
                if m_other == primary_cal:
                    continue
                pa = family_results[fname]["ensemble_probs_by_method"][primary_cal][sk]
                pb = family_results[fname]["ensemble_probs_by_method"][m_other][sk]
                boot_results[sk][f"{fname}: {primary_cal} - {m_other}"] = paired_bootstrap_fast(pa, pb, yk, gk, metrics=("bacc", "macro_f1"), B=B_sk, seed=900 + 13 * i_f)
        # uncalibrated MixStyle vs other uncalibrated families for cross-dataset checks (all sets)
        for fname in fam_names:
            if fname == "MixStyle" or "MixStyle" not in family_results:
                continue
            pa = family_results[fname]["ensemble_probs_by_method"]["raw"][sk]
            pb = family_results["MixStyle"]["ensemble_probs_by_method"]["raw"][sk]
            boot_results[sk][f"{fname} - MixStyle [raw]"] = paired_bootstrap_fast(pa, pb, yk, gk, metrics=("bacc", "macro_f1"), B=B_sk, seed=1201 + 7 * i_f)

    # Single-estimate cluster bootstrap CIs for bacc and macro-F1 (confirm, test3092, ph2, d7)
    print("[stage C] computing single-estimate cluster bootstrap CIs...", flush=True)
    for fname, fr_obj in family_results.items():
        for mname in source_only_methods + ["saerens_em"]:
            for sk in ("confirm", "test3092", "ph2", "d7"):
                pa = fr_obj["ensemble_probs_by_method"][mname][sk]
                yk, gk = eval_sets[sk]
                B_single = 5000 if sk == "confirm" else 3000
                seed_s = 5501 + (0 if sk == "confirm" else (100 if sk == "test3092" else (200 if sk == "ph2" else 300))) + abs(sum(ord(ch) for ch in fname)) + abs(sum(ord(ch) for ch in mname))
                single_ci[fname][mname][sk] = single_bootstrap_fast(pa, yk, groups=gk, metrics=("bacc", "macro_f1"), B=B_single, seed=seed_s)

    # incremental persistence of completed bootstrap results (resilience against unrelated downstream failures)
    dump_json({"boot_results": boot_results, "single_ci": single_ci}, RES_NEW / "_stage_c_bootstrap_partial.json")

    # legacy greedy BDC class-order sensitivity (50 orders)
    order_sens = {}
    rng = np.random.default_rng(2026)
    for fname in ("M2_ref_fullval", "MixStyle", "M2_ref_subval"):
        if fname not in family_results:
            continue
        # refit per order on family ensemble mean val probs
        # Need raw val_p: family_results doesn't store raw probs separately from ensemble_probs_by_method['raw']
        for sk in ("confirm", "test3092"):
            order_sens.setdefault(fname, {}).setdefault(sk, [])
        # compute raw test bacc from saved probs
        pv = np.mean([r["val_p"] for r in fams[fname]["runs"]], axis=0)
        yv = fams[fname]["runs"][0]["val_y"]
        raw_c = family_results[fname]["ensemble_probs_by_method"]["raw"]["confirm"]
        raw_t = family_results[fname]["ensemble_probs_by_method"]["raw"]["test3092"]
        bc = []
        bt = []
        bc_gains = []
        bt_gains = []
        for i in range(50):
            order = rng.permutation(7)
            par = fit_legacy_greedy_bdc(pv, yv, order=order)
            bc.append(compute_metrics(eval_sets["confirm"][0], apply_params(par, raw_c))["balanced_accuracy"])
            bt.append(compute_metrics(eval_sets["test3092"][0], apply_params(par, raw_t))["balanced_accuracy"])
            bc_gains.append(bc[-1] - compute_metrics(eval_sets["confirm"][0], raw_c)["balanced_accuracy"])
            bt_gains.append(bt[-1] - compute_metrics(eval_sets["test3092"][0], raw_t)["balanced_accuracy"])
        order_sens[fname] = {
            "confirm_bacc": {"mean": float(np.mean(bc)), "sd": float(np.std(bc, ddof=1)), "min": float(np.min(bc)), "max": float(np.max(bc)), "mean_gain": float(np.mean(bc_gains)), "frac_positive_gain": float(np.mean(np.array(bc_gains) > 0))},
            "test3092_bacc": {"mean": float(np.mean(bt)), "sd": float(np.std(bt, ddof=1)), "min": float(np.min(bt)), "max": float(np.max(bt)), "mean_gain": float(np.mean(bt_gains)), "frac_positive_gain": float(np.mean(np.array(bt_gains) > 0))},
        }

    # PH2 label-space restricted diagnostic (softmax restricted to {MEL, NV})
    idx_mel, idx_nv = CLASSES.index("MEL"), CLASSES.index("NV")
    ph2_labelspace_diag = {}
    y_ph2 = eval_sets["ph2"][0]
    for fname, fr_obj in family_results.items():
        ph2_labelspace_diag[fname] = {}
        for mname in ("raw", primary_cal):
            q = fr_obj["ensemble_probs_by_method"][mname]["ph2"][:, [idx_mel, idx_nv]]
            q = q / q.sum(axis=1, keepdims=True)
            # 2-class metrics over original 7-vector with others zeroed
            q7 = np.zeros_like(fr_obj["ensemble_probs_by_method"][mname]["ph2"])
            q7[:, idx_mel] = q[:, 0]; q7[:, idx_nv] = q[:, 1]
            m2 = compute_metrics(y_ph2, q7)
            m2["ece"] = float(expected_calibration_error(y_ph2, q7))
            ph2_labelspace_diag[fname][mname] = m2

    # EDL converged fusion analysis on same EDL weights
    edl_out = None
    edl_ck = RES_NEW / "ckpt_edl_conv_s42_expert0_best.pt"
    if edl_ck.exists():
        print("[stage C] evaluating converged EDL fusion rules on the same EDL weights...", flush=True)
        ckpts = [str(RES_NEW / f"ckpt_edl_conv_s42_expert{k}_best.pt") for k in range(4)]
        fr_val_recs = fr["HAM10000"]["val"]
        z_v = edl_logits_for_ckpts(ckpts, fr_val_recs, device)   # (Nv, 4, 7)
        a_v = np.log1p(np.exp(z_v)) + 1.0
        pdir_v = a_v / a_v.sum(-1, keepdims=True)
        yv_arr = np.array([r["label_id"] for r in fr_val_recs])
        sub_map = build_sub_map()
        sub_names_arr = np.array([sub_map.get(r["image_id"], "") for r in fr_val_recs])
        rel = np.ones(4, dtype=float)
        for k in range(4):
            bs = []
            for s2 in SUB_NAMES:
                if s2 == SUB_NAMES[k]:
                    continue
                m = sub_names_arr == s2
                pr = pdir_v[m, k].argmax(1)
                y_sub = yv_arr[m]
                pres = np.unique(y_sub)
                vals_c = []
                for c in pres:
                    mc = (y_sub == c)
                    if mc.sum() > 0:
                        vals_c.append((pr[mc] == c).mean())
                bs.append(float(np.mean(vals_c)))
            rel[k] = float(np.mean(bs))

        edl_out = {"reliability": rel.tolist(), "sets": {}}
        e_sets = {}
        for sk, recs in (("confirm", confirm_recs), ("test3092", fr["ISIC2019_excl_HAM"]["val"]), ("ph2", ph2_recs), ("d7", d7_recs)):
            z_t = edl_logits_for_ckpts(ckpts, recs, device)
            a_t = np.log1p(np.exp(z_t)) + 1.0  # Dirichlet alpha (N,4,7)
            e_t = a_t - 1.0
            pdir_t = a_t / a_t.sum(-1, keepdims=True)
            yk, gk = eval_sets[sk]

            # 1) Dirichlet predictive probability averaging
            fus_prob = pdir_t.mean(axis=1)
            # 2) evidence summation undiscounted: alpha_tot = sum_k e_k + 1
            at1 = e_t.sum(axis=1) + 1.0
            fus_ev1 = at1 / at1.sum(-1, keepdims=True)
            # 3) reliability-discounted evidence summation
            at2 = (e_t * rel[None, :, None]).sum(axis=1) + 1.0
            fus_ev_rel = at2 / at2.sum(-1, keepdims=True)
            # 4) Dempster pignistic on reliability-discounted evidence
            fus_demp = dem_pignistic_from_evidence(e_t * rel[None, :, None])

            rules = {"prob_avg_dirichlet": fus_prob, "evidence_sum": fus_ev1,
                     "evidence_sum_discount": fus_ev_rel, "dempster_pignistic": fus_demp}
            edl_out["sets"][sk] = {rn: full_metrics(yk, q) for rn, q in rules.items()}
            # paired bootstrap vs prob_avg_dirichlet
            e_comp = {}
            for rn in ("evidence_sum", "evidence_sum_discount", "dempster_pignistic"):
                e_comp[f"{rn}_vs_prob_avg"] = paired_bootstrap_fast(rules[rn], fus_prob, yk, gk, B=10000, seed=777)
            edl_out["sets"][sk]["bootstrap_vs_prob_avg"] = e_comp

    # leak control summary
    leak_summary = []
    for s in (42, 43, 44):
        p_lk = RES_NEW / f"metrics_leak_fix_s{s}.json"
        if p_lk.exists():
            d = load_json(p_lk)
            leak_summary.append({
                "tag": d["cfg"], "train_n": d["train_n"], "val_same_n": d["val_same_n"], "val_unseen_n": d["val_unseen_n"],
                "same_lesion": d["same_lesion_eval"], "unseen_lesion": d["unseen_lesion_eval"], "common_test": d["common_test"],
            })

    # inference timing benchmark on GPU (clean timing on common test subset)
    timing_bench = {}
    if device.type == "cuda":
        bench_recs = fr["ISIC2019_excl_HAM"]["val"][:1024]
        tf_ev = build_transforms("base")[1]
        dl_b = DataLoader(RecDataset(bench_recs, tf_ev, build_sub_map()), batch_size=32, shuffle=False, num_workers=0)
        # single model timing
        s_tag = "unref_s42" if (RES_NEW / "ckpt_unref_s42_best.pt").exists() else None
        if s_tag:
            net = NetR34("resnet34", "l2norm").to(device)
            net.load_state_dict(torch.load(RES_NEW / f"ckpt_{s_tag}_best.pt", map_location="cpu"))
            net.eval()
            with torch.no_grad():
                for x, _, _ in dl_b: net(x.to(device))  # warmup
            torch.cuda.synchronize(); t0 = time.time()
            with torch.no_grad():
                for x, _, _ in dl_b: net(x.to(device))
            torch.cuda.synchronize()
            timing_bench["single_resnet34_ms_per_image"] = (time.time() - t0) / len(bench_recs) * 1000.0
        # 4-expert timing
        a_tag = "m2r_fullval_s42" if (RES_NEW / "ckpt_m2r_fullval_s42_expert0_best.pt").exists() else None
        if a_tag:
            model = AnchoredWrapper([NetR34("resnet34", "l2norm").to(device) for _ in range(4)])
            for k in range(4):
                model.experts[k].load_state_dict(torch.load(RES_NEW / f"ckpt_{a_tag}_expert{k}_best.pt", map_location="cpu"))
            model.eval()
            with torch.no_grad():
                for x, _, _ in dl_b: model.view_logits(x.to(device))
            torch.cuda.synchronize(); t0 = time.time()
            with torch.no_grad():
                for x, _, _ in dl_b: model.view_logits(x.to(device))
            torch.cuda.synchronize()
            dt4 = time.time() - t0
            timing_bench["anchored4_ms_per_image"] = dt4 / len(bench_recs) * 1000.0
            timing_bench["cross12_estimated_ms_per_image"] = timing_bench["anchored4_ms_per_image"] * 3.0

    # ---- C4: write tidy CSV tables & summary markdown ----
    tables_dir = RES_NEW / "tables_v3"
    tables_dir.mkdir(parents=True, exist_ok=True)

    def write_csv(name, rows, cols):
        with open(tables_dir / f"{name}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow(r)

    # Table A: all families x raw/primary across all 4 external sets (ensemble-level metrics + per-seed mean±SD string)
    rows_all = []
    for fname, fr_obj in family_results.items():
        for mname in ("raw", primary_cal):
            for sk in ("confirm", "test3092", "ph2", "d7"):
                m = fr_obj["metrics_by_method"][mname][sk]
                row = {
                    "family": fname, "label": fr_obj["label"], "method": mname, "n_seeds": fr_obj["n_seeds"],
                    "eval_set": sk, "n": m["n"],
                    "bacc": round(m["balanced_accuracy"], 4), "macro_f1": round(m["macro_f1"], 4),
                    "macro_precision": round(m["macro_precision"], 4), "macro_auc": round(m.get("macro_auc", float("nan")), 4),
                    "ECE": round(m["ece"], 4), "AURC": round(m["aurc"], 4),
                    "per_seed_bacc_mean_sd": fmt_ms(fr_obj["per_seed_metrics"][mname][sk], "balanced_accuracy"),
                    "per_seed_f1_mean_sd": fmt_ms(fr_obj["per_seed_metrics"][mname][sk], "macro_f1"),
                    "per_seed_auc_mean_sd": fmt_ms(fr_obj["per_seed_metrics"][mname][sk], "macro_auc"),
                    "per_seed_ece_mean_sd": fmt_ms(fr_obj["per_seed_metrics"][mname][sk], "ece"),
                }
                if fname in single_ci and mname in single_ci[fname]:
                    bci = single_ci[fname][mname][sk]["bacc"]
                    fci = single_ci[fname][mname][sk]["macro_f1"]
                    row["bacc_ci95"] = f"[{bci['ci95_low']:.4f}, {bci['ci95_high']:.4f}]"
                    row["macro_f1_ci95"] = f"[{fci['ci95_low']:.4f}, {fci['ci95_high']:.4f}]"
                for cn in CLASSES:
                    if f"sens_{cn}" in m:
                        row[f"sens_{cn}"] = round(m[f"sens_{cn}"], 4)
                        row[f"prec_{cn}"] = round(m[f"prec_{cn}"], 4) if m.get(f"prec_{cn}") is not None else 0.0
                rows_all.append(row)
    write_csv("table_families_all_sets", rows_all, list(rows_all[0].keys()))

    # Table B: calibration methods comparison on selected families (all external sets)
    rows_cal = []
    for fname, fr_obj in family_results.items():
        for mname in source_only_methods + ["saerens_em"]:
            for sk in ("confirm", "test3092", "ph2", "d7"):
                m = fr_obj["metrics_by_method"][mname][sk]
                rows_cal.append({
                    "family": fname, "method": mname + ("†" if mname == "saerens_em" else ""), "set": sk, "n": m["n"],
                    "bacc": round(m["balanced_accuracy"], 4), "macro_f1": round(m["macro_f1"], 4),
                    "macro_auc": round(m.get("macro_auc", float("nan")), 4), "ECE": round(m["ece"], 4), "AURC": round(m["aurc"], 4),
                })
    write_csv("table_calibrations", rows_cal, ["family", "method", "set", "n", "bacc", "macro_f1", "macro_auc", "ECE", "AURC"])

    # Table C: bootstrap comparisons tidy rows
    rows_bt = []
    for sk, dmap in boot_results.items():
        for comp_name, md in dmap.items():
            for mname in ("bacc", "macro_f1"):
                if mname not in md:
                    continue
                v = md[mname]
                rows_bt.append({
                    "set": sk, "comparison": comp_name, "metric": mname,
                    "diff": round(v["diff"], 4), "ci_low": round(v["ci95_low"], 4), "ci_high": round(v["ci95_high"], 4),
                    "p": round(v["p_two_sided"], 4), "B": v["B"], "unit": v["resample_unit"],
                })
    write_csv("table_bootstrap", rows_bt, ["set", "comparison", "metric", "diff", "ci_low", "ci_high", "p", "B", "unit"])

    # Table D: per-class sensitivity & precision on confirm and test3092 for key methods (raw, primary)
    rows_pc = []
    for fname, fr_obj in family_results.items():
        for mname in ("raw", primary_cal):
            for sk in ("confirm", "test3092", "ph2", "d7"):
                m = fr_obj["metrics_by_method"][mname][sk]
                for cn in CLASSES:
                    if f"sens_{cn}" in m:
                        ci = m.get(f"sens_ci95_{cn}", [None, None])
                        rows_pc.append({
                            "family": fname, "method": mname, "set": sk, "class": cn,
                            "sensitivity": round(m[f"sens_{cn}"], 4),
                            "sens_ci_low": round(ci[0], 4) if ci[0] is not None else None,
                            "sens_ci_high": round(ci[1], 4) if ci[1] is not None else None,
                            "precision": round(m[f"prec_{cn}"], 4) if m.get(f"prec_{cn}") is not None else 0.0,
                        })
    write_csv("table_per_class", rows_pc, ["family", "method", "set", "class", "sensitivity", "sens_ci_low", "sens_ci_high", "precision"])

    # strip probability arrays before dumping summary JSON (keep summary manageable)
    for fname in family_results:
        family_results[fname]["single_ci"] = single_ci[fname]
    fam_json = {}
    for fname, fr_obj in family_results.items():
        d = {k: v for k, v in fr_obj.items() if k != "ensemble_probs_by_method"}
        fam_json[fname] = d

    summary = {
        "primary_calibration_method": primary_cal,
        "n_confirm_pool": int(len(confirm_y_true)),
        "n_confirm_clusters": int(len(np.unique(confirm_groups))),
        "n_test3092_refined_clusters": int(len(np.unique(old_test_groups_refined))),
        "eval_sets_meta": {k: {"n": len(v[0]), "class_counts": {CLASSES[c]: int((v[0] == c).sum()) for c in range(7) if (v[0] == c).sum() > 0}} for k, v in eval_sets.items()},
        "calibration_fit_times_sec_mean": {m: float(np.mean([v for k, v in timing_records.items() if k.endswith(f"__{m}")])) for m in source_only_methods},
        "inference_timing_benchmark": timing_bench,
        "families": fam_json,
        "bootstrap": boot_results,
        "legacy_bdc_order_sensitivity_50": order_sens,
        "ph2_label_space_diagnostic": ph2_labelspace_diag,
        "edl_fusion_on_converged_edl": edl_out,
        "leak_control": leak_summary,
        "stage_c_generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    dump_json(summary, summary_path)

    # Readable markdown summary for fast inspection
    md = []
    md.append(f"# BSPC v3 Final Verified Results Summary\n")
    md.append(f"- Generated: {summary['stage_c_generated_at']}\n")
    md.append(f"- Primary calibration (selected on source-val CV only): **{primary_cal}**\n")
    md.append(f"- Confirm pool: **n = {len(confirm_y_true)}** images, **{len(np.unique(confirm_groups))}** refined lesion clusters (never used in development).\n")
    md.append("\n## 1. Primary comparison: all families (raw vs primary calibration)\n")
    for sk, label in (("confirm", "Untouched confirmatory pool"), ("test3092", "Common external test (3,092)"), ("ph2", "PH2"), ("d7", "Derm7pt")):
        md.append(f"\n### {label}\n")
        md.append("| Family | Method | bacc (ens) | bacc per-seed mean±SD | macro-F1 (ens) | macro-F1 per-seed | macro-AUC | ECE | AURC |")
        md.append("|---|---|---|---|---|---|---|---|---|")
        for fname in fam_names:
            fr_obj = family_results[fname]
            for mname in ("raw", primary_cal):
                m = fr_obj["metrics_by_method"][mname][sk]
                md.append(f"| {fname} | {mname} | {m['balanced_accuracy']:.4f} | {fmt_ms(fr_obj['per_seed_metrics'][mname][sk], 'balanced_accuracy')} | {m['macro_f1']:.4f} | {fmt_ms(fr_obj['per_seed_metrics'][mname][sk], 'macro_f1')} | {m.get('macro_auc', float('nan')):.4f} | {m['ece']:.4f} | {m['aurc']:.4f} |")

    md.append("\n## 2. Calibration methods comparison on key families (bacc / macro-F1)\n")
    for fname in fam_names:
        md.append(f"\n### {fname}\n| Method | confirm bacc/F1 | 3,092 bacc/F1 | PH2 bacc/F1 | Derm7pt bacc/F1 |")
        md.append("|---|---|---|---|---|")
        for mname in source_only_methods + ["saerens_em"]:
            mm = family_results[fname]["metrics_by_method"][mname]
            lbl = mname + (" (transductive†)" if mname == "saerens_em" else "")
            md.append(f"| {lbl} | {mm['confirm']['balanced_accuracy']:.4f}/{mm['confirm']['macro_f1']:.4f} | {mm['test3092']['balanced_accuracy']:.4f}/{mm['test3092']['macro_f1']:.4f} | {mm['ph2']['balanced_accuracy']:.4f}/{mm['ph2']['macro_f1']:.4f} | {mm['d7']['balanced_accuracy']:.4f}/{mm['d7']['macro_f1']:.4f} |")

    md.append("\n## 3. Key cluster bootstrap results (bacc)\n")
    for sk in ("confirm", "test3092"):
        md.append(f"\n### Set: {sk}\n| Comparison | metric | diff | 95% CI | p |")
        md.append("|---|---|---|---|---|")
        for comp, mdv in boot_results[sk].items():
            if "bacc" in mdv:
                v = mdv["bacc"]
                md.append(f"| {comp} | bacc | {v['diff']:+.4f} | [{v['ci95_low']:+.4f}, {v['ci95_high']:+.4f}] | {v['p_two_sided']:.4f} |")

    md.append("\n## 4. Legacy greedy BDC class-order sensitivity (50 random orders)\n")
    md.append(json.dumps(order_sens, indent=2, ensure_ascii=False))
    md.append("\n## 5. PH2 label-space diagnostic (restricted to MEL/NV vs full 7-class)\n")
    for fname, dd in ph2_labelspace_diag.items():
        md.append(f"- {fname} raw: full7 bacc={family_results[fname]['metrics_by_method']['raw']['ph2']['balanced_accuracy']:.4f}, restricted bacc={dd['raw']['balanced_accuracy']:.4f} | {primary_cal}: full7 bacc={family_results[fname]['metrics_by_method'][primary_cal]['ph2']['balanced_accuracy']:.4f}, restricted bacc={dd[primary_cal]['balanced_accuracy']:.4f}")
    md.append("\n## 6. Leakage control (fixed model weights, last epoch)\n")
    for lk in leak_summary:
        md.append(f"- {lk['tag']}: train_n={lk['train_n']}, V_same(n={lk['val_same_n']}) bacc={lk['same_lesion']['balanced_accuracy']:.4f} vs V_unseen(n={lk['val_unseen_n']}) bacc={lk['unseen_lesion']['balanced_accuracy']:.4f} (inflation {lk['same_lesion']['balanced_accuracy'] - lk['unseen_lesion']['balanced_accuracy']:+.4f}); common test bacc={lk['common_test']['balanced_accuracy']:.4f}")
    md.append("\n## 7. Timing benchmark\n")
    md.append(json.dumps({**timing_bench, "calibration_fit_times_mean_sec": summary["calibration_fit_times_sec_mean"]}, indent=2))

    if edl_out is not None:
        md.append("\n## 8. Converged EDL fusion comparison on the SAME EDL weights\n")
        for sk in ("confirm", "test3092", "ph2", "d7"):
            md.append(f"\nSet: {sk} | rules:")
            for rn, m in edl_out["sets"][sk].items():
                if isinstance(m, dict) and "balanced_accuracy" in m:
                    md.append(f"- {rn}: bacc={m['balanced_accuracy']:.4f}, F1={m['macro_f1']:.4f}, AUC={m.get('macro_auc',0):.4f}, ECE={m['ece']:.4f}, AURC={m['aurc']:.4f}")
            for cmp_name, mdv in edl_out["sets"][sk]["bootstrap_vs_prob_avg"].items():
                v = mdv["bacc"]
                md.append(f"  - {cmp_name}: diff={v['diff']:+.4f} CI [{v['ci95_low']:+.4f},{v['ci95_high']:+.4f}] p={v['p_two_sided']:.4f}")

    (RES_NEW / "FINAL_RESULTS_SUMMARY.md").write_text("\n".join(md), encoding="utf-8")
    print(f"[stage C] ALL DONE -> {summary_path} and FINAL_RESULTS_SUMMARY.md", flush=True)


if __name__ == "__main__":
    main()
