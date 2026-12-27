# -*- coding: utf-8 -*-
"""Stage B：协议与校准方法冻结（严格只使用源验证集标签，绝不读取任何外部测试集标签指标）。

前置条件：protocol_plan_v3.json 中全部预注册训练项均已生成 metrics_*.json（队列完整成功）。
过程：
  1. 在 4 个预注册参考模型家族（ref_single、M2_ref_subval、M2_ref_fullval、MixStyle）的源验证集平均概率上，
     做外层 5 折病灶分组 CV（smooth_logb_cv 内部 3 折嵌套选 λ），比较源侧候选校准方法；
  2. 按预注册规则选择“4 个参考家族平均 out-of-fold bacc 最高者”（平局取 OOF macro-F1 更高者）为主校准方法；
  3. 写出 protocol_frozen.json（含全部脚本与确认池索引文件的 SHA256 哈希、CV 明细、冻结模型家族定义）。
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from common import load_json, dump_json
from model_families_v3 import get_families, family_mean_arrays, RES_NEW
from calibration_lib import nested_cv_compare

HERE = Path(__file__).resolve().parent
FROZEN_PATH = RES_NEW / "protocol_frozen.json"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    if FROZEN_PATH.exists():
        print(f"[stage B] {FROZEN_PATH} already exists; refusing to overwrite frozen protocol.", flush=True)
        return
    plan = load_json(HERE / "protocol_plan_v3.json")
    missing = [it["tag"] for it in plan["experiments_queue"] if not (RES_NEW / f"metrics_{it['tag']}.json").exists()]
    if missing:
        raise RuntimeError(f"Stage B aborted: {len(missing)} pre-registered runs missing: {missing}")

    fr = load_json(HERE / "data/splits/frozen_splits.json")
    cnts = np.bincount([r["label_id"] for r in fr["HAM10000"]["train"]], minlength=7)
    pi_train = (cnts / cnts.sum()).tolist()

    fams = get_families(available_only=True)
    ref_names = ["ref_single", "M2_ref_subval", "M2_ref_fullval", "MixStyle"]
    for rn in ref_names:
        if rn not in fams:
            raise RuntimeError(f"Reference family {rn} missing for Stage B")

    candidates = ["smooth_logb_cv", "prior_logit_tau", "legacy_greedy_bdc", "vector_scale_nll"]
    per_family_cv = {}
    mean_bacc_sum = {c: 0.0 for c in candidates}
    mean_f1_sum = {c: 0.0 for c in candidates}
    for rn in ref_names:
        m = family_mean_arrays(fams[rn]["runs"])
        cv = nested_cv_compare(m["val_p"], m["val_y"], m["val_groups"], pi_train, candidates=candidates)
        per_family_cv[rn] = cv
        for c in candidates:
            mean_bacc_sum[c] += cv[c]["oof_bacc"] / len(ref_names)
            mean_f1_sum[c] += cv[c]["oof_macro_f1"] / len(ref_names)
        print(f"[stage B] nested CV on source val for {rn}:", {k: (round(v["oof_bacc"], 4), round(v["oof_macro_f1"], 4)) for k, v in cv.items()}, flush=True)

    mean_bacc = {k: v / 1.0 for k, v in mean_bacc_sum.items()}
    mean_f1 = {k: v / 1.0 for k, v in mean_f1_sum.items()}
    primary = max(candidates, key=lambda c: (mean_bacc[c], mean_f1[c]))
    print(f"[stage B] PRIMARY calibration selected purely on source-val OOF CV: {primary} (mean OOF bacc {mean_bacc[primary]:.4f})", flush=True)

    code_files = [
        "common.py", "calibration_lib.py", "stats_bootstrap.py", "train_unified.py",
        "model_families_v3.py", "stage_c_confirm_eval.py",
    ]
    code_hashes = {fn: sha256_of(HERE / fn) for fn in code_files if (HERE / fn).exists()}
    confirm_hash = sha256_of(RES_NEW / "confirm_split_arrays.npz")

    frozen = {
        "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "protocol_version": plan["protocol_version"],
        "code_sha256": code_hashes,
        "confirm_split_arrays_sha256": confirm_hash,
        "pi_train_source": pi_train,
        "calibration_candidates_source_only": candidates + ["raw", "temp_nll"],
        "source_val_nested_cv_per_family": per_family_cv,
        "source_val_nested_cv_mean_oof_bacc": mean_bacc,
        "source_val_nested_cv_mean_oof_macro_f1": mean_f1,
        "primary_calibration_method": primary,
        "calibration_selection_rule": "Highest mean out-of-fold balanced accuracy across source-val 5-fold lesion-grouped CV on the four pre-registered reference families (ref_single, M2_ref_subval, M2_ref_fullval, MixStyle); tie-break by mean OOF macro-F1.",
        "frozen_family_specs": {
            name: {"label": f["label"], "kind": f["kind"], "run_tags": [r["tag"] for r in f["runs"]]}
            for name, f in fams.items()
        },
        "confirm_rule": "confirm_keep_ids and confirm_refined_groups from confirm_split_arrays.npz (11,233 images; never used in training, model selection or calibration).",
    }
    dump_json(frozen, FROZEN_PATH)
    print(f"[stage B] wrote {FROZEN_PATH}", flush=True)


if __name__ == "__main__":
    main()
