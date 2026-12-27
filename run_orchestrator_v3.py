# -*- coding: utf-8 -*-
"""BSPC v3 全流程总控（后台运行）：
Stage A: 串行 GPU 训练队列 (run_queue_v3.py, 39 项预注册实验)
-> 严格完整性检查（39 项全部成功才进入下一阶段，否则停机等待人工修复，保护确认池只被完整模型集评估一次）
Stage B: 源验证集 CV 校准方法选择并写 protocol_frozen.json (stage_b_freeze.py，只用源验证集标签)
Stage C: 冻结后一次性确认池推理 + 全套病灶级 bootstrap + CSV/Markdown 汇总 (stage_c_confirm_eval.py)
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results_v3_clean"
LOG_PATH = OUT / "orchestrator.log"
STATUS_PATH = OUT / "orchestrator_status.json"


def write_status(d):
    tmp = OUT / "orchestrator_status.tmp"
    tmp.write_text(json.dumps(d, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(STATUS_PATH)


def run_step(name: str, script: str) -> int:
    cmd = [sys.executable, "-u", str(HERE / script)]
    msg = f"\n================ [{time.strftime('%Y-%m-%d %H:%M:%S')}] START {name}: {script} ================\n"
    print(msg.strip(), flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as lf:
        lf.write(msg)
        proc = subprocess.Popen(cmd, cwd=str(HERE), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", bufsize=1)
        for line in proc.stdout:
            lf.write(line)
            lf.flush()
            if line.startswith("[queue") or line.startswith("[stage") or line.startswith("[done]") or "FAIL" in line:
                print(line.rstrip(), flush=True)
        rc = proc.wait()
        end_msg = f"================ [{time.strftime('%Y-%m-%d %H:%M:%S')}] END {name} rc={rc} ================\n"
        lf.write(end_msg)
        lf.flush()
    print(end_msg.strip(), flush=True)
    return rc


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    status = {"status": "RUNNING_STAGE_A", "started_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    write_status(status)

    rc_a = run_step("Stage A GPU training queue", "run_queue_v3.py")
    plan = json.loads((HERE / "protocol_plan_v3.json").read_text(encoding="utf-8"))
    missing_metrics = [it["tag"] for it in plan["experiments_queue"] if not (OUT / f"metrics_{it['tag']}.json").exists()]
    missing_probs = [it["tag"] for it in plan["experiments_queue"] if not (OUT / f"probs_{it['tag']}.npz").exists()]

    status["stage_a_returncode"] = rc_a
    status["missing_metrics"] = missing_metrics
    status["missing_probs"] = missing_probs
    status["hours_stage_a"] = (time.time() - t_start) / 3600.0

    if missing_metrics or missing_probs:
        status["status"] = "HALTED_STAGE_A_INCOMPLETE"
        write_status(status)
        print(f"[orchestrator] HALTED before Stage B/C because training items are incomplete: missing_metrics={missing_metrics}, missing_probs={missing_probs}", flush=True)
        sys.exit(2)

    status["status"] = "RUNNING_STAGE_B_FREEZE"
    write_status(status)
    rc_b = run_step("Stage B source-val CV protocol freeze", "stage_b_freeze.py")
    if rc_b != 0 or not (OUT / "protocol_frozen.json").exists():
        status["status"] = "HALTED_STAGE_B_FAILED"
        status["stage_b_returncode"] = rc_b
        write_status(status)
        sys.exit(rc_b or 3)

    status["status"] = "RUNNING_STAGE_C_CONFIRM_EVAL"
    write_status(status)
    rc_c = run_step("Stage C one-time confirmatory evaluation & stats", "stage_c_confirm_eval.py")
    status["stage_c_returncode"] = rc_c
    status["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    status["total_hours"] = (time.time() - t_start) / 3600.0
    status["status"] = "ALL_STAGES_COMPLETE" if rc_c == 0 else "HALTED_STAGE_C_FAILED"
    write_status(status)
    print(f"[orchestrator] finished with status {status['status']} after {status['total_hours']:.2f} h", flush=True)
    sys.exit(0 if rc_c == 0 else rc_c)


if __name__ == "__main__":
    main()
