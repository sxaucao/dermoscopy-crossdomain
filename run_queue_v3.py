# -*- coding: utf-8 -*-
"""串行执行 protocol_plan_v3.json 中的所有 GPU 训练实验（一次只跑一个进程，保护 4GB 显存）。

特性：
- 已完成（metrics_{tag}.json 存在且非空）的任务自动跳过，支持中断后断点续跑。
- 每个任务的完整日志写入 results_v3_clean/logs/{tag}.log。
- 单个任务失败不会中断整个队列，记录错误并继续下一项。
- 总进度写入 results_v3_clean/queue_status.json（包含当前状态、已完成/剩余项与耗时）。

启动方式（Windows Git Bash 或 PowerShell 均可）：
  "C:/Users/17473/AppData/Local/Programs/Python/Python312/python.exe" -u run_queue_v3.py
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results_v3_clean"
LOGS = OUT / "logs"
PLAN = HERE / "protocol_plan_v3.json"


def write_status(status: dict):
    tmp = OUT / "queue_status.json.tmp"
    tmp.write_text(json.dumps(status, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(OUT / "queue_status.json")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    plan = json.loads(PLAN.read_text(encoding="utf-8"))
    items = plan["experiments_queue"]
    status = {
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_items": len(items),
        "completed": [],
        "skipped_already_done": [],
        "failed": [],
        "running": None,
        "finished_all": False,
    }

    for idx, item in enumerate(items):
        tag = item["tag"]
        metrics_file = OUT / f"metrics_{tag}.json"
        if metrics_file.exists() and metrics_file.stat().st_size > 100:
            status["skipped_already_done"].append(tag)
            write_status(status)
            print(f"[queue {idx+1}/{len(items)}] SKIP (already done): {tag}", flush=True)
            continue

        cmd = [sys.executable, "-u", str(HERE / "train_unified.py")] + item["args"] + ["--tag", tag, "--out-dir", "results_v3_clean"]
        status["running"] = {"tag": tag, "cmd": cmd, "started_at": time.strftime("%Y-%m-%d %H:%M:%S"), "index": idx + 1}
        write_status(status)
        t0 = time.time()
        print(f"[queue {idx+1}/{len(items)}] START {tag} at {status['running']['started_at']}", flush=True)
        log_path = LOGS / f"{tag}.log"
        with open(log_path, "w", encoding="utf-8") as lf:
            lf.write("CMD: " + " ".join(cmd) + "\n")
            lf.flush()
            proc = subprocess.run(cmd, cwd=str(HERE), stdout=lf, stderr=subprocess.STDOUT)
        dt = (time.time() - t0) / 60.0
        status["running"] = None
        if proc.returncode == 0 and metrics_file.exists():
            status["completed"].append({"tag": tag, "minutes": round(dt, 2), "returncode": proc.returncode})
            print(f"[queue {idx+1}/{len(items)}] DONE {tag} in {dt:.1f} min (rc={proc.returncode})", flush=True)
        else:
            status["failed"].append({"tag": tag, "minutes": round(dt, 2), "returncode": proc.returncode, "log": str(log_path)})
            print(f"[queue {idx+1}/{len(items)}] FAIL {tag} after {dt:.1f} min (rc={proc.returncode}); see {log_path}", flush=True)
        write_status(status)

    status["finished_all"] = True
    status["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    write_status(status)
    print(f"[queue] ALL ITEMS PROCESSED. completed={len(status['completed'])}, skipped={len(status['skipped_already_done'])}, failed={len(status['failed'])}", flush=True)


if __name__ == "__main__":
    main()
