#!/bin/bash
# ============================================================
# 后台监控主流程，完成后自动启动 101 补跑
# ============================================================
cd /Users/fuje/benchmark_v4_test/MM-WebAgent-main
LOG=outputs/pwg_15_v7/pipeline.log
MONITOR_LOG=outputs/pwg_15_v7/monitor.log

echo "[$(date)] Monitor started, waiting for main pipeline to finish..." | tee -a "$MONITOR_LOG"

# 等待主流程结束（检查进程是否存在）
while ps aux | grep "run_v1_reflection.py.*pwg_15_v7" | grep -v grep | grep -v monitor > /dev/null 2>&1; do
    echo "[$(date)] Main pipeline still running..." >> "$MONITOR_LOG"
    sleep 120
done

# 再等 30 秒确保文件写入完成
sleep 30

echo "[$(date)] Main pipeline finished!" | tee -a "$MONITOR_LOG"
echo "[$(date)] Checking for ALL DONE marker..." | tee -a "$MONITOR_LOG"

if grep -q "ALL DONE" "$LOG"; then
    echo "[$(date)] ALL DONE confirmed" | tee -a "$MONITOR_LOG"
else
    echo "[$(date)] WARNING: ALL DONE not found, pipeline may have crashed" | tee -a "$MONITOR_LOG"
    echo "[$(date)] Last 20 lines of log:" >> "$MONITOR_LOG"
    tail -20 "$LOG" >> "$MONITOR_LOG"
fi

# 启动 101 补跑
echo "[$(date)] Starting 101 reflection..." | tee -a "$MONITOR_LOG"
chmod +x run_101_reflection.sh
bash run_101_reflection.sh >> "$MONITOR_LOG" 2>&1

# 等待 101 补跑完成
echo "[$(date)] Waiting for 101 reflection to complete..." | tee -a "$MONITOR_LOG"
while ps aux | grep "run_v1_reflection.py.*reflection_eval_101" | grep -v grep > /dev/null 2>&1; do
    sleep 60
done
sleep 10

echo "[$(date)] 101 reflection done!" | tee -a "$MONITOR_LOG"

# 合并 101 结果到主 eval 目录
echo "[$(date)] Merging 101 results..." | tee -a "$MONITOR_LOG"
python3 -u << 'PYEOF' >> "$MONITOR_LOG" 2>&1
import json, os, glob

main_dir = "outputs/pwg_15_v7/reflection_eval"
sub_dir = "outputs/pwg_15_v7/reflection_eval_101"

# 合并 eval_result_r*.json
for pattern in ["eval_result_r0.json", "eval_result_r1.json", "eval_result_r2.json", "eval_result_r3.json"]:
    main_path = os.path.join(main_dir, pattern)
    sub_path = os.path.join(sub_dir, pattern)
    
    if not os.path.exists(sub_path):
        print(f"  SKIP {pattern}: sub file not found")
        continue
    
    sub_data = json.load(open(sub_path))
    # Find the 101 entry
    entry_101 = None
    for k, v in sub_data.items():
        if str(k) == "101" or (isinstance(v, dict) and v.get("index") == 101):
            entry_101 = (k, v)
            break
    
    if entry_101 is None:
        print(f"  SKIP {pattern}: 101 not found in sub file")
        continue
    
    # Load main file and merge
    if os.path.exists(main_path):
        main_data = json.load(open(main_path))
        main_data["101"] = entry_101[1]
        with open(main_path, "w") as f:
            json.dump(main_data, f, indent=2, ensure_ascii=False)
        print(f"  MERGED {pattern}: added 101 ({len(main_data)} total)")
    else:
        print(f"  SKIP {pattern}: main file not found")

# 合并 reflection_result.json (best round)
for fname in ["reflection_result.json", "reflection_log.json"]:
    main_path = os.path.join(main_dir, fname)
    sub_path = os.path.join(sub_dir, fname)
    
    if not os.path.exists(sub_path):
        print(f"  SKIP {fname}: sub file not found")
        continue
    
    sub_data = json.load(open(sub_path))
    
    if fname == "reflection_result.json":
        if os.path.exists(main_path):
            main_data = json.load(open(main_path))
            # Add 101's best round
            for k, v in sub_data.items():
                if str(k) == "101" or (isinstance(v, dict) and v.get("index") == 101):
                    main_data["101"] = v
                    break
            with open(main_path, "w") as f:
                json.dump(main_data, f, indent=2, ensure_ascii=False)
            print(f"  MERGED {fname}: added 101 best round")
    elif fname == "reflection_log.json":
        if os.path.exists(main_path):
            main_log = json.load(open(main_path))
            sub_log = json.load(open(sub_path))
            # Append 101's log entries
            for entry in sub_log:
                if entry.get("index") == 101:
                    main_log.append(entry)
            with open(main_path, "w") as f:
                json.dump(main_log, f, indent=2, ensure_ascii=False)
            print(f"  MERGED {fname}: added 101 log entries")

print("\nMerge complete!")
PYEOF

echo "[$(date)] ALL TASKS COMPLETE!" | tee -a "$MONITOR_LOG"
echo "[$(date)] Final eval files:" | tee -a "$MONITOR_LOG"
ls -la outputs/pwg_15_v7/reflection_eval/eval_result_*.json >> "$MONITOR_LOG" 2>&1
