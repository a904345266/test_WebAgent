#!/bin/bash
# ============================================================
# ProductWebGen v8 全流程启动脚本（2026-07-04 v8 数据）
# 流程: 生成(12样本) → 完整性校验(最多3轮重试) → 评估+反思(3轮双模型)
# ============================================================
set -e
cd /Users/fuje/benchmark_v4_test/MM-WebAgent-main

# === 环境变量 ===
export OPENAI_BASE_URL="https://evamux.alibaba-inc.com/v1"
export OPENAI_API_KEY="sk-20l5-nVm44PF94MHMPejQA"
export OPENAI_IMAGE_BASE_URL="https://routify.alibaba-inc.com/protocol/openai/v1"
export OPENAI_IMAGE_API_KEY="sk-9eba1adb38fa4cb1af5dca05f58f8472"
export OPENAI_IMAGE_MODEL="gpt-image-2"
export AGENT_MODEL="qwen3.7-plus"
export AGENT_BASE_URL="https://evamux.alibaba-inc.com/v1"
export AGENT_API_KEY="sk-20l5-nVm44PF94MHMPejQA"

PYTHON=/Users/fuje/miniconda3/envs/webgen/bin/python

V8_JSON=../ProductWebGen-main/ProductWebGen_benchmark_15_v8.json
V8_JSONL=datasets/pwg_15_v8_dataset.jsonl
OUTPUT_DIR=outputs/pwg_15_v8
REFLECTION_DIR=outputs/pwg_15_v8/reflection_eval

echo "============================================================"
echo "[v8 Pipeline] Step 1: Generation (12 samples)"
echo "  Start: $(date)"
echo "============================================================"
$PYTHON -u workflow/run_generation.py \
  --data-path "$V8_JSONL" \
  --save-dir "$OUTPUT_DIR" \
  --planner-model "qwen3.7-plus" \
  --planner-workers 4 \
  --planner-timeout 300 \
  --planner-sleep-time 10 \
  --planner-max-tokens 8192 \
  --start_idx 0 \
  --agent-version AGENTS_PROMPT_V5

echo "============================================================"
echo "[v8 Pipeline] Step 1 DONE: $(date)"
echo "============================================================"

# === 完整性校验：检查所有样本是否生成了 main.html ===
MAX_RETRIES=3
RETRY_ROUND=0
while [ $RETRY_ROUND -lt $MAX_RETRIES ]; do
  EXPECTED_IDS=$($PYTHON -c "
import json, sys
with open('$V8_JSONL') as f:
    for line in f:
        if line.strip():
            print(json.loads(line)['file_id'])
")

  MISSING_IDS=""
  MISSING_COUNT=0
  TOTAL_COUNT=0
  for fid in $EXPECTED_IDS; do
    TOTAL_COUNT=$((TOTAL_COUNT + 1))
    if [ ! -f "$OUTPUT_DIR/$fid/main.html" ]; then
      MISSING_IDS="$MISSING_IDS $fid"
      MISSING_COUNT=$((MISSING_COUNT + 1))
    fi
  done

  if [ $MISSING_COUNT -eq 0 ]; then
    echo "============================================================"
    echo "[v8 Pipeline] ✅ All $TOTAL_COUNT samples have main.html"
    echo "============================================================"
    break
  fi

  RETRY_ROUND=$((RETRY_ROUND + 1))
  echo "============================================================"
  echo "[v8 Pipeline] ⚠️  Missing main.html ($MISSING_COUNT/$TOTAL_COUNT):$MISSING_IDS"
  echo "  Retry round $RETRY_ROUND/$MAX_RETRIES at $(date)"
  echo "============================================================"

  EVAL_IDS_FILE="$OUTPUT_DIR/eval_ids_retry.txt"
  echo "$MISSING_IDS" | tr ' ' '\n' | sed '/^$/d' > "$EVAL_IDS_FILE"

  for fid in $MISSING_IDS; do
    if [ -d "$OUTPUT_DIR/$fid" ]; then
      rm -rf "$OUTPUT_DIR/$fid"
      echo "  [cleanup] Removed $OUTPUT_DIR/$fid"
    fi
  done

  $PYTHON -u workflow/run_generation.py \
    --data-path "$V8_JSONL" \
    --save-dir "$OUTPUT_DIR" \
    --eval_ids "$EVAL_IDS_FILE" \
    --planner-model "qwen3.7-plus" \
    --planner-workers 4 \
    --planner-timeout 300 \
    --planner-sleep-time 10 \
    --planner-max-tokens 8192 \
    --start_idx 0 \
    --agent-version AGENTS_PROMPT_V5

  echo "[retry] Round $RETRY_ROUND finished at $(date)"
done

# 最终校验
FINAL_MISSING=""
for fid in $EXPECTED_IDS; do
  if [ ! -f "$OUTPUT_DIR/$fid/main.html" ]; then
    FINAL_MISSING="$FINAL_MISSING $fid"
  fi
done
if [ -n "$FINAL_MISSING" ]; then
  echo "============================================================"
  echo "[v8 Pipeline] ❌ FATAL: Still missing after $MAX_RETRIES retries:$FINAL_MISSING"
  echo "  Aborting pipeline."
  echo "============================================================"
  exit 1
fi

echo "============================================================"
echo "[v8 Pipeline] Step 2: Evaluation + Reflection (3 rounds, dual-model)"
echo "  Start: $(date)"
echo "============================================================"
$PYTHON -u run_v1_reflection.py \
  --benchmark_path "$V8_JSON" \
  --inference_dir "$OUTPUT_DIR" \
  --output_dir "$REFLECTION_DIR" \
  --max_rounds 3 \
  --max_workers 4 \
  --start_index 0 \
  --end_index 12

echo "============================================================"
echo "[v8 Pipeline] ALL DONE! $(date)"
echo "============================================================"
