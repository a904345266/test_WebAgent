#!/bin/bash
# ============================================================
# ProductWebGen v7 全流程启动脚本（2026-06-24 更新数据重跑）
# 流程: 生成(12样本) → 评估+反思(3轮双模型)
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

V7_JSON=../ProductWebGen-main/ProductWebGen_benchmark_15_v7.json
V7_JSONL=datasets/pwg_15_v7_dataset.jsonl
OUTPUT_DIR=outputs/pwg_15_v7
REFLECTION_DIR=outputs/pwg_15_v7/reflection_eval

echo "============================================================"
echo "[v7 Pipeline] Step 1: Generation (12 samples)"
echo "  Start: $(date)"
echo "============================================================"
$PYTHON -u workflow/run_generation.py \
  --data-path "$V7_JSONL" \
  --save-dir "$OUTPUT_DIR" \
  --planner-model "qwen3.7-plus" \
  --planner-workers 4 \
  --planner-timeout 300 \
  --planner-sleep-time 10 \
  --planner-max-tokens 8192 \
  --start_idx 0 \
  --agent-version AGENTS_PROMPT_V5

echo "============================================================"
echo "[v7 Pipeline] Step 1 DONE: $(date)"
echo "============================================================"

echo "============================================================"
echo "[v7 Pipeline] Step 2: Evaluation + Reflection (3 rounds, dual-model)"
echo "  Start: $(date)"
echo "============================================================"
$PYTHON -u run_v1_reflection.py \
  --benchmark_path "$V7_JSON" \
  --inference_dir "$OUTPUT_DIR" \
  --output_dir "$REFLECTION_DIR" \
  --max_rounds 3 \
  --max_workers 4 \
  --start_index 0 \
  --end_index 12

echo "============================================================"
echo "[v7 Pipeline] ALL DONE! $(date)"
echo "============================================================"
