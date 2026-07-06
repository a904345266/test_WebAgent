#!/bin/bash
# ============================================================
# 样本 101 单独补跑 R0-R3 反思评估
# 前提: 主流程已完成, 101 的 main.html + screenshot.jpg 已就绪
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
OUTPUT_DIR=outputs/pwg_15_v7
# 101 在 dataset 中的位置索引（第8个，index=7，从0开始）
# dataset 顺序: 10, 148, 132, 11, 17, 101, 21, 117, 105, 100, 106, 25
# 101 在位置 5（0-based），所以 start=5, end=6

echo "============================================================"
echo "[101 补跑] R0-R3 Reflection + Evaluation"
echo "  Start: $(date)"
echo "============================================================"

$PYTHON -u run_v1_reflection.py \
  --benchmark_path "$V7_JSON" \
  --inference_dir "$OUTPUT_DIR" \
  --output_dir "$OUTPUT_DIR/reflection_eval_101" \
  --max_rounds 3 \
  --max_workers 1 \
  --start_index 5 \
  --end_index 6

echo "============================================================"
echo "[101 补跑] ALL DONE! $(date)"
echo "============================================================"

echo ""
echo "后续步骤: 将 reflection_eval_101/ 中的 101 结果合并到 reflection_eval/"
echo "  cp reflection_eval_101/eval_result_r*.json -> 手动合并 101 条目"
