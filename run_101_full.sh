#!/bin/bash
set -e

echo "=========================================="
echo "[101 重跑] $(date)"
echo "=========================================="

cd /Users/fuje/benchmark_v4_test/MM-WebAgent-main

# 环境变量
export OPENAI_BASE_URL="https://evamux.alibaba-inc.com/v1"
export OPENAI_API_KEY="sk-20l5-nVm44PF94MHMPejQA"
export OPENAI_IMAGE_BASE_URL="https://routify.alibaba-inc.com/protocol/openai/v1"
export OPENAI_IMAGE_API_KEY="sk-9eba1adb38fa4cb1af5dca05f58f8472"
export OPENAI_IMAGE_MODEL="gpt-image-2"
export AGENT_MODEL="qwen3.7-plus"
export AGENT_BASE_URL="https://evamux.alibaba-inc.com/v1"
export AGENT_API_KEY="sk-20l5-nVm44PF94MHMPejQA"

# Step 1: 重新生成 101
echo ""
echo "=========================================="
echo "[Step 1] 重新生成样本 101"
echo "=========================================="
/Users/fuje/miniconda3/envs/webgen/bin/python -u workflow/run_generation.py \
  --data-path datasets/pwg_15_v7_dataset.jsonl \
  --save-dir outputs/pwg_15_v7 \
  --planner-model "qwen3.7-plus" \
  --planner-workers 1 \
  --planner-timeout 300 \
  --planner-sleep-time 10 \
  --planner-max-tokens 8192 \
  --agent-version AGENTS_PROMPT_V5 \
  --eval_ids datasets/eval_ids_101.txt

echo ""
echo "=========================================="
echo "[Step 2] 验证生成结果"
echo "=========================================="
if [ -f outputs/pwg_15_v7/101/main.html ]; then
  echo "✅ main.html 生成成功"
  echo "   文件大小: $(wc -c < outputs/pwg_15_v7/101/main.html) bytes"
  echo "   图片数量: $(ls outputs/pwg_15_v7/101/assets/*.png 2>/dev/null | wc -l)"
else
  echo "❌ main.html 生成失败"
  exit 1
fi

# 确保截图存在
if [ ! -f outputs/pwg_15_v7/101/screenshot.jpg ]; then
  echo "⚠️  生成截图..."
  /Users/fuje/miniconda3/envs/webgen/bin/python -u agent/screenshot_html.py \
    --root outputs/pwg_15_v7/101 \
    --out outputs/pwg_15_v7/101/screenshot.jpg \
    --fullpage
fi

# Step 3: R0-R3 反思评估
echo ""
echo "=========================================="
echo "[Step 3] R0-R3 反思评估 (max_rounds=3)"
echo "=========================================="
/Users/fuje/miniconda3/envs/webgen/bin/python -u run_v1_reflection.py \
  --benchmark_path ../ProductWebGen-main/ProductWebGen_benchmark_15_v7.json \
  --inference_dir outputs/pwg_15_v7 \
  --output_dir outputs/pwg_15_v7/reflection_eval_101 \
  --max_rounds 3 \
  --max_workers 1 \
  --start_index 5 \
  --end_index 6

echo ""
echo "=========================================="
echo "[Step 4] 验证评估结果"
echo "=========================================="
ls outputs/pwg_15_v7/reflection_eval_101/
echo ""
echo "=== R0 分数 ==="
python3 -c "
import json
r0 = json.load(open('outputs/pwg_15_v7/reflection_eval_101/eval_result_r0.json'))
d = r0.get('101', {})
print(f\"WCA={d.get('wca')} WDQ={d.get('wdq')} WIF={d.get('wif')} VCIF={d.get('vcif')} IPQ={d.get('ipq',{}).get('average_score')}\")
print(f\"Composite: {d.get('composite_score')}\")
"

echo ""
echo "=========================================="
echo "[101 重跑完成] $(date)"
echo "=========================================="
