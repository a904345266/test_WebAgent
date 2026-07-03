#!/bin/bash
cd /Users/fuje/benchmark_v4_test/MM-WebAgent-main

export OPENAI_BASE_URL="https://evamux.alibaba-inc.com/v1"
export OPENAI_API_KEY="sk-20l5-nVm44PF94MHMPejQA"
export OPENAI_IMAGE_BASE_URL="https://routify.alibaba-inc.com/protocol/openai/v1"
export OPENAI_IMAGE_API_KEY="sk-9eba1adb38fa4cb1af5dca05f58f8472"
export OPENAI_IMAGE_MODEL="gpt-image-2"
export AGENT_MODEL="qwen3.7-plus"
export AGENT_BASE_URL="https://evamux.alibaba-inc.com/v1"
export AGENT_API_KEY="sk-20l5-nVm44PF94MHMPejQA"

/Users/fuje/miniconda3/envs/webgen/bin/python -u run_v1_reflection.py \
  --benchmark_path ../ProductWebGen-main/ProductWebGen_benchmark_15_v7.json \
  --inference_dir outputs/pwg_15_v7 \
  --output_dir outputs/pwg_15_v7/reflection_eval \
  --max_rounds 3 \
  --max_workers 4 \
  --start_index 0 \
  --end_index 12
