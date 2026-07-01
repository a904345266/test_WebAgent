"""
重跑 Round 1 HTML 修复脚本

从 eval_result_r0.json 提取 HTML issues，
用修复后的 call_qwen（带重试+300s timeout）重新修复 HTML，
然后重新评估全部样本。

用法:
  cd MM-WebAgent-main
  source setup_env.sh
  conda run --no-capture-output -n webgen python -u rerun_r1_html_fix.py \
    --benchmark_path ../ProductWebGen-main/ProductWebGen_benchmark_15_v6.json \
    --inference_dir outputs/pwg_15_v6 \
    --output_dir outputs/pwg_15_v6/reflection_eval \
    --max_workers 3
"""
import json
import os
import sys
import time
import argparse
import concurrent.futures
from datetime import datetime

# 复用 run_v1_reflection 的函数
from run_v1_reflection import (
    fix_html, generate_screenshot, evaluate_one_sample,
    composite_score,
)
from evaluate_baseline import extract_html_issues, extract_image_issues


def main():
    parser = argparse.ArgumentParser(description="Re-run Round 1 HTML fix with fixed call_qwen")
    parser.add_argument("--benchmark_path", type=str, required=True)
    parser.add_argument("--inference_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_workers", type=int, default=3, help="Parallel workers for HTML fix")
    args = parser.parse_args()

    # === 加载 benchmark ===
    with open(args.benchmark_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    # === 加载 Round 0 评估结果 ===
    r0_path = os.path.join(args.output_dir, "eval_result_r0.json")
    with open(r0_path, "r", encoding="utf-8") as f:
        eval_r0 = json.load(f)

    # === 准备样本列表 ===
    samples = []
    for item in dataset:
        index = item["index"]
        project_dir = os.path.join(args.inference_dir, str(index).zfill(3))
        if os.path.exists(os.path.join(project_dir, "main.html")):
            samples.append((item, project_dir))
        else:
            print(f"[SKIP] {index}: main.html not found")

    print(f"\n{'='*60}")
    print(f"=== Re-run Round 1 HTML Fix (fixed call_qwen) ===")
    print(f"{'='*60}")
    print(f"Samples: {len(samples)}")
    print(f"Max workers: {args.max_workers}")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}")

    # === Step 1: 从 R0 评估结果提取 HTML issues ===
    print(f"\n{'='*60}")
    print(f"Step 1: Extract HTML issues from Round 0 evaluation")
    print(f"{'='*60}")

    html_issues_map = {}
    for item, project_dir in samples:
        index = item["index"]
        index_key = str(index)
        if index_key in eval_r0:
            eval_result = eval_r0[index_key]
            html_issues = extract_html_issues(eval_result)
            html_issues_map[index] = html_issues
            print(f"  [{index}] {len(html_issues)} HTML issues extracted")
        else:
            print(f"  [{index}] WARNING: not found in eval_r0")
            html_issues_map[index] = []

    # === Step 2: 并行修复 HTML ===
    print(f"\n{'='*60}")
    print(f"Step 2: Fix HTML for all samples (parallel, {args.max_workers} workers)")
    print(f"{'='*60}")

    def fix_one_sample(item, project_dir, html_issues):
        """修复单个样本的 HTML"""
        index = item["index"]
        design_brief = item.get("final_user_instruction", "")
        html_path = os.path.join(project_dir, "main.html")

        if not html_issues:
            print(f"  [{index}] No HTML issues, skip")
            return index, False

        try:
            with open(html_path, "r", encoding="utf-8") as f:
                current_html = f.read()
            print(f"  [{index}] Fixing HTML ({len(current_html)} bytes, {len(html_issues)} issues)...", flush=True)
            fixed_html = fix_html(current_html, design_brief, html_issues)
            if fixed_html != current_html:
                with open(html_path, "w", encoding="utf-8") as f:
                    f.write(fixed_html)
                print(f"  [{index}] HTML: FIXED successfully!", flush=True)
                # 重新截图
                screenshot_path = os.path.join(project_dir, "screenshot.jpg")
                if generate_screenshot(html_path, screenshot_path, force=True):
                    print(f"  [{index}] Screenshot: regenerated", flush=True)
                else:
                    print(f"  [{index}] Screenshot: FAILED (keeping old)", flush=True)
                return index, True
            else:
                print(f"  [{index}] HTML: fix returned unchanged", flush=True)
                return index, False
        except Exception as e:
            print(f"  [{index}] HTML FIX ERROR: {e}", flush=True)
            return index, False

    fix_results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        future_map = {}
        for item, project_dir in samples:
            index = item["index"]
            html_iss = html_issues_map.get(index, [])
            future = executor.submit(fix_one_sample, item, project_dir, html_iss)
            future_map[future] = index
        for future in concurrent.futures.as_completed(future_map):
            index = future_map[future]
            try:
                idx, changed = future.result()
                fix_results[idx] = changed
            except Exception as e:
                print(f"  [{index}] FIX ERROR: {e}")
                fix_results[index] = False

    # === Step 3: 汇总修复结果 ===
    print(f"\n{'='*60}")
    print(f"Step 3: HTML Fix Summary")
    print(f"{'='*60}")
    changed_count = sum(1 for v in fix_results.values() if v)
    for item, _ in samples:
        index = item["index"]
        status = "CHANGED" if fix_results.get(index, False) else "unchanged"
        print(f"  [{index}] {status}")
    print(f"\n  Total: {changed_count}/{len(samples)} samples changed")

    if changed_count == 0:
        print("\n  WARNING: No HTML was changed. Check if call_qwen is working.")
        print("  Skipping re-evaluation.")
        return

    # === Step 4: 重新评估全部样本 ===
    print(f"\n{'='*60}")
    print(f"Step 4: Re-evaluate all samples (parallel, {args.max_workers} workers)")
    print(f"{'='*60}")

    eval_results = {}
    html_issues_new = {}
    img_issues_new = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        future_map = {}
        for item, project_dir in samples:
            future = executor.submit(evaluate_one_sample, item, project_dir)
            future_map[future] = item["index"]
        for future in concurrent.futures.as_completed(future_map):
            index = future_map[future]
            try:
                eval_r, html_iss, img_iss = future.result()
                eval_results[index] = eval_r
                html_issues_new[index] = html_iss
                img_issues_new[index] = img_iss
            except Exception as e:
                print(f"  [{index}] EVAL ERROR: {e}")
                eval_results[index] = {"index": index, "error": str(e)}
                html_issues_new[index] = []
                img_issues_new[index] = []

    # === Step 5: 保存结果 ===
    print(f"\n{'='*60}")
    print(f"Step 5: Save results")
    print(f"{'='*60}")

    # 保存评估结果
    r1_fixed_path = os.path.join(args.output_dir, "eval_result_r1_fixed.json")
    with open(r1_fixed_path, "w", encoding="utf-8") as f:
        json.dump(eval_results, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {r1_fixed_path}")

    # 更新 reflection_log
    log_path = os.path.join(args.output_dir, "reflection_log.json")
    with open(log_path, "r", encoding="utf-8") as f:
        reflection_log = json.load(f)

    # 添加 fixed R1 条目
    for item, project_dir in samples:
        index = item["index"]
        cs = composite_score(eval_results.get(index, {}))
        # 找到原 R1 entry 并更新
        found = False
        for entry in reflection_log:
            if entry["round"] == 1 and entry["index"] == index:
                entry["html_changed"] = fix_results.get(index, False)
                entry["composite_score"] = cs
                entry["wca"] = eval_results.get(index, {}).get("wca")
                entry["wdq"] = eval_results.get(index, {}).get("wdq", {}).get("average_score")
                entry["wif_score"] = eval_results.get(index, {}).get("wif", {}).get("score")
                entry["wif_passed"] = eval_results.get(index, {}).get("wif", {}).get("passed")
                entry["wif_total"] = eval_results.get(index, {}).get("wif", {}).get("total")
                entry["vcif"] = eval_results.get(index, {}).get("vcif", {}).get("score")
                entry["ipq"] = eval_results.get(index, {}).get("ipq", {}).get("average_score")
                entry["html_issues_count"] = len(html_issues_new.get(index, []))
                entry["img_issues_count"] = len(img_issues_new.get(index, []))
                entry["fixed_r1"] = True
                found = True
                break
        if not found:
            reflection_log.append({
                "index": index, "round": 1, "composite_score": cs,
                "wca": eval_results.get(index, {}).get("wca"),
                "wdq": eval_results.get(index, {}).get("wdq", {}).get("average_score"),
                "wif_score": eval_results.get(index, {}).get("wif", {}).get("score"),
                "wif_passed": eval_results.get(index, {}).get("wif", {}).get("passed"),
                "wif_total": eval_results.get(index, {}).get("wif", {}).get("total"),
                "vcif": eval_results.get(index, {}).get("vcif", {}).get("score"),
                "ipq": eval_results.get(index, {}).get("ipq", {}).get("average_score"),
                "html_issues_count": len(html_issues_new.get(index, [])),
                "img_issues_count": len(img_issues_new.get(index, [])),
                "html_changed": fix_results.get(index, False),
                "img_changed": True,
                "fixed_r1": True,
            })

    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(reflection_log, f, indent=2, ensure_ascii=False)
    print(f"  Updated: {log_path}")

    # === 汇总 ===
    print(f"\n{'='*60}")
    print(f"=== SUMMARY ===")
    print(f"{'='*60}")
    print(f"  HTML fixed: {changed_count}/{len(samples)}")
    print(f"  Re-evaluated: {len(eval_results)} samples")
    print(f"\n  Round 0 vs Fixed Round 1 comparison:")
    print(f"  {'Index':>6} | {'R0 Score':>8} | {'R1 Fixed':>8} | {'Delta':>8} | HTML Changed")
    print(f"  {'-'*6} | {'-'*8} | {'-'*8} | {'-'*8} | {'-'*12}")
    for item, _ in samples:
        index = item["index"]
        r0_score = composite_score(eval_r0.get(str(index), {}))
        r1_score = composite_score(eval_results.get(index, {}))
        delta = r1_score - r0_score
        changed = "YES" if fix_results.get(index, False) else "no"
        arrow = "✅" if delta > 0 else ("❌" if delta < 0 else "→")
        print(f"  {index:>6} | {r0_score:>8.4f} | {r1_score:>8.4f} | {delta:>+8.4f} | {changed:>6} {arrow}")

    # 计算平均分
    r0_scores = [composite_score(eval_r0.get(str(item["index"]), {})) for item, _ in samples]
    r1_scores = [composite_score(eval_results.get(item["index"], {})) for item, _ in samples]
    print(f"\n  Average R0: {sum(r0_scores)/len(r0_scores):.4f}")
    print(f"  Average R1 Fixed: {sum(r1_scores)/len(r1_scores):.4f}")
    print(f"  Average Delta: {(sum(r1_scores)-sum(r0_scores))/len(r0_scores):+.4f}")


if __name__ == "__main__":
    main()
