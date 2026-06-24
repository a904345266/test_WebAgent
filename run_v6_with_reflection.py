"""
v6 生成 + 反思一体化入口

用 ProductWebGen 6 大指标（WCA/WDQ/WIF/VCIF/IPQ/DDQ）驱动反思循环：
  1. 生成（或使用已有输出）
  2. 评估 Round 0
  3. 反思 Round 1..N（提取 issues → 修 HTML → 重新生成图片 → 重新评估）
  4. 选最优 Round
  5. 最终 summary

用法:
  cd MM-WebAgent-main

  # 完整流程：生成 + 评估 + 反思
  source setup_env.sh
  conda run --no-capture-output -n webgen python run_v6_with_reflection.py \
    --data-path datasets/pwg_15_v6_dataset.jsonl \
    --benchmark-path ../ProductWebGen-main/ProductWebGen_benchmark_15_v6.json \
    --save-dir outputs/pwg_15_v6 \
    --agent-version AGENTS_PROMPT_V6 \
    --max-rounds 3 \
    --start-index 0 --end-index 2

  # 仅反思（使用已有生成结果）
  conda run --no-capture-output -n webgen python run_v6_with_reflection.py \
    --benchmark-path ../ProductWebGen-main/ProductWebGen_benchmark_15_v6.json \
    --inference-dir outputs/pwg_15_v6_test \
    --save-dir outputs/pwg_15_v6_test \
    --max-rounds 3 \
    --skip-generation \
    --start-index 0 --end-index 2
"""
import json
import os
import sys
import time
import shutil
import argparse
import re
import base64

from pathlib import Path
from datetime import datetime

# Ensure repo root on sys.path
REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

# ============================================================
# Imports from evaluate_v6_gemini.py (evaluation functions)
# ============================================================
from evaluate_v6_gemini import (
    eval_wca,
    eval_wdq,
    eval_wif_v6,
    eval_vcif,
    eval_ipq,
    eval_ddq,
    call_text,
    call_multimodal,
    generate_screenshot,
    encode_image,
    parse_int_score,
    parse_wdq_array,
    extract_issues,
    extract_image_issues,
    ROUTIFY_URL,
    ROUTIFY_KEY,
    ROUTIFY_MODEL,
    ROUTIFY_HEADERS,
)

# ============================================================
# Imports from verify_and_regenerate.py (image regeneration)
# ============================================================
from verify_and_regenerate import regenerate_image

# ============================================================
# Imports from v6_reflection_prompts
# ============================================================
from prompt.v6_reflection_prompts import (
    V6_HTML_REFLECTION_SYSTEM,
    V6_HTML_REFLECTION_USER,
    V6_IMAGE_FEEDBACK_PROMPT,
    CRITERIA_DESC,
)

# ============================================================
# qwen3.7-plus API config (evamux) — for HTML reflection
# ============================================================
EVAMUX_URL = os.getenv("OPENAI_BASE_URL", "https://evamux.alibaba-inc.com/v1")
EVAMUX_KEY = os.getenv("OPENAI_API_KEY", "sk-20l5-nVm44PF94MHMPejQA")


def call_qwen(prompt, system_prompt=None, max_tokens=8192, max_retries=3):
    """调用 qwen3.7-plus 修复 HTML"""
    from openai import OpenAI

    client = OpenAI(api_key=EVAMUX_KEY, base_url=EVAMUX_URL)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model="qwen3.7-plus",
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.0,
            )
            return resp.choices[0].message.content
        except Exception as e:
            print(f"      [QWEN ERROR] attempt {attempt + 1}/{max_retries}: {e}")
            time.sleep(5)
    return None


# ============================================================
# HTML Reflection
# ============================================================

def reflect_html(html_code, design_brief, issues):
    """用 qwen3.7-plus 修复 HTML 中的问题。

    Returns:
        tuple: (fixed_html, changed: bool)
    """
    if not issues:
        return html_code, False

    issues_text = "\n".join(f"- {issue}" for issue in issues)
    user_prompt = V6_HTML_REFLECTION_USER.format(
        design_brief=design_brief[:3000],
        html_code=html_code,
        issues_list=issues_text,
    )

    response = call_qwen(user_prompt, V6_HTML_REFLECTION_SYSTEM)
    if not response:
        print("      [HTML REFLECT] No response from qwen, keeping original")
        return html_code, False

    # Clean markdown wrappers
    fixed_html = response.strip()
    if fixed_html.startswith("```"):
        fixed_html = re.sub(r"^```\w*\n?", "", fixed_html)
        fixed_html = re.sub(r"\n?```$", "", fixed_html)
        fixed_html = fixed_html.strip()

    # Validate: must have <html and <img
    if "<img" not in fixed_html or "<html" not in fixed_html.lower():
        print("      [HTML REFLECT] Reflected HTML appears invalid, keeping original")
        return html_code, False

    return fixed_html, True


# ============================================================
# Image Reflection
# ============================================================

def reflect_images(project_dir, planner_output, image_issues_context):
    """重新生成低分图片。

    Returns:
        bool: True if any images were regenerated
    """
    if not image_issues_context:
        return False

    vci_instruction = image_issues_context.get("vci_instruction", "")
    vci_type = image_issues_context.get("vci_type", "")
    vcif_score = image_issues_context.get("vcif_score", 0)
    ipq_score = image_issues_context.get("ipq_score", 0)

    # Generate feedback via qwen3.7-plus
    criteria = CRITERIA_DESC.get(vci_type, "Improve overall image quality and consistency.")
    feedback_prompt = V6_IMAGE_FEEDBACK_PROMPT.format(
        instruction=vci_instruction,
        instruction_type=vci_type,
        vcif_score=vcif_score,
        ipq_score=ipq_score,
        criteria=criteria,
    )

    feedback = None
    try:
        from openai import OpenAI

        client = OpenAI(api_key=EVAMUX_KEY, base_url=EVAMUX_URL)
        resp = client.chat.completions.create(
            model="qwen3.7-plus",
            messages=[{"role": "user", "content": feedback_prompt}],
            max_tokens=512,
            temperature=0.0,
        )
        raw = resp.choices[0].message.content.strip()
        if raw.startswith("```"):
            lines = raw.split("\n")
            raw = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])
        feedback = json.loads(raw)
        print(f"      [IMG FEEDBACK] {feedback.get('overall_issue', 'N/A')[:80]}")
    except Exception as e:
        print(f"      [IMG FEEDBACK ERROR] {e}")
        feedback = {
            "overall_issue": "Improve image quality and adherence to visual content instruction",
            "specific_feedback": [],
            "key_requirements": [vci_instruction[:200]] if vci_instruction else [],
        }

    # Regenerate each image
    img_gen_tasks = planner_output.get("image_generation", [])
    regen_count = 0
    for img_task in img_gen_tasks:
        save_path = os.path.join(project_dir, img_task["save_path"])
        original_prompt = img_task.get("prompt", "")
        size = img_task.get("size", "1024x1024")

        success = regenerate_image(original_prompt, feedback, save_path, size)
        if success:
            regen_count += 1
            print(f"      [IMG REGEN] OK: {img_task['save_path']}")
        else:
            print(f"      [IMG REGEN] FAIL: {img_task['save_path']}")

    return regen_count > 0


# ============================================================
# Single Sample Evaluation (reuse evaluate_v6_gemini functions)
# ============================================================

def evaluate_single_sample(item, project_dir):
    """评估单个样本，返回 6 大指标结果 + html_code。

    Returns:
        tuple: (eval_result: dict, html_code: str)
    """
    html_path = os.path.join(project_dir, "main.html")
    screenshot_path = os.path.join(project_dir, "screenshot.jpg")

    with open(html_path, "r", encoding="utf-8") as f:
        html_code = f.read()

    # Ensure screenshot exists
    if not os.path.exists(screenshot_path):
        generate_screenshot(html_path, screenshot_path)

    # Collect images
    source_image_path = None
    source_img_dir = os.path.join(project_dir, "source_images")
    if os.path.exists(source_img_dir):
        src_imgs = [
            os.path.join(source_img_dir, f)
            for f in os.listdir(source_img_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        if src_imgs:
            source_image_path = sorted(src_imgs)[0]

    if not source_image_path:
        src_rel = item.get("source_image", "")
        local_src = os.path.join(project_dir, src_rel)
        if os.path.exists(local_src):
            source_image_path = local_src
        elif os.path.exists(src_rel):
            source_image_path = src_rel

    assets_dir = os.path.join(project_dir, "assets")
    gen_images = []
    if os.path.exists(assets_dir):
        gen_images = sorted(
            [
                os.path.join(assets_dir, f)
                for f in os.listdir(assets_dir)
                if f.lower().endswith((".png", ".jpg", ".jpeg"))
            ]
        )

    result = {"index": item["index"]}

    # 1. WCA
    print("    [1/6] WCA...", end=" ", flush=True)
    wca_score, _ = eval_wca(screenshot_path)
    result["wca"] = wca_score
    print(f"=> {wca_score}")
    time.sleep(2)

    # 2. WDQ
    print("    [2/6] WDQ...", end=" ", flush=True)
    wdq_avg, wdq_sub, _ = eval_wdq(screenshot_path)
    result["wdq"] = {"average_score": wdq_avg, "sub_scores": wdq_sub}
    print(f"=> {wdq_avg}")
    time.sleep(2)

    # 3. WIF
    print("    [3/6] WIF...", end=" ", flush=True)
    user_instructions = item.get("user_instructions", [])
    if user_instructions:
        wif_result = eval_wif_v6(html_code, user_instructions)
        result["wif"] = wif_result
        print(f"=> {wif_result['overall']:.4f}")
    else:
        result["wif"] = {"overall": 0, "error": "no instructions"}
        print("=> SKIP (no instructions)")
    time.sleep(2)

    # 4. VCIF
    print("    [4/6] VCIF...", end=" ", flush=True)
    vci_type = item.get("visual_content_instruction_type", "")
    vci_instruction = item.get("visual_content_instruction", "")
    if vci_type and vci_instruction and source_image_path and gen_images:
        vcif_score, _ = eval_vcif(source_image_path, gen_images, vci_type, vci_instruction)
        result["vcif"] = {"score": vcif_score, "type": vci_type}
        print(f"=> {vcif_score}")
    else:
        result["vcif"] = {"score": None, "error": "missing data", "type": vci_type}
        print("=> SKIP")
    time.sleep(2)

    # 5. IPQ
    print("    [5/6] IPQ...", end=" ", flush=True)
    if gen_images:
        ipq_avg, ipq_scores = eval_ipq(gen_images)
        result["ipq"] = {"average_score": ipq_avg, "per_image_scores": ipq_scores}
        print(f"=> {ipq_avg}")
    else:
        result["ipq"] = {"average_score": None, "error": "no generated images"}
        print("=> SKIP")
    time.sleep(2)

    # 6. DDQ
    print("    [6/6] DDQ...", end=" ", flush=True)
    design_instructions = item.get("design_instructions", [])
    if design_instructions:
        ddq_score, ddq_detail, _ = eval_ddq(
            screenshot_path, html_code, design_instructions, source_image_path
        )
        result["ddq"] = {
            "score": ddq_score,
            "design_goal_score": ddq_detail.get("design_goal_score") if ddq_detail else None,
            "conflict_resolution_score": ddq_detail.get("conflict_resolution_score") if ddq_detail else None,
            "adaptive_design_score": ddq_detail.get("adaptive_design_score") if ddq_detail else None,
            "reasoning": ddq_detail.get("reasoning") if ddq_detail else None,
        }
        print(f"=> {ddq_score}")
    else:
        result["ddq"] = {"score": None, "error": "no design instructions"}
        print("=> SKIP")

    return result, html_code


# ============================================================
# Reflection Loop
# ============================================================

def run_reflection_loop(item, project_dir, max_rounds):
    """对单个样本运行反思循环。

    Returns:
        dict: {round_id: {"eval": eval_result, "html": html_code}}
    """
    index = item["index"]
    design_brief = item.get("final_user_instruction", "")

    # Round 0: initial evaluation
    print(f"\n  [Round 0] Initial evaluation...")
    eval_r0, html_r0 = evaluate_single_sample(item, project_dir)
    all_rounds = {0: {"eval": eval_r0, "html": html_r0}}

    issues_r0 = extract_issues(eval_r0, item, html_r0)
    img_issues_r0, img_ctx_r0 = extract_image_issues(eval_r0, item)
    print(f"    Issues: {len(issues_r0)} HTML, need_image_regen={img_issues_r0}")

    if not issues_r0 and not img_issues_r0:
        print(f"    No issues found, skipping reflection")
        return all_rounds

    # Load planner_output for image regeneration
    planner_path = os.path.join(project_dir, "planner_output.json")
    planner_output = {}
    if os.path.exists(planner_path):
        with open(planner_path, "r") as f:
            planner_output = json.load(f)

    for round_id in range(1, max_rounds + 1):
        print(f"\n  [Round {round_id}] Reflecting...")

        # Snapshot
        snapshot_dir = os.path.join(project_dir, f".reflection_snapshots", f"r{round_id}")
        os.makedirs(snapshot_dir, exist_ok=True)
        shutil.copy2(
            os.path.join(project_dir, "main.html"),
            os.path.join(snapshot_dir, "main_pre_reflect.html"),
        )

        # Get previous round's issues
        prev_round = round_id - 1
        prev_eval = all_rounds[prev_round]["eval"]
        prev_html = all_rounds[prev_round]["html"]
        prev_issues = extract_issues(prev_eval, item, prev_html)
        prev_img_issues, prev_img_ctx = extract_image_issues(prev_eval, item)

        current_html = prev_html

        # Step C: HTML reflection
        if prev_issues:
            print(f"    HTML reflection: {len(prev_issues)} issues to fix")
            fixed_html, html_changed = reflect_html(current_html, design_brief, prev_issues)
            if html_changed:
                current_html = fixed_html
                with open(os.path.join(project_dir, "main.html"), "w", encoding="utf-8") as f:
                    f.write(current_html)
                print(f"    HTML updated ({len(current_html)} chars)")
            else:
                print(f"    HTML unchanged (reflection failed or no changes)")

        # Step D: Image reflection
        if prev_img_issues:
            print(f"    Image reflection: regenerating images")
            img_changed = reflect_images(project_dir, planner_output, prev_img_ctx)
            if img_changed:
                print(f"    Images regenerated")

        # Step E: Re-screenshot
        screenshot_path = os.path.join(project_dir, "screenshot.jpg")
        if os.path.exists(screenshot_path):
            os.remove(screenshot_path)
        generate_screenshot(os.path.join(project_dir, "main.html"), screenshot_path)

        # Step F: Re-evaluate
        print(f"    Re-evaluating...")
        eval_ri, html_ri = evaluate_single_sample(item, project_dir)
        all_rounds[round_id] = {"eval": eval_ri, "html": html_ri}

        # Save snapshot of reflected html
        shutil.copy2(
            os.path.join(project_dir, "main.html"),
            os.path.join(snapshot_dir, "main_post_reflect.html"),
        )

        # Check if all issues resolved
        new_issues = extract_issues(eval_ri, item, html_ri)
        new_img_issues, _ = extract_image_issues(eval_ri, item)
        if not new_issues and not new_img_issues:
            print(f"    All issues resolved!")
            break

        print(f"    Remaining: {len(new_issues)} HTML issues, need_image_regen={new_img_issues}")

    return all_rounds


# ============================================================
# Best Round Selection
# ============================================================

def composite_score(eval_result):
    """Calculate composite score for round comparison."""
    wif = eval_result.get("wif", {})
    wif_val = wif.get("overall", 0) if isinstance(wif, dict) else 0

    ddq = eval_result.get("ddq", {})
    ddq_val = ddq.get("score", 0) if isinstance(ddq, dict) else 0
    if ddq_val is None:
        ddq_val = 0

    wca_val = eval_result.get("wca", 0) or 0

    wdq = eval_result.get("wdq", {})
    wdq_val = wdq.get("average_score", 0) if isinstance(wdq, dict) else 0
    if wdq_val is None:
        wdq_val = 0

    return (wif_val + ddq_val / 10.0 + wca_val / 10.0 + wdq_val / 10.0) / 4.0


def pick_best_round(all_rounds):
    """Pick best round by composite score."""
    best_round = 0
    best_score = -1

    for round_id, data in all_rounds.items():
        score = composite_score(data["eval"])
        ev = data["eval"]
        wif = ev.get("wif", {})
        wif_val = wif.get("overall", 0) if isinstance(wif, dict) else 0
        ddq_val = ev.get("ddq", {}).get("score", 0) if isinstance(ev.get("ddq"), dict) else 0
        wca_val = ev.get("wca", 0) or 0
        wdq_val = ev.get("wdq", {}).get("average_score", 0) if isinstance(ev.get("wdq"), dict) else 0
        print(
            f"    Round {round_id}: composite={score:.4f} "
            f"(WIF={wif_val:.3f}, DDQ={ddq_val}, WCA={wca_val}, WDQ={wdq_val})"
        )

        if score > best_score:
            best_score = score
            best_round = round_id

    return best_round


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="v6 Generation + Reflection Loop (WCA/WDQ/WIF/VCIF/IPQ/DDQ driven)"
    )
    parser.add_argument("--data-path", type=str, default=None, help="JSONL for generation")
    parser.add_argument("--benchmark-path", type=str, required=True)
    parser.add_argument("--save-dir", type=str, required=True)
    parser.add_argument("--inference-dir", type=str, default=None, help="Use existing output")
    parser.add_argument("--agent-version", default="AGENTS_PROMPT_V6")
    parser.add_argument("--planner-model", default="qwen3.7-plus")
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--start-index", type=int, default=None)
    parser.add_argument("--end-index", type=int, default=None)
    parser.add_argument("--vcif-threshold", type=int, default=6, help="VCIF threshold for image regen")
    parser.add_argument("--ipq-threshold", type=int, default=6, help="IPQ threshold for image regen")
    args = parser.parse_args()

    # Load benchmark
    with open(args.benchmark_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    if args.start_index is not None or args.end_index is not None:
        s = args.start_index or 0
        e = args.end_index or len(dataset)
        dataset = dataset[s:e]
        print(f"Slicing dataset: [{s}:{e}] -> {len(dataset)} samples")

    print(f"=== v6 Generation + Reflection Loop ===")
    print(f"Samples: {len(dataset)}")
    print(f"Max rounds: {args.max_rounds}")
    print(f"Skip generation: {args.skip_generation}")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Phase 1: Generation (if not skipped)
    if not args.skip_generation:
        if not args.data_path:
            print("[ERROR] --data-path required when not skipping generation")
            sys.exit(1)
        print(f"\n{'='*60}")
        print("Phase 1: Generation")
        print(f"{'='*60}")
        gen_cmd = (
            f"python workflow/run_generation.py "
            f"--data-path {args.data_path} "
            f"--save-dir {args.save_dir} "
            f"--agent-version {args.agent_version} "
            f"--planner-model {args.planner_model}"
        )
        print(f"Running: {gen_cmd}")
        ret = os.system(gen_cmd)
        if ret != 0:
            print(f"[ERROR] Generation failed with code {ret}")
            sys.exit(1)
        print("Generation complete.")

    inference_dir = args.inference_dir or args.save_dir

    # Phase 2-3: Evaluation + Reflection Loop
    print(f"\n{'='*60}")
    print("Phase 2-3: Evaluation + Reflection Loop")
    print(f"{'='*60}")

    all_final_results = {}
    reflection_log = []

    for item in dataset:
        index = item["index"]
        project_dir = os.path.join(inference_dir, str(index).zfill(3))

        if not os.path.exists(os.path.join(project_dir, "main.html")):
            print(f"\n[SKIP] {index}: no main.html found")
            continue

        print(f"\n{'='*60}")
        print(f"Sample {index}: Reflection loop (max {args.max_rounds} rounds)")
        print(f"{'='*60}")

        all_rounds = run_reflection_loop(item, project_dir, args.max_rounds)

        # Phase 4: Pick best round
        print(f"\n  === Round Comparison ===")
        best_round = pick_best_round(all_rounds)
        print(f"  Best round: {best_round}")

        # Restore best round's main.html
        if best_round > 0:
            best_html = all_rounds[best_round]["html"]
            with open(os.path.join(project_dir, "main.html"), "w", encoding="utf-8") as f:
                f.write(best_html)
            # Re-screenshot
            screenshot_path = os.path.join(project_dir, "screenshot.jpg")
            if os.path.exists(screenshot_path):
                os.remove(screenshot_path)
            generate_screenshot(os.path.join(project_dir, "main.html"), screenshot_path)
            print(f"  Restored best round {best_round} HTML + screenshot")

        all_final_results[index] = all_rounds[best_round]["eval"]

        # Log
        rounds_summary = {}
        for rid, d in all_rounds.items():
            ev = d["eval"]
            wif = ev.get("wif", {})
            ddq = ev.get("ddq", {})
            wdq = ev.get("wdq", {})
            rounds_summary[rid] = {
                "wca": ev.get("wca"),
                "wdq": wdq.get("average_score") if isinstance(wdq, dict) else None,
                "wif": wif.get("overall") if isinstance(wif, dict) else None,
                "vcif": ev.get("vcif", {}).get("score") if isinstance(ev.get("vcif"), dict) else ev.get("vcif"),
                "ipq": ev.get("ipq", {}).get("average_score") if isinstance(ev.get("ipq"), dict) else ev.get("ipq"),
                "ddq": ddq.get("score") if isinstance(ddq, dict) else None,
                "composite": composite_score(ev),
            }
        reflection_log.append({
            "index": index,
            "best_round": best_round,
            "total_rounds": len(all_rounds) - 1,
            "rounds_summary": rounds_summary,
        })

        # Incremental save
        output_dir = os.path.join(inference_dir, "reflection_eval")
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "eval_result_gemini_v6.json"), "w", encoding="utf-8") as f:
            json.dump(all_final_results, f, indent=2, ensure_ascii=False)
        with open(os.path.join(output_dir, "reflection_log.json"), "w", encoding="utf-8") as f:
            json.dump(reflection_log, f, indent=2, ensure_ascii=False)

    # Phase 5: Final summary
    print(f"\n{'='*60}")
    print("Phase 5: Final Summary")
    print(f"{'='*60}")

    output_dir = os.path.join(inference_dir, "reflection_eval")
    os.makedirs(output_dir, exist_ok=True)

    # Calculate averages
    wca_scores = [r.get("wca") for r in all_final_results.values() if r.get("wca") is not None]
    wdq_scores = [r.get("wdq", {}).get("average_score") for r in all_final_results.values()
                  if isinstance(r.get("wdq"), dict) and r["wdq"].get("average_score") is not None]
    wif_scores = [r.get("wif", {}).get("overall") for r in all_final_results.values()
                  if isinstance(r.get("wif"), dict) and r["wif"].get("overall") is not None]
    vcif_scores = [r.get("vcif", {}).get("score") for r in all_final_results.values()
                   if isinstance(r.get("vcif"), dict) and r["vcif"].get("score") is not None]
    ipq_scores = [r.get("ipq", {}).get("average_score") for r in all_final_results.values()
                  if isinstance(r.get("ipq"), dict) and r["ipq"].get("average_score") is not None]
    ddq_scores = [r.get("ddq", {}).get("score") for r in all_final_results.values()
                  if isinstance(r.get("ddq"), dict) and r["ddq"].get("score") is not None]

    summary = {
        "num_evaluated": len(all_final_results),
        "evaluation_model": ROUTIFY_MODEL,
        "WCA_avg": round(sum(wca_scores) / len(wca_scores), 2) if wca_scores else None,
        "WDQ_avg": round(sum(wdq_scores) / len(wdq_scores), 2) if wdq_scores else None,
        "WIF_avg": round(sum(wif_scores) / len(wif_scores), 4) if wif_scores else None,
        "VCIF_avg": round(sum(vcif_scores) / len(vcif_scores), 2) if vcif_scores else None,
        "IPQ_avg": round(sum(ipq_scores) / len(ipq_scores), 2) if ipq_scores else None,
        "DDQ_avg": round(sum(ddq_scores) / len(ddq_scores), 2) if ddq_scores else None,
        "timestamp": datetime.now().isoformat(),
    }

    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Print summary
    print(f"\n=== v6 Reflection Evaluation Summary ({len(all_final_results)} samples) ===")
    for k, v in summary.items():
        if k not in ("num_evaluated", "evaluation_model", "timestamp"):
            print(f"  {k}: {v}")

    print(f"\n=== Reflection Log ===")
    for entry in reflection_log:
        idx = entry["index"]
        best = entry["best_round"]
        total = entry["total_rounds"]
        rounds = entry["rounds_summary"]
        r0 = rounds.get(0, {})
        r_best = rounds.get(best, {})
        print(
            f"  Sample {idx}: best=round{best} (of {total} rounds), "
            f"composite r0={r0.get('composite', 0):.4f} -> r{best}={r_best.get('composite', 0):.4f}"
        )

    print(f"\n=== Output Files ===")
    print(f"  {output_dir}/eval_result_gemini_v6.json")
    print(f"  {output_dir}/reflection_log.json")
    print(f"  {output_dir}/summary.json")


if __name__ == "__main__":
    main()
