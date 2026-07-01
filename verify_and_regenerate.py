"""
图片验证与迭代重绘脚本
在图片生成后，主agent（qwen3.7-plus）验证图片是否符合 visual_content_instruction，
不符合则输出结构化修改意见，驱动图像模型重新生成，最多重试3次。

输出：
  - verify_result.json: 验证循环详细结果（迭代次数、通过率、修改原因）
  - 更新后的图片文件（替换到 assets/ 目录）

用法:
  cd MM-WebAgent-main
  source setup_env.sh
  python verify_and_regenerate.py \
    --benchmark_path ../ProductWebGen-main/ProductWebGen_benchmark_15.json \
    --inference_result_path outputs/pwg_15 \
    --output_path outputs/pwg_15_verify_results \
    --max_retries 3 --pass_threshold 3
"""
import json
import os
import sys
import base64
import argparse
import time
import shutil
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

# === 直接加载 ProductWebGen 的 prompt 模块 ===
REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
PWG_ROOT = os.path.join(REPO_ROOT, "../ProductWebGen-main")
_prompt_path = os.path.join(PWG_ROOT, "utils", "prompt.py")
import importlib.util
_spec = importlib.util.spec_from_file_location("pwg_prompts", _prompt_path)
_pwg_prompts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pwg_prompts)

# VCIF 评估 prompts（用于验证）
VCIF_PROMPTS = {
    "model": _pwg_prompts.character_prompt,
    "viewpoint": _pwg_prompts.angle_prompt,
    "watermark": _pwg_prompts.watermark_prompt,
    "background": _pwg_prompts.background_prompt,
}

# === 反馈生成 prompt ===
FEEDBACK_PROMPT = """You are an expert AI image quality reviewer. You have evaluated a set of AI-generated product images against a visual content instruction, and the score is {score}/5 (pass threshold is {threshold}/5).

**Visual Content Instruction:**
{instruction}

**Instruction Type:** {instruction_type}

**Evaluation Criteria for this type:**
{criteria}

Based on the images and the instruction, please provide structured feedback for regenerating the images. Your feedback must be:
1. **Specific**: Point out exactly what is wrong or missing
2. **Actionable**: Describe what needs to change in concrete terms
3. **Prioritized**: List the most critical issues first

Output your feedback in the following JSON format:
{{
  "overall_issue": "Brief summary of the main problem",
  "specific_feedback": [
    "Actionable instruction 1 for image regeneration",
    "Actionable instruction 2 for image regeneration",
    ...
  ],
  "key_requirements": [
    "Critical requirement 1 that MUST be satisfied",
    "Critical requirement 2 that MUST be satisfied",
    ...
  ]
}}

Output ONLY the JSON object, nothing else."""

CRITERIA_DESC = {
    "model": "Evaluate: 1) Does each image feature a real-life model showcasing the product? 2) Is the model the EXACT SAME person across all images (consistent hair, skin tone, body type, facial features)?",
    "viewpoint": "Evaluate: 1) Does the image sequence follow the specified viewpoint change (rotation/zoom/pan)? 2) Is the transition smooth, logical, and progressive?",
    "watermark": "Evaluate: 1) Does each image have the specified watermark (position, shape, color, transparency)? 2) Is the watermark absolutely identical across all images?",
    "background": "Evaluate: 1) Does each background match the instruction description? 2) Are key background elements consistent/identical across all images?",
}

# === API 配置 ===
from openai import OpenAI

def get_text_client():
    """获取文本模型客户端（qwen3.7-plus for verification）"""
    api_key = os.getenv("OPENAI_API_KEY", "sk-20l5-nVm44PF94MHMPejQA")
    base_url = os.getenv("OPENAI_BASE_URL", "https://evamux.alibaba-inc.com/v1")
    return OpenAI(api_key=api_key, base_url=base_url)


def encode_image_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def verify_images(text_client, instruction, instruction_type, image_paths):
    """
    使用 qwen3.7-plus 验证图片是否符合 visual_content_instruction。
    返回 0-5 的整数分数。
    """
    prompt_template = VCIF_PROMPTS.get(instruction_type)
    if not prompt_template:
        print(f"  [WARN] Unknown VCIF type: {instruction_type}, skipping verification")
        return None

    filled_prompt = prompt_template.replace("{global_pattern}", instruction)

    content = [{"type": "text", "text": filled_prompt}]
    for path in image_paths:
        if not os.path.exists(path):
            continue
        b64 = encode_image_b64(path)
        ext = os.path.splitext(path)[1].lower()
        mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mime};base64,{b64}"}
        })

    try:
        resp = text_client.chat.completions.create(
            model="qwen3.7-plus",
            messages=[{"role": "user", "content": content}],
            max_tokens=64,
        )
        raw = resp.choices[0].message.content.strip()
        score = int(raw)
        return max(0, min(5, score))
    except Exception as e:
        print(f"  [ERROR] Verification failed: {e}")
        return None


def generate_feedback(text_client, instruction, instruction_type, score, threshold):
    """
    使用 qwen3.7-plus 生成结构化修改意见。
    返回 JSON dict。
    """
    criteria = CRITERIA_DESC.get(instruction_type, "")
    prompt = FEEDBACK_PROMPT.format(
        score=score,
        threshold=threshold,
        instruction=instruction,
        instruction_type=instruction_type,
        criteria=criteria,
    )

    try:
        resp = text_client.chat.completions.create(
            model="qwen3.7-plus",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
        )
        raw = resp.choices[0].message.content.strip()
        # 尝试解析 JSON
        # 去掉可能的 markdown 代码块
        if raw.startswith("```"):
            lines = raw.split("\n")
            raw = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])
        return json.loads(raw)
    except Exception as e:
        print(f"  [ERROR] Feedback generation failed: {e}")
        return {"overall_issue": "Verification failed", "specific_feedback": [], "key_requirements": []}


def regenerate_image(original_prompt, feedback, save_path, size="1024x1024", reference_image_path=None):
    """
    使用 gpt-image-2 重新生成图片。
    将原始 prompt + 反馈合并为新 prompt。
    如果提供 reference_image_path 且文件存在，使用 /images/edits API（编辑模式，保持 VCI 一致性）。
    否则使用 /images/generations API（生成模式）。
    """
    import requests as req_lib
    # 构建增强 prompt
    enhanced_prompt = original_prompt
    if feedback:
        enhancements = []
        if feedback.get("overall_issue"):
            enhancements.append(f"IMPORTANT FIX: {feedback['overall_issue']}")
        for fb in feedback.get("specific_feedback", []):
            enhancements.append(f"- {fb}")
        for req in feedback.get("key_requirements", []):
            enhancements.append(f"MUST: {req}")
        if enhancements:
            enhanced_prompt = original_prompt + "\n\n[CRITICAL REQUIREMENTS FOR REGENERATION]\n" + "\n".join(enhancements)

    model = os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-2")
    image_base = os.getenv("OPENAI_IMAGE_BASE_URL", "https://routify.alibaba-inc.com/protocol/openai/v1")
    api_key = os.getenv("OPENAI_IMAGE_API_KEY", "sk-9eba1adb38fa4cb1af5dca05f58f8472")

    # 编辑模式一致性指令
    edit_suffix = (
        "\n\nIMPORTANT: Use the provided reference image as a base. "
        "Keep the same model, pose, background, and lighting identical to the reference. "
        "Only change what's necessary to match the description above."
    )

    try:
        if reference_image_path and os.path.exists(reference_image_path):
            # 编辑模式：/images/edits API，以参考图为基础做编辑
            url = f"{image_base.rstrip('/')}/images/edits"
            headers = {"Authorization": f"Bearer {api_key}"}  # multipart，不设 Content-Type
            edit_prompt = enhanced_prompt + edit_suffix
            with open(reference_image_path, "rb") as img_file:
                files = {"image": (os.path.basename(reference_image_path), img_file, "image/png")}
                data = {
                    "model": model,
                    "prompt": edit_prompt,
                    "size": size,
                    "n": "1",
                    "response_format": "b64_json",
                }
                resp = req_lib.post(url, headers=headers, files=files, data=data, timeout=180)
        else:
            # 生成模式：/images/generations API（原有逻辑）
            url = f"{image_base.rstrip('/')}/images/generations"
            headers = {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            }
            payload = {
                "model": model,
                "prompt": enhanced_prompt,
                "size": size,
                "n": 1,
                "response_format": "b64_json",
            }
            resp = req_lib.post(url, headers=headers, json=payload, timeout=120)

        resp.raise_for_status()
        data = resp.json()
        img_data = base64.b64decode(data["data"][0]["b64_json"])
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "wb") as f:
            f.write(img_data)
        return True
    except Exception as e:
        print(f"  [ERROR] Image regeneration failed: {e}")
        return False


def process_sample(sample, inference_path, text_client, max_retries, pass_threshold):
    """
    处理单个样本的验证-重绘循环。
    返回详细的验证结果 dict。
    """
    index = sample["index"]
    idx_str = str(index).zfill(3)
    instruction = sample.get("visual_content_instruction", "")
    instruction_type = sample.get("visual_content_instruction_type", "")
    source_image_rel = sample.get("source_image", "")

    item_dir = os.path.join(inference_path, idx_str)
    assets_dir = os.path.join(item_dir, "assets")
    planner_path = os.path.join(item_dir, "planner_output.json")

    # 加载 planner 输出（获取原始图片生成 prompt）
    if not os.path.exists(planner_path):
        print(f"  [SKIP] No planner_output.json for index {index}")
        return None

    with open(planner_path, "r") as f:
        planner_data = json.load(f)
    img_gen_tasks = planner_data.get("image_generation", [])

    # 收集生成的图片
    gen_images = []
    if os.path.exists(assets_dir):
        gen_images = sorted([
            os.path.join(assets_dir, f)
            for f in os.listdir(assets_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ])

    if not gen_images:
        print(f"  [SKIP] No generated images for index {index}")
        return None

    # 原图路径
    source_image_path = None
    local_src = os.path.join(item_dir, source_image_rel)
    if os.path.exists(local_src):
        source_image_path = local_src
    elif os.path.exists(source_image_rel):
        source_image_path = source_image_rel

    # 验证用的图片列表（原图 + 生成图）
    verify_image_paths = []
    if source_image_path:
        verify_image_paths.append(source_image_path)
    verify_image_paths.extend(gen_images)

    result = {
        "index": index,
        "instruction_type": instruction_type,
        "instruction": instruction,
        "iterations": [],
        "final_score": None,
        "passed": False,
        "total_retries": 0,
        "regenerated_images": [],
    }

    # 备份原始图片（首次验证前）
    backup_dir = os.path.join(item_dir, "assets_backup")
    if not os.path.exists(backup_dir):
        shutil.copytree(assets_dir, backup_dir)

    for attempt in range(max_retries + 1):
        iteration = {
            "attempt": attempt + 1,
            "score": None,
            "passed": False,
            "feedback": None,
            "regenerated": [],
        }

        # Step 1: 验证
        print(f"  [Attempt {attempt + 1}/{max_retries + 1}] Verifying...")
        score = verify_images(text_client, instruction, instruction_type, verify_image_paths)
        iteration["score"] = score

        if score is None:
            print(f"  [WARN] Verification returned None, skipping")
            result["iterations"].append(iteration)
            break

        print(f"  Score: {score}/5 (threshold: {pass_threshold}/5)")

        if score >= pass_threshold:
            iteration["passed"] = True
            result["iterations"].append(iteration)
            result["final_score"] = score
            result["passed"] = True
            result["total_retries"] = attempt
            print(f"  ✓ PASSED")
            break

        # Step 2: 生成反馈
        print(f"  Generating feedback...")
        feedback = generate_feedback(text_client, instruction, instruction_type, score, pass_threshold)
        iteration["feedback"] = feedback
        print(f"  Feedback: {feedback.get('overall_issue', 'N/A')}")

        # Step 3: 重新生成图片
        if attempt < max_retries:
            print(f"  Regenerating images with feedback...")
            for i, img_task in enumerate(img_gen_tasks):
                save_path = os.path.join(item_dir, img_task["save_path"])
                original_prompt = img_task.get("prompt", "")
                size = img_task.get("size", "1024x1024")

                success = regenerate_image(original_prompt, feedback, save_path, size)
                iteration["regenerated"].append({
                    "file": img_task["save_path"],
                    "success": success,
                })
                if success:
                    result["regenerated_images"].append(img_task["save_path"])
                    print(f"    ✓ {img_task['save_path']}")
                else:
                    print(f"    ✗ {img_task['save_path']}")

            # 更新验证用的图片列表
            gen_images = sorted([
                os.path.join(assets_dir, f)
                for f in os.listdir(assets_dir)
                if f.lower().endswith((".png", ".jpg", ".jpeg"))
            ])
            verify_image_paths = []
            if source_image_path:
                verify_image_paths.append(source_image_path)
            verify_image_paths.extend(gen_images)

            # API 调用间隔
            time.sleep(2)

        result["iterations"].append(iteration)

    if not result["passed"]:
        result["final_score"] = result["iterations"][-1]["score"] if result["iterations"] else None
        result["total_retries"] = max_retries

    return result


def main():
    parser = argparse.ArgumentParser(description="Image verification and regeneration loop")
    parser.add_argument("--benchmark_path", type=str, required=True)
    parser.add_argument("--inference_result_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--max_retries", type=int, default=3, help="Maximum regeneration attempts")
    parser.add_argument("--pass_threshold", type=int, default=3, help="Minimum score to pass (0-5)")
    args = parser.parse_args()

    # 加载 benchmark
    with open(args.benchmark_path, "r") as f:
        dataset = json.load(f)

    os.makedirs(args.output_path, exist_ok=True)

    print(f"=== Image Verification & Regeneration Loop ===")
    print(f"Samples: {len(dataset)}")
    print(f"Max retries: {args.max_retries}")
    print(f"Pass threshold: {args.pass_threshold}/5")
    print(f"Inference path: {args.inference_result_path}")
    print(f"Output path: {args.output_path}")

    text_client = get_text_client()

    all_results = []
    for sample in tqdm(dataset, desc="Verifying"):
        print(f"\n{'='*60}")
        print(f"Index: {sample['index']} | Type: {sample.get('visual_content_instruction_type', 'N/A')}")
        print(f"{'='*60}")

        result = process_sample(
            sample, args.inference_result_path,
            text_client,
            args.max_retries, args.pass_threshold,
        )
        if result:
            all_results.append(result)

    # === 汇总统计 ===
    total = len(all_results)
    passed = sum(1 for r in all_results if r["passed"])
    pass_rate = passed / total if total > 0 else 0

    # 按类型统计
    by_type = {}
    for r in all_results:
        t = r["instruction_type"]
        if t not in by_type:
            by_type[t] = {"total": 0, "passed": 0, "scores": [], "retries": []}
        by_type[t]["total"] += 1
        if r["passed"]:
            by_type[t]["passed"] += 1
        if r["final_score"] is not None:
            by_type[t]["scores"].append(r["final_score"])
        by_type[t]["retries"].append(r["total_retries"])

    type_summary = {}
    for t, stats in by_type.items():
        avg_score = sum(stats["scores"]) / len(stats["scores"]) if stats["scores"] else 0
        avg_retries = sum(stats["retries"]) / len(stats["retries"]) if stats["retries"] else 0
        type_summary[t] = {
            "total": stats["total"],
            "passed": stats["passed"],
            "pass_rate": stats["passed"] / stats["total"] if stats["total"] > 0 else 0,
            "avg_final_score": avg_score,
            "avg_retries": avg_retries,
        }

    summary = {
        "total_samples": total,
        "passed_after_verification": passed,
        "overall_pass_rate": pass_rate,
        "avg_retries": sum(r["total_retries"] for r in all_results) / total if total > 0 else 0,
        "by_type": type_summary,
    }

    # 保存结果
    verify_result = {
        "summary": summary,
        "detailed_results": all_results,
    }
    with open(os.path.join(args.output_path, "verify_result.json"), "w") as f:
        json.dump(verify_result, f, indent=2, ensure_ascii=False)

    # 打印汇总
    print(f"\n{'='*60}")
    print(f"=== Verification Loop Summary ===")
    print(f"{'='*60}")
    print(f"Total samples: {total}")
    print(f"Passed (after loop): {passed}/{total} ({pass_rate:.1%})")
    print(f"Avg retries: {summary['avg_retries']:.1f}")
    print(f"\nBy type:")
    for t, s in type_summary.items():
        print(f"  {t}: pass_rate={s['pass_rate']:.1%}, avg_score={s['avg_final_score']:.2f}, avg_retries={s['avg_retries']:.1f}")
    print(f"\nResults saved to: {args.output_path}/verify_result.json")


if __name__ == "__main__":
    main()
