"""
ProductWebGen 五维评估脚本 - 适配 MM-WebAgent 输出格式
使用 qwen3.7-plus (evamux) 进行评估

用法:
  conda run -n webgen python evaluate_pwg.py \
    --benchmark_path ../ProductWebGen-main/ProductWebGen_benchmark.json \
    --inference_result_path outputs/pwg_test \
    --output_path outputs/pwg_eval_results \
    --start 0 --end 1
"""
import json
import os
import base64
import argparse
from tqdm import tqdm
from pathlib import Path
from PIL import Image
from playwright.sync_api import sync_playwright

# === API 配置 ===
API_KEY = "sk-20l5-nVm44PF94MHMPejQA"
BASE_URL = "https://evamux.alibaba-inc.com/v1"
MODEL = "qwen3.7-plus"

import sys
import importlib.util

# 直接加载 ProductWebGen 的 prompt 模块（避免 utils 包名冲突）
PWG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../ProductWebGen-main"))
_prompt_path = os.path.join(PWG_ROOT, "utils", "prompt.py")
_spec = importlib.util.spec_from_file_location("pwg_prompts", _prompt_path)
_pwg_prompts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pwg_prompts)
WCA_PROMPT = _pwg_prompts.WCA_PROMPT
WDQ_PROMPT = _pwg_prompts.WDQ_PROMPT
WIF_PROMPT = _pwg_prompts.WIF_PROMPT
character_prompt = _pwg_prompts.character_prompt
angle_prompt = _pwg_prompts.angle_prompt
watermark_prompt = _pwg_prompts.watermark_prompt
background_prompt = _pwg_prompts.background_prompt

try:
    from openai import OpenAI
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
except ImportError:
    import requests
    client = None


def encode_image_to_base64(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode('utf-8')


def llm_evaluate(prompt, image_paths=None):
    """使用 qwen3.7-plus 进行评估"""
    content = [{"type": "text", "text": prompt}]
    if image_paths:
        for path in image_paths:
            if not os.path.exists(path):
                print(f"  [WARN] Image not found: {path}")
                continue
            base64_image = encode_image_to_base64(path)
            ext = os.path.splitext(path)[1].lower()
            mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:{mime};base64,{base64_image}"}
            })
    try:
        completion = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": content}],
            max_tokens=256,
        )
        return completion.choices[0].message.content
    except Exception as e:
        print(f"  [ERROR] llm_evaluate failed: {e}")
        return None


def generate_screenshot(html_path, screenshot_path):
    """用 Playwright 从 HTML 生成截图"""
    if os.path.exists(screenshot_path):
        return True
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.goto(f"file://{os.path.abspath(html_path)}", wait_until="networkidle", timeout=15000)
            page.wait_for_timeout(2000)  # 等待渲染
            page.screenshot(path=screenshot_path, full_page=True)
            browser.close()
        return True
    except Exception as e:
        print(f"  [ERROR] Screenshot failed: {e}")
        return False


def evaluate_item(item, inference_result_path):
    """评估单条数据"""
    index = item["index"]
    source_image = item.get("source_image", "")
    visual_content_instruction_type = item.get("visual_content_instruction_type", "")
    visual_content_instruction = item.get("visual_content_instruction", "")
    user_instructions = item.get("user_instructions", [])

    # MM-WebAgent 输出路径适配
    item_dir = os.path.join(inference_result_path, str(index).zfill(3))
    html_path = os.path.join(item_dir, "main.html")
    screenshot_path = os.path.join(item_dir, "screenshot.jpg")

    if not os.path.exists(html_path):
        print(f"[SKIP] index {index}: main.html not found at {html_path}")
        return None

    # 生成截图
    print(f"\n=== Evaluating index {index} ===")
    if not generate_screenshot(html_path, screenshot_path):
        print(f"[SKIP] index {index}: screenshot generation failed")
        return None

    # 收集生成的图片
    assets_dir = os.path.join(item_dir, "assets")
    generated_images = []
    if os.path.exists(assets_dir):
        generated_images = sorted([
            os.path.join(assets_dir, f)
            for f in os.listdir(assets_dir)
            if f.lower().endswith((".png", ".jpg", ".jpeg"))
        ])

    all_image_paths = []
    # 解析原图路径：优先从样本输出目录中查找，再尝试原始路径
    source_image_resolved = None
    if source_image:
        local_src = os.path.join(item_dir, source_image)
        if os.path.exists(local_src):
            source_image_resolved = local_src
        elif os.path.exists(source_image):
            source_image_resolved = source_image
    if source_image_resolved:
        all_image_paths.append(source_image_resolved)
    all_image_paths.extend(generated_images)

    results = {"index": index}
    detailed = {"WCA": [], "WDQ": [], "WIF": [], "VCIF": [], "IPQ": []}

    # === WCA: 网页购买转化力 ===
    print(f"  WCA...")
    data = llm_evaluate(WCA_PROMPT, [screenshot_path])
    if data:
        try:
            score = int(data.strip())
            if 0 <= score <= 10:
                results["WCA"] = score
                detailed["WCA"].append({"product_id": index, "score": score})
            else:
                print(f"  [WARN] WCA score out of range: {score}")
        except ValueError:
            print(f"  [WARN] WCA invalid output: {data}")

    # === WDQ: 网页设计质量 ===
    print(f"  WDQ...")
    data = llm_evaluate(WDQ_PROMPT, [screenshot_path])
    if data:
        try:
            lst = json.loads(data)
        except json.JSONDecodeError:
            try:
                lst = [int(s.strip()) for s in data.replace("[", "").replace("]", "").split(",")]
            except (ValueError, AttributeError):
                lst = None
        if lst and isinstance(lst, list) and len(lst) == 5:
            score = sum(d for d in lst if isinstance(d, (int, float))) / 5
            results["WDQ"] = score
            detailed["WDQ"].append({"product_id": index, "score": score})
        else:
            print(f"  [WARN] WDQ invalid output: {data}")

    # === WIF: 网页指令遵循 ===
    print(f"  WIF...")
    with open(html_path, "r", encoding="utf-8") as f:
        html_code = f.read()
    wif_scores = []
    for instruction in user_instructions:
        prompt = WIF_PROMPT.format(instruction=instruction, html_code=html_code)
        data = llm_evaluate(prompt)
        if data:
            data_lower = data.strip().lower()
            if "yes" in data_lower:
                output = 1
            elif "no" in data_lower:
                output = 0
            else:
                print(f"  [WARN] WIF unexpected output: {data}")
                continue
            wif_scores.append(output)
            detailed["WIF"].append({"index": index, "instruction": instruction, "output": output})
    if wif_scores:
        results["WIF"] = sum(wif_scores) / len(wif_scores)

    # === VCIF: 视觉内容指令遵循 ===
    print(f"  VCIF...")
    if visual_content_instruction_type == "model":
        vcif_prompt = character_prompt
    elif visual_content_instruction_type == "viewpoint":
        vcif_prompt = angle_prompt
    elif visual_content_instruction_type == "watermark":
        vcif_prompt = watermark_prompt
    elif visual_content_instruction_type == "background":
        vcif_prompt = background_prompt
    else:
        vcif_prompt = None
        print(f"  [SKIP] Unknown VCIF type: {visual_content_instruction_type}")

    if vcif_prompt and all_image_paths:
        vcif_prompt_filled = vcif_prompt.replace("{global_pattern}", visual_content_instruction)
        data = llm_evaluate(vcif_prompt_filled, all_image_paths)
        if data:
            try:
                score = int(data.strip())
                if 0 <= score <= 5:
                    results["VCIF"] = score * 2  # 映射到 0-10
                    detailed["VCIF"].append({
                        "index": index, "score": score * 2,
                        "visual_content_instruction_type": visual_content_instruction_type,
                        "visual_content_instruction": visual_content_instruction
                    })
                else:
                    print(f"  [WARN] VCIF score out of range: {score}")
            except ValueError:
                print(f"  [WARN] VCIF invalid output: {data}")

    # === IPQ: 图片感知质量 ===
    print(f"  IPQ...")
    ipq_scores = []
    for img_path in generated_images:
        try:
            ipq_prompt = (
                "Evaluate the perceptual quality of this AI-generated product image. "
                "Consider: sharpness, color accuracy, realism, absence of artifacts, "
                "and overall visual appeal. Output a single integer from 0 to 10, "
                "where 0 = very poor quality and 10 = excellent professional quality. "
                "Output ONLY the integer."
            )
            data = llm_evaluate(ipq_prompt, [img_path])
            if data:
                score = int(data.strip())
                if 0 <= score <= 10:
                    ipq_scores.append(score)
                    detailed["IPQ"].append({"image_path": img_path, "score": score})
        except (ValueError, Exception) as e:
            print(f"  [WARN] IPQ failed for {img_path}: {e}")
    if ipq_scores:
        results["IPQ"] = sum(ipq_scores) / len(ipq_scores)

    return results, detailed


def main():
    parser = argparse.ArgumentParser(description="ProductWebGen evaluation adapted for MM-WebAgent")
    parser.add_argument("--benchmark_path", type=str, required=True)
    parser.add_argument("--inference_result_path", type=str, required=True)
    parser.add_argument("--output_path", type=str, required=True)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=None)
    args = parser.parse_args()

    with open(args.benchmark_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    if args.end:
        dataset = dataset[args.start:args.end]
    else:
        dataset = dataset[args.start:]

    print(f"Evaluating {len(dataset)} items (start={args.start})")
    print(f"Inference results: {args.inference_result_path}")
    print(f"Output: {args.output_path}")

    os.makedirs(args.output_path, exist_ok=True)

    all_results = []
    # 收集每个指标的详细结果（与源码格式对齐）
    WCA_result, WDQ_result, WIF_result, VCIF_result, IPQ_result = [], [], [], [], []

    for item in tqdm(dataset, desc="Evaluating"):
        output = evaluate_item(item, args.inference_result_path)
        if output is None:
            continue
        result, detailed = output
        if result:
            all_results.append(result)
            WCA_result.extend(detailed["WCA"])
            WDQ_result.extend(detailed["WDQ"])
            WIF_result.extend(detailed["WIF"])
            VCIF_result.extend(detailed["VCIF"])
            IPQ_result.extend(detailed["IPQ"])

    # === 输出 5 个独立 JSON 文件（与源码格式对齐）===
    wca_avg_score = sum(d["score"] for d in WCA_result) / len(WCA_result) if WCA_result else 0
    WCA_results = {"average_score": wca_avg_score, "detailed_scores": WCA_result}
    with open(os.path.join(args.output_path, "WCA_result.json"), "w", encoding="utf-8") as f:
        json.dump(WCA_results, f, indent=4, ensure_ascii=False)

    wdq_avg_score = sum(d["score"] for d in WDQ_result) / len(WDQ_result) if WDQ_result else 0
    WDQ_results = {"average_score": wdq_avg_score, "detailed_scores": WDQ_result}
    with open(os.path.join(args.output_path, "WDQ_result.json"), "w", encoding="utf-8") as f:
        json.dump(WDQ_results, f, indent=4, ensure_ascii=False)

    if WIF_result:
        total = len(WIF_result)
        correct_count = sum(1 for r in WIF_result if r['output'] == 1)
        accuracy = correct_count / total
    else:
        accuracy = 0
    WIF_results = {"accuracy": accuracy, "results": WIF_result}
    with open(os.path.join(args.output_path, "WIF_result.json"), "w", encoding="utf-8") as f:
        json.dump(WIF_results, f, indent=4, ensure_ascii=False)

    vcif_avg_score = sum(d["score"] for d in VCIF_result) / len(VCIF_result) if VCIF_result else 0
    VCIF_results = {"average_score": vcif_avg_score, "detailed_scores": VCIF_result}
    with open(os.path.join(args.output_path, "VCIF_result.json"), "w", encoding="utf-8") as f:
        json.dump(VCIF_results, f, indent=4, ensure_ascii=False)

    ipq_result_avg = sum(d["score"] for d in IPQ_result) / len(IPQ_result) if IPQ_result else 0
    IPQ_results = {"average_score": ipq_result_avg, "detailed_scores": IPQ_result}
    with open(os.path.join(args.output_path, "IPQ_result.json"), "w", encoding="utf-8") as f:
        json.dump(IPQ_results, f, indent=4, ensure_ascii=False)

    # 汇总
    summary = {
        "num_evaluated": len(all_results),
        "WCA_avg": wca_avg_score,
        "WDQ_avg": wdq_avg_score,
        "WIF_avg": accuracy,
        "VCIF_avg": vcif_avg_score,
        "IPQ_avg": ipq_result_avg,
    }
    with open(os.path.join(args.output_path, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== Evaluation Summary ===")
    for k, v in summary.items():
        if k != "num_evaluated":
            print(f"  {k}: {v:.2f}")
        else:
            print(f"  {k}: {v}")
    print(f"\n=== Output Files ===")
    print(f"  WCA_result.json  (avg: {wca_avg_score:.2f}, n={len(WCA_result)})")
    print(f"  WDQ_result.json  (avg: {wdq_avg_score:.2f}, n={len(WDQ_result)})")
    print(f"  WIF_result.json  (acc: {accuracy:.4f}, n={len(WIF_result)})")
    print(f"  VCIF_result.json (avg: {vcif_avg_score:.2f}, n={len(VCIF_result)})")
    print(f"  IPQ_result.json  (avg: {ipq_result_avg:.2f}, n={len(IPQ_result)})")


if __name__ == "__main__":
    main()
