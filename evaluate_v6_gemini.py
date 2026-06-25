"""
v6 评估脚本 - 使用 gemini-3.1-pro-preview 评估 pwg_15_v6 的6大指标

指标: WCA, WDQ, WIF (升级: 含 precise_visual/compound/conditional 0-3分), VCIF, IPQ, DDQ (新增: 设计决策质量)
模型: gemini-3.1-pro-preview (routify)

用法:
  cd MM-WebAgent-main
  python evaluate_v6_gemini.py \
    --benchmark_path ../ProductWebGen-main/ProductWebGen_benchmark_15_v6.json \
    --inference_dir outputs/pwg_15_v6 \
    --output_dir outputs/pwg_15_v6_eval_gemini
"""
import json
import os
import sys
import base64
import argparse
import time
import re
import io
import importlib.util
import requests as req_lib
from pathlib import Path
from datetime import datetime
from playwright.sync_api import sync_playwright
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

# ============================================================
# Load prompts from ProductWebGen/utils/prompt.py
# ============================================================
PWG_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../ProductWebGen-main"))
_prompt_path = os.path.join(PWG_ROOT, "utils", "prompt.py")
_spec = importlib.util.spec_from_file_location("pwg_prompts", _prompt_path)
_pwg_prompts = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pwg_prompts)

WCA_PROMPT = _pwg_prompts.WCA_PROMPT
WDQ_PROMPT = _pwg_prompts.WDQ_PROMPT
WIF_PROMPT = _pwg_prompts.WIF_PROMPT
WIF_0_3_PROMPT = _pwg_prompts.WIF_0_3_PROMPT
DDQ_EVAL_PROMPT = _pwg_prompts.DDQ_EVAL_PROMPT
character_prompt = _pwg_prompts.character_prompt
angle_prompt = _pwg_prompts.angle_prompt
watermark_prompt = _pwg_prompts.watermark_prompt
background_prompt = _pwg_prompts.background_prompt

# ============================================================
# Routify API config (Gemini)
# ============================================================
ROUTIFY_URL = "https://routify.alibaba-inc.com/protocol/openai/v1/chat/completions"
ROUTIFY_KEY = "sk-9eba1adb38fa4cb1af5dca05f58f8472"
ROUTIFY_MODEL = "gemini-3.1-pro-preview"
ROUTIFY_HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {ROUTIFY_KEY}",
    "bizCode": "default",
}


# ============================================================
# API helpers
# ============================================================

def call_api(messages, max_retries=5, timeout=120, max_tokens=512):
    """Call routify API with retry."""
    for attempt in range(max_retries):
        try:
            resp = req_lib.post(ROUTIFY_URL, headers=ROUTIFY_HEADERS,
                json={"model": ROUTIFY_MODEL, "messages": messages,
                      "max_tokens": max_tokens, "temperature": 0.0},
                timeout=timeout)
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            if content and content.strip():
                return content
            print(f"      [API EMPTY] attempt {attempt+1}/{max_retries}: empty response")
        except Exception as e:
            print(f"      [API ERROR] attempt {attempt+1}/{max_retries}: {e}")
        if attempt < max_retries - 1:
            time.sleep(8)
    return None


def encode_image(path, max_size=500_000):
    """Encode image to base64, compressing if too large."""
    raw_size = os.path.getsize(path)
    if raw_size <= max_size or not HAS_PIL:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    # Compress with PIL
    img = Image.open(path)
    w, h = img.size
    while raw_size > max_size and w > 400:
        w = int(w * 0.8)
        h = int(h * 0.8)
        img = img.resize((w, h), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=85)
        raw_size = buf.tell()
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def call_text(prompt, max_tokens=512):
    """Text-only evaluation."""
    messages = [{"role": "user", "content": prompt}]
    return call_api(messages, max_tokens=max_tokens)


def call_multimodal(prompt, image_paths, timeout=180, max_tokens=512):
    """Multimodal evaluation with images."""
    content = [{"type": "text", "text": prompt}]
    for path in image_paths:
        if not os.path.exists(path):
            print(f"      [WARN] Image not found: {path}")
            continue
        b64 = encode_image(path)
        ext = os.path.splitext(path)[1].lower()
        mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
    messages = [{"role": "user", "content": content}]
    return call_api(messages, timeout=timeout, max_tokens=max_tokens)


def parse_int_score(response, min_val=0, max_val=10):
    """Parse integer score from response, with fallback strategies."""
    if not response:
        return None
    response = response.strip()
    try:
        val = int(response)
        if min_val <= val <= max_val:
            return val
    except ValueError:
        pass
    for m in re.finditer(r'(\d+)', response):
        val = int(m.group(1))
        if min_val <= val <= max_val:
            return val
    return None


def parse_wdq_array(response):
    """Parse WDQ 5-element integer array from response."""
    if not response:
        return None, None
    response = response.strip()
    match = re.search(r'\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]', response)
    if match:
        scores = [int(match.group(i)) for i in range(1, 6)]
        scores = [max(0, min(10, s)) for s in scores]
        return sum(scores) / len(scores), scores
    all_ints = re.findall(r'(\d+)', response)
    if len(all_ints) >= 5:
        scores = [int(x) for x in all_ints[:5]]
        scores = [max(0, min(10, s)) for s in scores]
        return sum(scores) / len(scores), scores
    print(f"      [WDQ PARSE FAIL] raw: {response[:200]}")
    return None, None


def generate_screenshot(html_path, screenshot_path):
    """用 Playwright 从 HTML 生成截图"""
    if os.path.exists(screenshot_path):
        return True
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            # Use 'load' instead of 'networkidle' to avoid timeout on pages with external resources
            page.goto(f"file://{os.path.abspath(html_path)}", wait_until="load", timeout=30000)
            page.wait_for_timeout(2000)
            # Inject JS to reveal hidden elements (fade-in animations, IntersectionObserver-based sections)
            page.evaluate("""
                () => {
                    // Force all fade-section / opacity:0 elements to be visible
                    document.querySelectorAll('*').forEach(el => {
                        const style = window.getComputedStyle(el);
                        if (style.opacity === '0') {
                            el.style.opacity = '1';
                            el.style.transform = 'none';
                        }
                    });
                    // Also add 'visible' class to common fade-in patterns
                    document.querySelectorAll('.fade-section, .fade-in, .hidden, .invisible').forEach(el => {
                        el.classList.add('visible', 'show', 'active');
                        el.style.opacity = '1';
                        el.style.transform = 'none';
                        el.style.display = el.style.display || 'block';
                    });
                }
            """)
            page.wait_for_timeout(1000)
            page.screenshot(path=screenshot_path, full_page=True)
            browser.close()
        return True
    except Exception as e:
        print(f"  [ERROR] Screenshot failed: {e}")
        return False


# ============================================================
# Evaluation functions
# ============================================================

def eval_wca(screenshot_path):
    response = call_multimodal(WCA_PROMPT, [screenshot_path])
    score = parse_int_score(response, 0, 10)
    return score, response


def eval_wdq(screenshot_path):
    response = call_multimodal(WDQ_PROMPT, [screenshot_path], max_tokens=512)
    avg, subs = parse_wdq_array(response)
    return avg, subs, response


def eval_wif_v6(html_code, user_instructions):
    """WIF v6/v7: type-based evaluation
    - hard_check: yes/no (0 or 1)
    - precise_visual/compound/conditional/cross_element/image_text_coherence: 0-3 score
    - design_goal/conflicting_requirement/adaptive_design: skip (evaluated by DDQ)
    """
    yesno_results = []
    score_0_3_results = []
    by_type = {}

    for instruction in user_instructions:
        if isinstance(instruction, dict):
            inst_text = instruction["text"]
            inst_type = instruction.get("type", "hard_check")
        else:
            inst_text = instruction
            inst_type = "hard_check"

        if inst_type == "hard_check":
            prompt = WIF_PROMPT.format(instruction=inst_text, html_code=html_code)
            response = call_text(prompt)
            passed = None
            if response:
                r = response.strip().lower()
                if "yes" in r and "no" not in r:
                    passed = True
                elif "no" in r and "yes" not in r:
                    passed = False
                else:
                    passed = r.startswith("yes")
            yesno_results.append({"instruction": inst_text, "type": inst_type, "passed": passed, "raw": response[:50] if response else None})
            time.sleep(0.3)

        elif inst_type in ("precise_visual", "compound", "conditional", "cross_element", "image_text_coherence"):
            prompt = WIF_0_3_PROMPT.format(instruction=inst_text, html_code=html_code)
            response = call_text(prompt)
            score = parse_int_score(response, 0, 3)
            entry = {"instruction": inst_text, "type": inst_type, "score": score, "max_score": 3, "raw": response[:50] if response else None}
            score_0_3_results.append(entry)
            if score is not None:
                by_type.setdefault(inst_type, []).append(score)
            time.sleep(0.3)

    # Compute overall WIF
    yesno_acc = sum(1 for r in yesno_results if r["passed"]) / len(yesno_results) if yesno_results else 0
    hard_norm = sum(r["score"] for r in score_0_3_results if r["score"] is not None) / (len(score_0_3_results) * 3) if score_0_3_results else 0

    if yesno_results and score_0_3_results:
        overall_wif = (yesno_acc + hard_norm) / 2
    elif yesno_results:
        overall_wif = yesno_acc
    elif score_0_3_results:
        overall_wif = hard_norm
    else:
        overall_wif = 0

    return {
        "overall": overall_wif,
        "hard_check_accuracy": yesno_acc,
        "hard_difficulty_avg_0_3": sum(r["score"] for r in score_0_3_results if r["score"] is not None) / len(score_0_3_results) if score_0_3_results else 0,
        "by_type_avg": {k: sum(v) / len(v) for k, v in by_type.items()},
        "yesno_details": yesno_results,
        "score_0_3_details": score_0_3_results,
    }


def eval_vcif(source_image, gen_images, vci_type, vci_instruction):
    if vci_type == "model":
        vcif_prompt = character_prompt
    elif vci_type == "viewpoint":
        vcif_prompt = angle_prompt
    elif vci_type == "watermark":
        vcif_prompt = watermark_prompt
    elif vci_type == "background":
        vcif_prompt = background_prompt
    else:
        return None, None

    prompt_filled = vcif_prompt.replace("{global_pattern}", vci_instruction)
    all_images = [source_image] + gen_images
    response = call_multimodal(prompt_filled, all_images, timeout=240)
    score = parse_int_score(response, 0, 5)
    if score is not None:
        return score * 2, response  # Scale to 0-10
    return None, response


def eval_ipq(gen_images, max_retries=3):
    ipq_prompt = (
        "Evaluate the perceptual quality of this AI-generated product image. "
        "Consider: sharpness, color accuracy, realism, absence of artifacts, "
        "and overall visual appeal. Output a single integer from 0 to 10, "
        "where 0 = very poor quality and 10 = excellent professional quality. "
        "Output ONLY the integer."
    )
    scores = []
    for img_path in gen_images:
        if not os.path.exists(img_path):
            print(f"      [IPQ SKIP] Image not found: {img_path}")
            continue
        img_name = os.path.basename(img_path)
        score = None
        for attempt in range(max_retries):
            response = call_multimodal(ipq_prompt, [img_path])
            score = parse_int_score(response, 0, 10)
            if score is not None:
                break
            print(f"      [IPQ RETRY] {img_name} attempt {attempt+1}/{max_retries}: no valid score")
            if attempt < max_retries - 1:
                time.sleep(5)
        if score is not None:
            scores.append(score)
        else:
            print(f"      [IPQ FAILED] {img_name}: all {max_retries} retries exhausted, skipping")
        time.sleep(0.3)
    if scores:
        return sum(scores) / len(scores), scores
    return None, None


def eval_ddq(screenshot_path, html_code, design_instructions, source_image_path=None):
    """DDQ: Design Decision Quality (0-10), evaluates 3 dimensions in one call."""
    if not design_instructions:
        return None, None, None

    di_text = "\n".join([f"- [{di['type']}] {di['instruction']}" for di in design_instructions])
    prompt = DDQ_EVAL_PROMPT.format(design_instructions=di_text, html_code=html_code)

    ddq_images = [screenshot_path]
    if source_image_path and os.path.exists(source_image_path):
        ddq_images.append(source_image_path)

    response = call_multimodal(prompt, ddq_images, timeout=240, max_tokens=2048)
    if not response:
        return None, None, response

    # Strip markdown code block wrappers if present
    raw = response.strip()
    if raw.startswith("```"):
        # Remove ```json or ``` prefix and trailing ```
        raw = re.sub(r'^```\w*\n?', '', raw)
        raw = re.sub(r'\n?```$', '', raw)
        raw = raw.strip()
    try:
        result = json.loads(raw)
        ddq_score = result.get("score", 0)
        return ddq_score, result, response
    except (json.JSONDecodeError, ValueError) as e:
        print(f"      [DDQ PARSE ERROR] {e}, raw: {response[:200]}")
        # Try to extract score from response
        score = parse_int_score(response, 0, 10)
        return score, None, response


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="v6 6-metric evaluation with gemini-3.1-pro-preview")
    parser.add_argument("--benchmark_path", type=str, required=True)
    parser.add_argument("--inference_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--start_index", type=int, default=None)
    parser.add_argument("--end_index", type=int, default=None)
    args = parser.parse_args()

    with open(args.benchmark_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    if args.start_index is not None or args.end_index is not None:
        s = args.start_index or 0
        e = args.end_index or len(dataset)
        dataset = dataset[s:e]
        print(f"Slicing dataset: [{s}:{e}] -> {len(dataset)} samples")

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"=== v6 Evaluation (gemini-3.1-pro-preview) ===")
    print(f"Dataset: {len(dataset)} samples")
    print(f"Inference dir: {args.inference_dir}")
    print(f"Output dir: {args.output_dir}")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    all_results = {}
    # Collect per-metric details for separate output files
    WCA_detail, WDQ_detail, WIF_detail, VCIF_detail, IPQ_detail, DDQ_detail = [], [], [], [], [], []

    for idx, item in enumerate(dataset):
        index = item["index"]
        project_dir = os.path.join(args.inference_dir, str(index).zfill(3))

        html_path = os.path.join(project_dir, "main.html")
        screenshot_path = os.path.join(project_dir, "screenshot.jpg")

        if not os.path.exists(html_path):
            print(f"\n[SKIP] {index}: main.html not found")
            continue

        print(f"\n{'='*50}")
        print(f"[{idx+1}/{len(dataset)}] Evaluating: {index}")
        print(f"{'='*50}")

        # Generate screenshot if not exists
        if not os.path.exists(screenshot_path):
            print(f"  Generating screenshot...")
            if not generate_screenshot(html_path, screenshot_path):
                print(f"  [SKIP] Screenshot generation failed")
                continue

        # Find source & generated images
        source_img_dir = os.path.join(project_dir, "source_images")
        source_images = []
        if os.path.exists(source_img_dir):
            source_images = sorted([os.path.join(source_img_dir, f) for f in os.listdir(source_img_dir)
                                    if f.lower().endswith((".jpg", ".jpeg", ".png"))])

        # Fallback: check if source_image path exists relative to project or benchmark
        source_image_path = None
        if source_images:
            source_image_path = source_images[0]
        else:
            src_rel = item.get("source_image", "")
            local_src = os.path.join(project_dir, src_rel)
            if os.path.exists(local_src):
                source_image_path = local_src
            elif os.path.exists(src_rel):
                source_image_path = src_rel

        assets_dir = os.path.join(project_dir, "assets")
        gen_images = []
        if os.path.exists(assets_dir):
            gen_images = sorted([os.path.join(assets_dir, f) for f in os.listdir(assets_dir)
                                 if f.lower().endswith((".jpg", ".jpeg", ".png"))])

        # Read HTML
        with open(html_path, "r", encoding="utf-8") as f:
            html_code = f.read()

        result = {"index": index, "timestamp": datetime.now().isoformat()}

        # 1. WCA
        print("  [1/6] WCA...")
        wca_score, wca_raw = eval_wca(screenshot_path)
        result["wca"] = wca_score
        if wca_score is not None:
            WCA_detail.append({"index": index, "score": wca_score})
        print(f"    => WCA = {wca_score}")
        time.sleep(2)

        # 2. WDQ
        print("  [2/6] WDQ...")
        wdq_avg, wdq_sub, wdq_raw = eval_wdq(screenshot_path)
        result["wdq"] = {"average_score": wdq_avg, "sub_scores": wdq_sub}
        if wdq_avg is not None:
            WDQ_detail.append({"index": index, "score": wdq_avg, "sub_scores": wdq_sub})
        print(f"    => WDQ = {wdq_avg} (sub: {wdq_sub})")
        time.sleep(2)

        # 3. WIF (v6: type-based)
        print("  [3/6] WIF (v6 type-based)...")
        user_instructions = item.get("user_instructions", [])
        if user_instructions:
            wif_result = eval_wif_v6(html_code, user_instructions)
            result["wif"] = wif_result
            WIF_detail.append({"index": index, "overall": wif_result["overall"],
                                "hard_check_accuracy": wif_result["hard_check_accuracy"],
                                "hard_difficulty_avg_0_3": wif_result["hard_difficulty_avg_0_3"],
                                "by_type_avg": wif_result["by_type_avg"],
                                "yesno_count": len(wif_result["yesno_details"]),
                                "score_0_3_count": len(wif_result["score_0_3_details"])})
            print(f"    => WIF overall = {wif_result['overall']:.4f} (hard_check_acc={wif_result['hard_check_accuracy']:.2f}, 0-3 avg={wif_result['hard_difficulty_avg_0_3']:.2f})")
        else:
            result["wif"] = {"overall": 0, "error": "no instructions"}
            print("    => WIF = 0 (no instructions)")
        time.sleep(2)

        # 4. VCIF
        print("  [4/6] VCIF...")
        vci_type = item.get("visual_content_instruction_type", "")
        vci_instruction = item.get("visual_content_instruction", "")
        if vci_type and vci_instruction and source_image_path and gen_images:
            vcif_score, vcif_raw = eval_vcif(source_image_path, gen_images, vci_type, vci_instruction)
            result["vcif"] = {"score": vcif_score, "type": vci_type, "instruction": vci_instruction}
            if vcif_score is not None:
                VCIF_detail.append({"index": index, "score": vcif_score, "type": vci_type})
            print(f"    => VCIF = {vcif_score}/10 (type: {vci_type})")
        else:
            result["vcif"] = {"score": None, "error": "missing data", "type": vci_type}
            print(f"    => VCIF = SKIP (type={vci_type}, src={'Y' if source_image_path else 'N'}, gen={len(gen_images)})")
        time.sleep(2)

        # 5. IPQ
        print("  [5/6] IPQ...")
        if gen_images:
            ipq_avg, ipq_scores = eval_ipq(gen_images)
            result["ipq"] = {"average_score": ipq_avg, "per_image_scores": ipq_scores}
            if ipq_avg is not None:
                IPQ_detail.append({"index": index, "score": ipq_avg, "per_image": ipq_scores})
            print(f"    => IPQ = {ipq_avg}/10 (images: {len(ipq_scores) if ipq_scores else 0})")
        else:
            result["ipq"] = {"average_score": None, "error": "no generated images"}
            print("    => IPQ = SKIP (no images)")
        time.sleep(2)

        # 6. DDQ (v6 new)
        print("  [6/6] DDQ...")
        design_instructions = item.get("design_instructions", [])
        if design_instructions:
            ddq_score, ddq_detail, ddq_raw = eval_ddq(screenshot_path, html_code, design_instructions, source_image_path)
            if ddq_score is not None:
                result["ddq"] = {
                    "score": ddq_score,
                    "design_goal_score": ddq_detail.get("design_goal_score") if ddq_detail else None,
                    "conflict_resolution_score": ddq_detail.get("conflict_resolution_score") if ddq_detail else None,
                    "adaptive_design_score": ddq_detail.get("adaptive_design_score") if ddq_detail else None,
                    "reasoning": ddq_detail.get("reasoning") if ddq_detail else None,
                }
                DDQ_detail.append({"index": index, "score": ddq_score,
                                    "design_goal_score": ddq_detail.get("design_goal_score") if ddq_detail else None,
                                    "conflict_resolution_score": ddq_detail.get("conflict_resolution_score") if ddq_detail else None,
                                    "adaptive_design_score": ddq_detail.get("adaptive_design_score") if ddq_detail else None,
                                    "reasoning": ddq_detail.get("reasoning") if ddq_detail else None})
                print(f"    => DDQ = {ddq_score}/10 (dg={ddq_detail.get('design_goal_score') if ddq_detail else '?'}, cr={ddq_detail.get('conflict_resolution_score') if ddq_detail else '?'}, ad={ddq_detail.get('adaptive_design_score') if ddq_detail else '?'})")
            else:
                result["ddq"] = {"score": None, "error": "parse failed", "raw": ddq_raw[:200] if ddq_raw else None}
                print(f"    => DDQ = PARSE FAIL")
        else:
            result["ddq"] = {"score": None, "error": "no design instructions"}
            print("    => DDQ = SKIP (no design instructions)")

        all_results[index] = result

        # Incremental save after each sample
        output_path = os.path.join(args.output_dir, "eval_result_gemini_v6.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)

    # === Output per-metric result files (matching evaluate_pwg.py format) ===
    def save_metric_result(name, detail_list, avg_fn):
        avg = avg_fn(detail_list) if detail_list else 0
        out = {"average_score": avg, "detailed_scores": detail_list}
        with open(os.path.join(args.output_dir, f"{name}_result.json"), "w", encoding="utf-8") as f:
            json.dump(out, f, indent=4, ensure_ascii=False)
        return avg

    wca_avg = save_metric_result("WCA", WCA_detail, lambda d: sum(x["score"] for x in d) / len(d))
    wdq_avg = save_metric_result("WDQ", WDQ_detail, lambda d: sum(x["score"] for x in d) / len(d))

    # WIF: special format
    wif_overall_avg = sum(x["overall"] for x in WIF_detail) / len(WIF_detail) if WIF_detail else 0
    wif_by_type_summary = {}
    for x in WIF_detail:
        for t, v in x.get("by_type_avg", {}).items():
            if t not in wif_by_type_summary:
                wif_by_type_summary[t] = []
            wif_by_type_summary[t].append(v)
    WIF_results = {
        "average_score": wif_overall_avg,
        "by_type": {k: sum(v) / len(v) for k, v in wif_by_type_summary.items()},
        "detailed_scores": WIF_detail,
    }
    with open(os.path.join(args.output_dir, "WIF_result.json"), "w", encoding="utf-8") as f:
        json.dump(WIF_results, f, indent=4, ensure_ascii=False)

    vcif_avg = save_metric_result("VCIF", VCIF_detail, lambda d: sum(x["score"] for x in d) / len(d))
    ipq_avg = save_metric_result("IPQ", IPQ_detail, lambda d: sum(x["score"] for x in d) / len(d))
    ddq_avg = save_metric_result("DDQ", DDQ_detail, lambda d: sum(x["score"] for x in d) / len(d))

    # Summary
    summary = {
        "num_evaluated": len(all_results),
        "model": ROUTIFY_MODEL,
        "WCA_avg": round(wca_avg, 2),
        "WDQ_avg": round(wdq_avg, 2),
        "WIF_avg": round(wif_overall_avg, 4),
        "VCIF_avg": round(vcif_avg, 2),
        "IPQ_avg": round(ipq_avg, 2),
        "DDQ_avg": round(ddq_avg, 2),
        "WIF_by_type": {k: round(sum(v) / len(v), 4) for k, v in wif_by_type_summary.items()},
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    # Print summary
    print(f"\n{'='*60}")
    print(f"=== v6 EVALUATION SUMMARY ({len(all_results)} samples, model={ROUTIFY_MODEL}) ===")
    print(f"{'='*60}")
    for k, v in summary.items():
        if k not in ("num_evaluated", "model", "WIF_by_type"):
            print(f"  {k}: {v}")
    if wif_by_type_summary:
        print(f"  WIF_by_type:")
        for t, v in wif_by_type_summary.items():
            print(f"    {t}: {sum(v)/len(v):.4f}")
    print(f"\n=== Output Files ===")
    for name in ["WCA", "WDQ", "WIF", "VCIF", "IPQ", "DDQ"]:
        print(f"  {name}_result.json")
    print(f"  summary.json")
    print(f"  eval_result_gemini_v6.json (full details)")


# ============================================================
# V6 Issue Extraction (for reflection loop)
# ============================================================

def extract_issues(eval_result, item, html_code):
    """从评估结果提取可执行的 issues 列表，供 HTML 反思使用。

    Args:
        eval_result: 单样本评估结果 dict（含 wca/wdq/wif/vcif/ipq/ddq）
        item: benchmark 数据（含 user_instructions/design_instructions）
        html_code: 当前 HTML 代码

    Returns:
        list[str]: issues 列表
    """
    issues = []

    # 1. 结构性检查：<img> 标签数量
    img_count = html_code.count("<img")
    if img_count != 5:
        issues.append(
            f"HTML contains {img_count} <img> tags, expected exactly 5 "
            f"(1 source product image + 4 showcase images). "
            f"Fix: ensure exactly 5 <img> tags with correct src paths. "
            f"Remove duplicate or extra <img> tags, or add missing ones."
        )

    # 2. WIF 指令遵循问题
    wif = eval_result.get("wif", {})
    if isinstance(wif, dict):
        # 2a. hard_check 未通过
        for detail in wif.get("yesno_details", []):
            if detail.get("passed") is False:
                issues.append(
                    f"Required content missing: '{detail['instruction'][:120]}' "
                    f"Ensure this content is present and visible in the HTML."
                )

        # 2b. 高难度指令分数 < 3
        for detail in wif.get("score_0_3_details", []):
            score = detail.get("score")
            if score is not None and score < 3:
                inst_type = detail.get("type", "")
                issues.append(
                    f"[{inst_type}] Instruction partially followed (score {score}/3): "
                    f"'{detail['instruction'][:150]}'. "
                    f"Fix: implement all specified properties exactly as described."
                )

    # 3. DDQ 设计决策问题
    ddq = eval_result.get("ddq", {})
    if isinstance(ddq, dict):
        ddq_score = ddq.get("score")
        if ddq_score is not None and ddq_score < 8:
            reasoning = ddq.get("reasoning", "")
            dg = ddq.get("design_goal_score")
            cr = ddq.get("conflict_resolution_score")
            ad = ddq.get("adaptive_design_score")
            issues.append(
                f"Design decision quality needs improvement (DDQ={ddq_score}/10, "
                f"goal={dg}/3, conflict={cr}/3, adaptive={ad}/4). "
                f"Reasoning: {reasoning[:250]}"
            )

    # 4. WCA 购买转化力问题
    wca = eval_result.get("wca")
    if wca is not None and wca < 6:
        issues.append(
            f"Low conversion appeal (WCA={wca}/10). "
            f"Improve: visual hierarchy, CTA button visibility, "
            f"product information clarity, and trust signals."
        )

    # 5. WDQ 设计质量问题
    wdq = eval_result.get("wdq", {})
    if isinstance(wdq, dict):
        wdq_avg = wdq.get("average_score")
        if wdq_avg is not None and wdq_avg < 6:
            subs = wdq.get("sub_scores", [])
            issues.append(
                f"Low design quality (WDQ={wdq_avg}/10, subs={subs}). "
                f"Focus on the lowest-scoring design dimension."
            )

    return issues


def extract_image_issues(eval_result, item, threshold_vcif=6, threshold_ipq=6):
    """提取图片相关问题，决定是否需要重新生成图片。

    Returns:
        tuple: (need_regen: bool, feedback_context: dict)
    """
    vcif = eval_result.get("vcif", {})
    ipq = eval_result.get("ipq", {})
    vcif_score = vcif.get("score") if isinstance(vcif, dict) else vcif
    ipq_score = ipq.get("average_score") if isinstance(ipq, dict) else ipq

    need_regen = False
    context = {}

    if vcif_score is not None and vcif_score < threshold_vcif:
        need_regen = True
        context["vcif_score"] = vcif_score
        context["vci_instruction"] = item.get("visual_content_instruction", "")
        context["vci_type"] = item.get("visual_content_instruction_type", "")

    if ipq_score is not None and ipq_score < threshold_ipq:
        need_regen = True
        context["ipq_score"] = ipq_score

    if "vcif_score" not in context and vcif_score is not None:
        context["vcif_score"] = vcif_score
    if "ipq_score" not in context and ipq_score is not None:
        context["ipq_score"] = ipq_score

    return need_regen, context


if __name__ == "__main__":
    main()
