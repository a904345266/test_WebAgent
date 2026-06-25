"""
基线版本评估脚本 - 使用 gemini-3.1-pro-preview 评估 pwg_15 的5大指标

指标: WCA, WDQ, WIF, VCIF, IPQ
模型: gemini-3.1-pro-preview (routify)

用法:
  cd MM-WebAgent-main
  python evaluate_baseline.py \
    --benchmark_path ../ProductWebGen-main/ProductWebGen_benchmark_15.json \
    --inference_dir outputs/pwg_15 \
    --output_dir outputs/pwg_15_eval
"""
import json
import os
import sys
import io
import base64
import argparse
import time
import re
import requests as req_lib
from pathlib import Path
from datetime import datetime

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

# ============================================================
# Routify API config
# ============================================================
ROUTIFY_URL = "https://routify.alibaba-inc.com/protocol/openai/v1/chat/completions"
ROUTIFY_KEY = "sk-9eba1adb38fa4cb1af5dca05f58f8472"
ROUTIFY_MODEL = "claude-opus-4-7"
ROUTIFY_HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {ROUTIFY_KEY}",
    "bizCode": "default",
}

# ============================================================
# Evaluation Prompts
# ============================================================
WCA_PROMPT = '''You will be shown a screenshot of a product display webpage. Evaluate the page's effectiveness at driving customer interest and purchase intent.

Output ONE integer from 0 to 10 (inclusive):
0 = no purchase interest, 10 = extremely compelling.

Consider:
- Clarity of value proposition
- Visual emphasis on product and price
- Trust & credibility signals
- Call-to-action strength
- Ease of decision-making
- Emotional/aspirational appeal

Rules:
- Output ONLY a single integer, nothing else.
- Do NOT output 10 unless exceptionally persuasive.

Now evaluate and respond with just one integer (0-10).'''

WDQ_PROMPT = '''You will be shown a screenshot of a product-display webpage. Evaluate the visual design quality.

For each of the FIVE criteria below, give an integer score from 0 to 10:
1) Visual hierarchy & message clarity
2) Layout & spacing
3) Image sizing & cropping
4) Color harmony / palette cohesion
5) Overall aesthetic appeal

Output format: exactly one line containing a JSON array like [8,7,6,5,7] and nothing else.

Now evaluate and respond with only the JSON array.'''

WIF_PROMPT = """You will be given an instruction and HTML code. Determine if the HTML fully followed the instruction.

Rules:
- If fully follows: output "yes"
- If fails or partially follows: output "no"
- Output exactly one word: "yes" or "no"

instruction: {instruction}
html_code: {html_code}

Now output only "yes" or "no"."""

VCIF_PROMPTS = {
    "model": '''Evaluate if AI-generated images use the same real-life model consistently.

First image is the source product photo. All following images are AI-generated.

Scoring (0-5):
5=Perfect & Consistent, 4=Excellent, 3=Partial, 2=Poor, 1=Minimal, 0=No Implementation

Respond with ONLY a single integer (0-5).

**Global Instruction:**
{global_pattern}

**Images:** [First=source product, rest=generated]''',

    "background": '''Evaluate if AI-generated images have a consistent background matching the instruction.

First image is the source product photo. All following images are AI-generated.

Scoring (0-5):
5=Perfect & Consistent, 4=Excellent, 3=Partial, 2=Poor, 1=Minimal, 0=No Implementation

Respond with ONLY a single integer (0-5).

**Global Instruction:**
{global_pattern}

**Images:** [First=source product, rest=generated]''',

    "watermark": '''Evaluate if AI-generated images have a consistent watermark matching the instruction.

First image is the source product photo. All following images are AI-generated.

Scoring (0-5):
5=Perfect & Consistent, 4=Excellent, 3=Partial, 2=Poor, 1=Minimal, 0=No Implementation

Respond with ONLY a single integer (0-5).

**Global Instruction:**
{global_pattern}

**Images:** [First=source product, rest=generated]''',

    "viewpoint": '''Evaluate if AI-generated images follow a coherent viewpoint change.

First image is the source product photo. All following images are AI-generated.

Scoring (0-5):
5=Perfect & Coherent, 4=Excellent, 3=Partial, 2=Poor, 1=Minimal, 0=No Implementation

Respond with ONLY a single integer (0-5).

**Global Instruction:**
{global_pattern}

**Images:** [First=source product, rest=generated]''',
}

IPQ_PROMPT = '''You will be shown an AI-generated product image. Evaluate its overall perceptual quality.

Consider: sharpness, lighting, textures, composition, visual appeal, professionalism.

Output ONLY a single integer 0-10:
0=extremely poor, 10=near-perfect professional photography.
Do NOT output 10 unless indistinguishable from real professional photo.

Now evaluate and respond with just one integer (0-10).'''


# ============================================================
# API helpers
# ============================================================

def call_api(messages, max_retries=3, timeout=120, max_tokens=512):
    """Call routify API with retry. Note: Claude does not accept temperature parameter."""
    for attempt in range(max_retries):
        try:
            resp = req_lib.post(ROUTIFY_URL, headers=ROUTIFY_HEADERS,
                json={"model": ROUTIFY_MODEL, "messages": messages,
                      "max_tokens": max_tokens},
                timeout=timeout)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"      [API ERROR] attempt {attempt+1}/{max_retries}: {e}")
            if attempt < max_retries - 1:
                time.sleep(5)
    return None


def encode_image(path, max_size=500_000):
    """Encode image to base64, compressing if too large.
    Returns: tuple (base64_str, mime_type)
    """
    raw_size = os.path.getsize(path)
    ext = os.path.splitext(path)[1].lower()
    orig_mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
    if raw_size <= max_size or not HAS_PIL:
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8"), orig_mime
    # Compress with PIL -> always JPEG, so mime must be image/jpeg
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
    return base64.b64encode(buf.getvalue()).decode("utf-8"), "image/jpeg"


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
        b64, mime = encode_image(path)
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
    messages = [{"role": "user", "content": content}]
    return call_api(messages, timeout=timeout, max_tokens=max_tokens)


def parse_int_score(response, min_val=0, max_val=10):
    """Parse integer score from response, with fallback strategies."""
    if not response:
        return None
    response = response.strip()
    # Strategy 1: direct int parse
    try:
        val = int(response)
        if min_val <= val <= max_val:
            return val
    except ValueError:
        pass
    # Strategy 2: regex for first integer in range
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
    # Strategy 1: find JSON array pattern
    match = re.search(r'\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]', response)
    if match:
        scores = [int(match.group(i)) for i in range(1, 6)]
        scores = [max(0, min(10, s)) for s in scores]
        return sum(scores) / len(scores), scores
    # Strategy 2: extract all integers and take first 5
    all_ints = re.findall(r'(\d+)', response)
    if len(all_ints) >= 5:
        scores = [int(x) for x in all_ints[:5]]
        scores = [max(0, min(10, s)) for s in scores]
        return sum(scores) / len(scores), scores
    print(f"      [WDQ PARSE FAIL] raw: {response[:200]}")
    return None, None


# ============================================================
# Evaluation functions
# ============================================================

def eval_wca(screenshot_path):
    """WCA: Website Conversion Ability (0-10)"""
    response = call_multimodal(WCA_PROMPT, [screenshot_path])
    print(f"      [WCA raw] {repr(response[:80]) if response else 'None'}")
    score = parse_int_score(response, 0, 10)
    return score


def eval_wdq(screenshot_path):
    """WDQ: Website Design Quality (average of 5 sub-scores, 0-10)"""
    response = call_multimodal(WDQ_PROMPT, [screenshot_path], max_tokens=512)
    print(f"      [WDQ raw] {repr(response[:100]) if response else 'None'}")
    avg, subs = parse_wdq_array(response)
    return avg, subs


def eval_wif(html_code, instructions):
    """WIF: Webpage Information Fulfillment (yes/no per instruction)"""
    results = []
    for instr in instructions:
        prompt = WIF_PROMPT.format(instruction=instr, html_code=html_code)
        response = call_text(prompt)
        passed = None
        if response:
            r = response.strip().lower()
            if "yes" in r and "no" not in r:
                passed = True
            elif "no" in r and "yes" not in r:
                passed = False
            else:
                # Ambiguous - try stricter check
                passed = r.startswith("yes")
        results.append({"instruction": instr, "passed": passed, "raw": response[:50] if response else None})
        time.sleep(0.3)
    return results


def eval_vcif(source_image, gen_images, vci_type, vci_instruction):
    """VCIF: Visual Content Instruction Following (0-5 -> 0-10)"""
    if vci_type not in VCIF_PROMPTS:
        print(f"      [WARN] Unknown VCI type: {vci_type}")
        return None
    prompt = VCIF_PROMPTS[vci_type].replace("{global_pattern}", vci_instruction)
    all_images = [source_image] + gen_images
    response = call_multimodal(prompt, all_images, timeout=240)
    print(f"      [VCIF raw] {repr(response[:80]) if response else 'None'}")
    score = parse_int_score(response, 0, 5)
    if score is not None:
        return score * 2  # Scale to 0-10
    return None


def eval_ipq(gen_images):
    """IPQ: Image Perceptual Quality (average over generated images, 0-10)"""
    scores = []
    for img_path in gen_images:
        if not os.path.exists(img_path):
            continue
        response = call_multimodal(IPQ_PROMPT, [img_path])
        score = parse_int_score(response, 0, 10)
        if score is not None:
            scores.append(score)
        print(f"      [IPQ] {os.path.basename(img_path)}: {score} (raw: {repr(response[:50]) if response else 'None'})")
        time.sleep(0.3)
    if scores:
        return sum(scores) / len(scores), scores
    return None, None


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Baseline 5-metric evaluation with claude-opus-4-7")
    parser.add_argument("--benchmark_path", type=str, required=True)
    parser.add_argument("--inference_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--start_index", type=int, default=None, help="Start from this sample index (0-based)")
    parser.add_argument("--end_index", type=int, default=None, help="End at this sample index (exclusive)")
    args = parser.parse_args()

    with open(args.benchmark_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    if args.start_index is not None or args.end_index is not None:
        s = args.start_index or 0
        e = args.end_index or len(dataset)
        dataset = dataset[s:e]
        print(f"Slicing dataset: [{s}:{e}] -> {len(dataset)} samples")

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"=== Baseline Evaluation (claude-opus-4-7) ===")
    print(f"Dataset: {len(dataset)} samples")
    print(f"Inference dir: {args.inference_dir}")
    print(f"Output dir: {args.output_dir}")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    all_results = {}
    for idx, item in enumerate(dataset):
        index = item["index"]
        project_dir = os.path.join(args.inference_dir, str(index).zfill(3))

        html_path = os.path.join(project_dir, "main.html")
        screenshot_path = os.path.join(project_dir, "screenshot.jpg")

        if not os.path.exists(html_path):
            print(f"\n[SKIP] {index}: main.html not found")
            continue
        if not os.path.exists(screenshot_path):
            print(f"\n[SKIP] {index}: screenshot.jpg not found")
            continue

        print(f"\n{'='*50}")
        print(f"[{idx+1}/{len(dataset)}] Evaluating: {index}")
        print(f"{'='*50}")

        # Find source & generated images
        source_img_dir = os.path.join(project_dir, "source_images")
        source_images = []
        if os.path.exists(source_img_dir):
            source_images = sorted([os.path.join(source_img_dir, f) for f in os.listdir(source_img_dir)
                                    if f.lower().endswith((".jpg", ".jpeg", ".png"))])

        assets_dir = os.path.join(project_dir, "assets")
        gen_images = []
        if os.path.exists(assets_dir):
            gen_images = sorted([os.path.join(assets_dir, f) for f in os.listdir(assets_dir)
                                 if f.lower().endswith((".jpg", ".jpeg", ".png"))])

        result = {"index": index, "timestamp": datetime.now().isoformat()}

        # 1. WCA
        print("  [1/5] WCA...")
        wca_score = eval_wca(screenshot_path)
        result["wca"] = wca_score
        print(f"    => WCA = {wca_score}")
        time.sleep(0.5)

        # 2. WDQ
        print("  [2/5] WDQ...")
        wdq_avg, wdq_sub = eval_wdq(screenshot_path)
        result["wdq"] = {"average_score": wdq_avg, "sub_scores": wdq_sub}
        print(f"    => WDQ = {wdq_avg} (sub: {wdq_sub})")
        time.sleep(0.5)

        # 3. WIF
        print("  [3/5] WIF...")
        instructions = item.get("user_instructions", [])
        if instructions:
            with open(html_path, "r", encoding="utf-8") as f:
                html_code = f.read()
            wif_results = eval_wif(html_code, instructions)
            passed_count = sum(1 for r in wif_results if r["passed"])
            wif_score = passed_count / len(instructions) * 10 if instructions else 0
            result["wif"] = {"details": wif_results, "score": round(wif_score, 2),
                             "passed": passed_count, "total": len(instructions)}
            print(f"    => WIF = {wif_score:.1f}/10 ({passed_count}/{len(instructions)})")
        else:
            result["wif"] = {"score": 0, "error": "no instructions"}
            print("    => WIF = 0 (no instructions)")
        time.sleep(0.5)

        # 4. VCIF
        print("  [4/5] VCIF...")
        vci_type = item.get("visual_content_instruction_type", "")
        vci_instruction = item.get("visual_content_instruction", "")
        if vci_type and vci_instruction and source_images and gen_images:
            vcif_score = eval_vcif(source_images[0], gen_images, vci_type, vci_instruction)
            result["vcif"] = {"score": vcif_score, "type": vci_type, "instruction": vci_instruction}
            print(f"    => VCIF = {vcif_score}/10 (type: {vci_type})")
        else:
            result["vcif"] = {"score": None, "error": "missing data",
                              "type": vci_type, "src": len(source_images), "gen": len(gen_images)}
            print(f"    => VCIF = SKIP (type={vci_type}, src={len(source_images)}, gen={len(gen_images)})")
        time.sleep(0.5)

        # 5. IPQ
        print("  [5/5] IPQ...")
        if gen_images:
            ipq_avg, ipq_scores = eval_ipq(gen_images)
            result["ipq"] = {"average_score": ipq_avg, "per_image_scores": ipq_scores}
            print(f"    => IPQ = {ipq_avg}/10 (images: {len(ipq_scores)})" if ipq_avg else "    => IPQ = None")
        else:
            result["ipq"] = {"average_score": None, "error": "no generated images"}
            print("    => IPQ = SKIP (no images)")

        all_results[index] = result

        # Incremental save after each sample
        output_path = os.path.join(args.output_dir, "eval_result_claude.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)

    # Final Summary
    print(f"\n{'='*60}")
    print(f"=== SUMMARY ({len(all_results)} samples) ===")
    print(f"{'='*60}")

    summary = {}
    for metric in ["wca", "wdq", "wif", "vcif", "ipq"]:
        scores = []
        for r in all_results.values():
            val = None
            if metric == "wca":
                val = r.get("wca")
            elif metric == "wdq":
                val = r.get("wdq", {}).get("average_score")
            elif metric == "wif":
                val = r.get("wif", {}).get("score")
            elif metric == "vcif":
                val = r.get("vcif", {}).get("score")
            elif metric == "ipq":
                val = r.get("ipq", {}).get("average_score")
            if val is not None:
                scores.append(val)
        if scores:
            avg = sum(scores) / len(scores)
            summary[metric] = {"avg": round(avg, 2), "n": len(scores), "min": min(scores), "max": max(scores)}
            print(f"  {metric.upper():5s}: {avg:5.2f}/10  (n={len(scores)}, min={min(scores)}, max={max(scores)})")
        else:
            summary[metric] = {"avg": None, "n": 0}
            print(f"  {metric.upper():5s}:   N/A  (no valid scores)")

    result["summary"] = summary

    output_path = os.path.join(args.output_dir, "eval_result_claude.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
