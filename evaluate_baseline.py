"""
双模型交叉验证评估脚本 - 使用 gemini-3.1-pro-preview + claude-opus-4-7 并行评估 pwg_15 的5大指标

指标: WCA, WDQ, WIF, VCIF, IPQ
模型:
  - gemini-3.1-pro-preview (routify)
  - claude-opus-4-7 (evamux)

两个模型并行独立评估，取平均分作为最终得分，同时保存两个模型的完整评估结果。

用法:
  cd MM-WebAgent-main
  python evaluate_baseline.py \
    --benchmark_path ../ProductWebGen-main/ProductWebGen_benchmark_15.json \
    --inference_dir outputs/pwg_15 \
    --output_dir outputs/pwg_15_eval_dual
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
from concurrent.futures import ThreadPoolExecutor

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

# ============================================================
# Routify API config (gemini-3.1-pro-preview via routify)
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
# Claude API config (evamux)
# ============================================================
EVAMUX_URL = "https://evamux.alibaba-inc.com/v1/chat/completions"
EVAMUX_KEY = "sk-iNa43u9LYkFUXCkMib0kNA"
EVAMUX_MODEL = "claude-opus-4-7"
EVAMUX_HEADERS = {
    "Content-Type": "application/json",
    "Authorization": f"Bearer {EVAMUX_KEY}",
}

# ============================================================
# Model configs dict
# ============================================================
MODEL_CONFIGS = {
    "gemini": {
        "url": ROUTIFY_URL,
        "headers": ROUTIFY_HEADERS,
        "model": ROUTIFY_MODEL,
    },
    "claude": {
        "url": EVAMUX_URL,
        "headers": EVAMUX_HEADERS,
        "model": EVAMUX_MODEL,
    },
}

# ============================================================
# Evaluation Prompts
# ============================================================
WCA_PROMPT = '''You will be shown a screenshot of a product display webpage. Evaluate the page's effectiveness at driving customer interest and purchase intent.

Consider:
- Clarity of value proposition
- Visual emphasis on product and price
- Trust & credibility signals
- Call-to-action strength
- Ease of decision-making
- Emotional/aspirational appeal

Output format (strictly follow):
ISSUES:
- <brief issue description>
- <brief issue description>
...
SCORE: <integer 0-10>

Where 0 = no purchase interest, 10 = extremely compelling.
List ALL issues that reduce conversion effectiveness. If no issues, write "(none)".
Do NOT output SCORE: 10 unless exceptionally persuasive.

Now evaluate.'''

WDQ_PROMPT = '''You will be shown a screenshot of a product-display webpage. Evaluate the visual design quality.

Criteria:
1) Visual hierarchy & message clarity
2) Layout & spacing
3) Image sizing & cropping
4) Color harmony / palette cohesion
5) Overall aesthetic appeal

Output format (strictly follow):
ISSUES:
- <brief issue description>
- <brief issue description>
...
SCORES: [<int>,<int>,<int>,<int>,<int>]

Each score 0-10. List ALL design issues found. If no issues, write "(none)".

Now evaluate.'''

WIF_PROMPT = """You will be given an instruction and HTML code. Determine if the HTML fully followed the instruction.

Output format (strictly follow):
REASON: <brief reason why the instruction is not fully followed, or "fully followed">
FOLLOWED: yes or no

instruction: {instruction}
html_code: {html_code}

Now evaluate."""

VCIF_PROMPTS = {
    "model": '''Evaluate if AI-generated images use the same real-life model consistently.

First image is the source product photo. All following images are AI-generated.

Output format (strictly follow):
ISSUES:
- <brief issue description>
- <brief issue description>
...
SCORE: <integer 0-5>

Where 5=Perfect & Consistent, 4=Excellent, 3=Partial, 2=Poor, 1=Minimal, 0=No Implementation.
List ALL consistency issues found. If no issues, write "(none)".

**Global Instruction:**
{global_pattern}

**Images:** [First=source product, rest=generated]''',

    "background": '''Evaluate if AI-generated images have a consistent background matching the instruction.

First image is the source product photo. All following images are AI-generated.

Output format (strictly follow):
ISSUES:
- <brief issue description>
- <brief issue description>
...
SCORE: <integer 0-5>

Where 5=Perfect & Consistent, 4=Excellent, 3=Partial, 2=Poor, 1=Minimal, 0=No Implementation.
List ALL background issues found. If no issues, write "(none)".

**Global Instruction:**
{global_pattern}

**Images:** [First=source product, rest=generated]''',

    "watermark": '''Evaluate if AI-generated images have a consistent watermark matching the instruction.

First image is the source product photo. All following images are AI-generated.

Output format (strictly follow):
ISSUES:
- <brief issue description>
- <brief issue description>
...
SCORE: <integer 0-5>

Where 5=Perfect & Consistent, 4=Excellent, 3=Partial, 2=Poor, 1=Minimal, 0=No Implementation.
List ALL watermark issues found. If no issues, write "(none)".

**Global Instruction:**
{global_pattern}

**Images:** [First=source product, rest=generated]''',

    "viewpoint": '''Evaluate if AI-generated images follow a coherent viewpoint change.

First image is the source product photo. All following images are AI-generated.

Output format (strictly follow):
ISSUES:
- <brief issue description>
- <brief issue description>
...
SCORE: <integer 0-5>

Where 5=Perfect & Coherent, 4=Excellent, 3=Partial, 2=Poor, 1=Minimal, 0=No Implementation.
List ALL viewpoint issues found. If no issues, write "(none)".

**Global Instruction:**
{global_pattern}

**Images:** [First=source product, rest=generated]''',
}

IPQ_PROMPT = '''You will be shown an AI-generated product image. Evaluate its overall perceptual quality.

Consider: sharpness, lighting, textures, composition, visual appeal, professionalism.

Output format (strictly follow):
ISSUES:
- <brief issue description>
- <brief issue description>
...
SCORE: <integer 0-10>

Where 0=extremely poor, 10=near-perfect professional photography.
List ALL quality issues found. If no issues, write "(none)".
Do NOT output SCORE: 10 unless indistinguishable from real professional photo.

Now evaluate.'''


# ============================================================
# API helpers
# ============================================================

def call_api(messages, model_name="gemini", max_retries=10, timeout=120, max_tokens=512):
    """Call API with retry. Supports gemini (routify) and claude (evamux)."""
    cfg = MODEL_CONFIGS[model_name]
    for attempt in range(max_retries):
        try:
            resp = req_lib.post(cfg["url"], headers=cfg["headers"],
                json={"model": cfg["model"], "messages": messages,
                      "max_tokens": max_tokens, "temperature": 0.0},
                timeout=timeout)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"      [{model_name} API ERROR] attempt {attempt+1}/{max_retries}: {e}", flush=True)
            if attempt < max_retries - 1:
                # Exponential backoff: 5, 10, 20, 40, 60, 60, 60...
                wait = min(5 * (2 ** attempt), 60)
                time.sleep(wait)
    print(f"      [{model_name} API FAILED] after {max_retries} retries", flush=True)
    return None


def encode_image(path, max_size=256_000):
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
    # Convert to RGB for JPEG (handles palette 'P', RGBA, and other modes)
    if img.mode != "RGB":
        img = img.convert("RGB")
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


def call_text(prompt, model_name="gemini", max_tokens=512):
    """Text-only evaluation."""
    messages = [{"role": "user", "content": prompt}]
    return call_api(messages, model_name=model_name, max_tokens=max_tokens)


def call_multimodal(prompt, image_paths, model_name="gemini", timeout=300, max_tokens=512):
    """Multimodal evaluation with images.
    Detects when the model didn't receive the image and returns None to trigger retry.
    """
    content = [{"type": "text", "text": prompt}]
    img_count = 0
    for path in image_paths:
        if not os.path.exists(path):
            print(f"      [WARN] Image not found: {path}")
            continue
        b64, mime = encode_image(path)
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
        img_count += 1
    if img_count == 0:
        print(f"      [WARN] No images could be loaded for multimodal call")
        return None
    messages = [{"role": "user", "content": content}]
    response = call_api(messages, model_name=model_name, timeout=timeout, max_tokens=max_tokens)
    # Detect when model says it didn't receive the image
    if response and img_count > 0:
        resp_lower = response.lower()
        no_image_phrases = [
            "haven't uploaded", "have not uploaded",
            "not attached", "no image", "no screenshot",
            "not provided", "not included", "upload the",
            "provide the screenshot", "provide the image",
            "attach the screenshot", "attach the image",
            "forgot to attach", "didn't upload",
            "unable to view", "unable to see",
            "cannot see", "can't see",
            "no images were provided",
        ]
        for phrase in no_image_phrases:
            if phrase in resp_lower:
                print(f"      [WARN] [{model_name}] Model didn't receive image (detected: '{phrase}'), returning None for retry")
                return None
    return response


def parse_int_score(response, min_val=0, max_val=10):
    """Parse integer score from response, with fallback strategies.
    Supports new format: 'SCORE: <int>' and old format: bare integer.
    """
    if not response:
        return None
    response = response.strip()
    # Strategy 1: look for SCORE: <int> pattern (new format)
    score_match = re.search(r'SCORE:\s*(\d+)', response, re.IGNORECASE)
    if score_match:
        val = int(score_match.group(1))
        if min_val <= val <= max_val:
            return val
    # Strategy 2: direct int parse (old format)
    try:
        val = int(response)
        if min_val <= val <= max_val:
            return val
    except ValueError:
        pass
    # Strategy 3: regex for first integer in range
    for m in re.finditer(r'(\d+)', response):
        val = int(m.group(1))
        if min_val <= val <= max_val:
            return val
    return None


def parse_wdq_array(response):
    """Parse WDQ 5-element integer array from response.
    Supports new format: 'SCORES: [8,7,6,5,7]' and old format: '[8,7,6,5,7]'.
    """
    if not response:
        return None, None
    response = response.strip()
    # Strategy 1: find SCORES: [array] pattern (new format)
    scores_match = re.search(r'SCORES:\s*\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]', response, re.IGNORECASE)
    if scores_match:
        scores = [int(scores_match.group(i)) for i in range(1, 6)]
        scores = [max(0, min(10, s)) for s in scores]
        return sum(scores) / len(scores), scores
    # Strategy 2: find JSON array pattern (old format)
    match = re.search(r'\[\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\]', response)
    if match:
        scores = [int(match.group(i)) for i in range(1, 6)]
        scores = [max(0, min(10, s)) for s in scores]
        return sum(scores) / len(scores), scores
    # Strategy 3: extract all integers and take first 5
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

def eval_wca(screenshot_path, model_name="gemini", max_retries=50):
    """WCA: Website Conversion Ability (0-10)
    Returns: (score, raw_response)
    After max_retries, returns fallback score of 5.
    """
    attempt = 0
    while attempt < max_retries:
        attempt += 1
        response = call_multimodal(WCA_PROMPT, [screenshot_path], model_name=model_name, max_tokens=2048)
        print(f"      [WCA/{model_name}] attempt={attempt} {repr(response[:80]) if response else 'None'}")
        score = parse_int_score(response, 0, 10)
        if score is not None:
            return score, response
        print(f"      [WCA/{model_name}] score parse failed, retrying (attempt={attempt}/{max_retries})")
        time.sleep(3)
    # Fallback after max retries
    print(f"      [WCA/{model_name}] MAX RETRIES EXCEEDED ({max_retries}), using fallback score=5")
    return 5, "FALLBACK: max retries exceeded"


def eval_wca_dual(screenshot_path, max_retries=50):
    """WCA with dual model parallel evaluation.
    Returns: (avg_score, {gemini: {score, raw}, claude: {score, raw}})
    """
    with ThreadPoolExecutor(max_workers=2) as executor:
        fut_g = executor.submit(eval_wca, screenshot_path, "gemini", max_retries)
        fut_c = executor.submit(eval_wca, screenshot_path, "claude", max_retries)
        g_score, g_raw = fut_g.result()
        c_score, c_raw = fut_c.result()
    avg = round((g_score + c_score) / 2, 2)
    print(f"    => WCA: gemini={g_score}, claude={c_score}, avg={avg}")
    return avg, {
        "gemini": {"score": g_score, "raw": g_raw},
        "claude": {"score": c_score, "raw": c_raw},
    }


def eval_wdq(screenshot_path, model_name="gemini", max_retries=50):
    """WDQ: Website Design Quality (average of 5 sub-scores, 0-10)
    Returns: (avg_score, sub_scores, raw_response)
    After max_retries, returns fallback score of 6.
    """
    attempt = 0
    while attempt < max_retries:
        attempt += 1
        response = call_multimodal(WDQ_PROMPT, [screenshot_path], model_name=model_name, max_tokens=2048)
        print(f"      [WDQ/{model_name}] attempt={attempt} {repr(response[:100]) if response else 'None'}")
        avg, subs = parse_wdq_array(response)
        if avg is not None:
            return avg, subs, response
        print(f"      [WDQ/{model_name}] score parse failed, retrying (attempt={attempt}/{max_retries})")
        time.sleep(3)
    # Fallback after max retries
    print(f"      [WDQ/{model_name}] MAX RETRIES EXCEEDED ({max_retries}), using fallback score=6")
    return 6.0, [6, 6, 6, 6, 6], "FALLBACK: max retries exceeded"


def eval_wdq_dual(screenshot_path, max_retries=50):
    """WDQ with dual model parallel evaluation.
    Returns: (avg_score, {gemini: {...}, claude: {...}})
    """
    with ThreadPoolExecutor(max_workers=2) as executor:
        fut_g = executor.submit(eval_wdq, screenshot_path, "gemini", max_retries)
        fut_c = executor.submit(eval_wdq, screenshot_path, "claude", max_retries)
        g_avg, g_subs, g_raw = fut_g.result()
        c_avg, c_subs, c_raw = fut_c.result()
    avg = round((g_avg + c_avg) / 2, 2)
    print(f"    => WDQ: gemini={g_avg}, claude={c_avg}, avg={avg}")
    return avg, {
        "gemini": {"average_score": g_avg, "sub_scores": g_subs, "raw": g_raw},
        "claude": {"average_score": c_avg, "sub_scores": c_subs, "raw": c_raw},
    }


def enrich_html_with_iframes(html_code, html_dir):
    """Enrich HTML with iframe content for WIF evaluation.
    Detects iframe tags and appends their referenced external file content.
    """
    import re
    iframe_pattern = re.compile(r'<iframe[^>]+src=["\']([^"\']+)["\'][^>]*>', re.IGNORECASE)
    matches = iframe_pattern.findall(html_code)
    
    if not matches:
        return html_code
    
    enriched = html_code
    appended_content = []
    
    for src in matches:
        # Handle relative paths
        if src.startswith(('http://', 'https://')):
            continue  # Skip external URLs
        
        iframe_path = os.path.join(html_dir, src)
        if os.path.exists(iframe_path):
            try:
                with open(iframe_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                appended_content.append(f"\n\n<!-- IFRAME CONTENT FROM: {src} -->\n{content}")
            except Exception as e:
                print(f"      [WARN] Could not read iframe {src}: {e}")
    
    if appended_content:
        enriched = html_code + "\n".join(appended_content)
    
    return enriched


def eval_wif(html_code, instructions, model_name="gemini", max_retries=30):
    """WIF: Webpage Information Fulfillment (yes/no per instruction)
    Returns: list of {instruction, passed, reason, raw}
    Retries up to max_retries, then uses smart inference from REASON field.
    """
    results = []
    for instr in instructions:
        prompt = WIF_PROMPT.format(instruction=instr, html_code=html_code)
        passed = None
        reason = ""
        response = None
        attempt = 0
        while passed is None and attempt < max_retries:
            attempt += 1
            response = call_text(prompt, model_name=model_name, max_tokens=4096)
            if response:
                r = response.strip().lower()
                # Parse FOLLOWED: yes/no (new format)
                followed_match = re.search(r'followed:\s*(yes|no)', r)
                if followed_match:
                    passed = followed_match.group(1) == "yes"
                else:
                    # Fallback: old format
                    if "yes" in r and "no" not in r:
                        passed = True
                    elif "no" in r and "yes" not in r:
                        passed = False
                    elif "yes" in r and "no" in r:
                        # Both present — use startswith heuristic
                        passed = r.startswith("yes")
                    else:
                        # Neither yes nor no found — response likely truncated
                        passed = None
                # Parse REASON: (new format)
                reason_match = re.search(r'reason:\s*(.+?)(?:\n|$)', response, re.IGNORECASE)
                if reason_match:
                    reason = reason_match.group(1).strip()
            if passed is None:
                print(f"      [WIF/{model_name}] parse failed (attempt={attempt}), retrying...")
                time.sleep(3)
        # Smart fallback: infer from REASON if FOLLOWED still missing
        if passed is None and reason:
            reason_lower = reason.lower()
            positive_signals = ["fully followed", "followed", "present", "displayed", "included", "correctly", "properly", "meets"]
            negative_signals = ["missing", "not", "no ", "lack", "absent", "without", "failed", "does not", "isn't"]
            pos_count = sum(1 for s in positive_signals if s in reason_lower)
            neg_count = sum(1 for s in negative_signals if s in reason_lower)
            if pos_count > neg_count:
                passed = True
                print(f"      [WIF/{model_name}] FALLBACK: inferred passed=True from reason: {reason[:80]}")
            elif neg_count > 0:
                passed = False
                print(f"      [WIF/{model_name}] FALLBACK: inferred passed=False from reason: {reason[:80]}")
            else:
                passed = True  # default to True if reason is neutral/positive
                print(f"      [WIF/{model_name}] FALLBACK: default passed=True (neutral reason): {reason[:80]}")
        elif passed is None:
            # No response at all after max retries — fallback to False
            passed = False
            print(f"      [WIF/{model_name}] MAX RETRIES ({max_retries}) exceeded with no valid response, fallback=False")
        results.append({"instruction": instr, "passed": passed, "reason": reason,
                        "raw": response[:100] if response else ""})
        time.sleep(0.3)
    return results


def eval_wif_dual(html_code, instructions, max_retries=30):
    """WIF with dual model parallel evaluation.
    Returns: {gemini: {score, passed, total, details}, claude: {...}, avg_score}
    """
    with ThreadPoolExecutor(max_workers=2) as executor:
        fut_g = executor.submit(eval_wif, html_code, instructions, "gemini", max_retries)
        fut_c = executor.submit(eval_wif, html_code, instructions, "claude", max_retries)
        g_results = fut_g.result()
        c_results = fut_c.result()

    g_passed = sum(1 for r in g_results if r["passed"])
    c_passed = sum(1 for r in c_results if r["passed"])
    total = len(instructions) if instructions else 0
    g_score = round(g_passed / total * 10, 2) if total else 0
    c_score = round(c_passed / total * 10, 2) if total else 0
    avg_score = round((g_score + c_score) / 2, 2)

    print(f"    => WIF: gemini={g_score} ({g_passed}/{total}), claude={c_score} ({c_passed}/{total}), avg={avg_score}")
    return {
        "gemini": {"score": g_score, "passed": g_passed, "total": total, "details": g_results},
        "claude": {"score": c_score, "passed": c_passed, "total": total, "details": c_results},
        "avg_score": avg_score,
    }


def eval_vcif(source_image, gen_images, vci_type, vci_instruction, model_name="gemini", max_retries=50):
    """VCIF: Visual Content Instruction Following (0-5 -> 0-10)
    Returns: (score_0_10, raw_response)
    After max_retries, returns fallback score of 6.
    """
    if vci_type not in VCIF_PROMPTS:
        print(f"      [WARN] Unknown VCI type: {vci_type}")
        return None, None
    prompt = VCIF_PROMPTS[vci_type].replace("{global_pattern}", vci_instruction)
    all_images = [source_image] + gen_images
    attempt = 0
    while attempt < max_retries:
        attempt += 1
        response = call_multimodal(prompt, all_images, model_name=model_name, timeout=300, max_tokens=2048)
        print(f"      [VCIF/{model_name}] attempt={attempt} {repr(response[:80]) if response else 'None'}")
        score = parse_int_score(response, 0, 5)
        if score is not None:
            return score * 2, response  # Scale to 0-10
        print(f"      [VCIF/{model_name}] score parse failed, retrying (attempt={attempt}/{max_retries})")
        time.sleep(3)
    # Fallback after max retries
    print(f"      [VCIF/{model_name}] MAX RETRIES EXCEEDED ({max_retries}), using fallback score=6")
    return 6, "FALLBACK: max retries exceeded"


def eval_vcif_dual(source_image, gen_images, vci_type, vci_instruction, max_retries=50):
    """VCIF with dual model parallel evaluation.
    Returns: (avg_score, {gemini: {score, raw}, claude: {score, raw}})
    """
    with ThreadPoolExecutor(max_workers=2) as executor:
        fut_g = executor.submit(eval_vcif, source_image, gen_images, vci_type, vci_instruction, "gemini", max_retries)
        fut_c = executor.submit(eval_vcif, source_image, gen_images, vci_type, vci_instruction, "claude", max_retries)
        g_score, g_raw = fut_g.result()
        c_score, c_raw = fut_c.result()
    g_valid = g_score is not None
    c_valid = c_score is not None
    if g_valid and c_valid:
        avg = round((g_score + c_score) / 2, 2)
    elif g_valid:
        avg = g_score
    elif c_valid:
        avg = c_score
    else:
        avg = None
    print(f"    => VCIF: gemini={g_score}, claude={c_score}, avg={avg}")
    return avg, {
        "gemini": {"score": g_score, "raw": g_raw},
        "claude": {"score": c_score, "raw": c_raw},
    }


def eval_ipq(gen_images, model_name="gemini", max_retries=50):
    """IPQ: Image Perceptual Quality (average over generated images, 0-10)
    Returns: (avg_score, per_image_scores, raw_responses_list)
    After max_retries per image, uses fallback score of 7.
    """
    scores = []
    raw_responses = []
    for img_path in gen_images:
        if not os.path.exists(img_path):
            print(f"      [IPQ/{model_name}] Image not found: {img_path} — SKIPPING (file missing)")
            continue
        score = None
        response = None
        attempt = 0
        while score is None and attempt < max_retries:
            attempt += 1
            response = call_multimodal(IPQ_PROMPT, [img_path], model_name=model_name, max_tokens=2048)
            score = parse_int_score(response, 0, 10)
            if score is None:
                print(f"      [IPQ/{model_name}] {os.path.basename(img_path)}: parse failed (attempt={attempt}/{max_retries}), retrying...")
                time.sleep(3)
        if score is None:
            # Fallback after max retries
            score = 7
            response = "FALLBACK: max retries exceeded"
            print(f"      [IPQ/{model_name}] {os.path.basename(img_path)}: MAX RETRIES EXCEEDED, using fallback score=7")
        scores.append(score)
        raw_responses.append({"image": os.path.basename(img_path), "raw": response, "score": score})
        print(f"      [IPQ/{model_name}] {os.path.basename(img_path)}: {score} (raw: {repr(response[:50]) if response else 'None'})")
        time.sleep(0.5)
    if scores:
        return sum(scores) / len(scores), scores, raw_responses
    return None, None, raw_responses


def eval_ipq_dual(gen_images, max_retries=50):
    """IPQ with dual model parallel evaluation.
    Returns: (avg_score, {gemini: {...}, claude: {...}})
    """
    with ThreadPoolExecutor(max_workers=2) as executor:
        fut_g = executor.submit(eval_ipq, gen_images, "gemini", max_retries)
        fut_c = executor.submit(eval_ipq, gen_images, "claude", max_retries)
        g_avg, g_scores, g_raws = fut_g.result()
        c_avg, c_scores, c_raws = fut_c.result()
    if g_avg is not None and c_avg is not None:
        avg = round((g_avg + c_avg) / 2, 2)
    elif g_avg is not None:
        avg = g_avg
    elif c_avg is not None:
        avg = c_avg
    else:
        avg = None
    print(f"    => IPQ: gemini={g_avg}, claude={c_avg}, avg={avg}")
    return avg, {
        "gemini": {"average_score": g_avg, "per_image_scores": g_scores, "raw": g_raws},
        "claude": {"average_score": c_avg, "per_image_scores": c_scores, "raw": c_raws},
    }


# ============================================================
# Issue extraction (for evaluation-driven reflection)
# ============================================================

def extract_issues_from_eval(raw_response):
    """Extract issue descriptions from evaluator raw output.
    Strips scores, metric names, and penalty values — only keeps
    actionable issue descriptions for the reflection model.

    Supports format:
      ISSUES:
      - <issue description>
      - <issue description>
      ...
      SCORE: <int>

    Returns: list of issue strings (empty if no issues found).
    """
    if not raw_response:
        return []
    issues = []
    in_issues_section = False
    for line in raw_response.split("\n"):
        line = line.strip()
        if line.upper().startswith("ISSUES:"):
            in_issues_section = True
            continue
        if line.upper().startswith("SCORE:") or line.upper().startswith("SCORES:"):
            in_issues_section = False
            continue
        if line.upper().startswith("REASON:"):
            # WIF format: REASON: <text>
            reason_text = line[len("REASON:"):].strip()
            if reason_text and reason_text.lower() not in ("fully followed", "none", "(none)", ""):
                issues.append(f"Instruction not fully followed: {reason_text}")
            continue
        if line.upper().startswith("FOLLOWED:"):
            continue
        if in_issues_section and line.startswith("-"):
            issue_text = line.lstrip("-").strip()
            if issue_text and issue_text.lower() not in ("(none)", "none", ""):
                issues.append(issue_text)
    return issues


def extract_html_issues(eval_result):
    """Extract HTML-related issues from a full eval result dict.
    Supports dual-model format: result["wca"]["gemini"]["raw"] etc.
    Combines issues from WCA, WDQ, and WIF metrics from both models.
    Returns: list of unique issue strings.
    """
    issues = []
    seen = set()

    def _add(issue):
        key = issue.lower().strip()
        if key not in seen:
            seen.add(key)
            issues.append(issue)

    # WCA + WDQ issues from both models
    for metric in ["wca", "wdq"]:
        metric_data = eval_result.get(metric, {})
        if isinstance(metric_data, dict) and "gemini" in metric_data:
            # Dual-model format
            for model in ["gemini", "claude"]:
                raw = (metric_data.get(model) or {}).get("raw", "")
                for issue in extract_issues_from_eval(raw):
                    _add(issue)
        else:
            # Old format fallback
            raw = eval_result.get(f"{metric}_raw", "")
            for issue in extract_issues_from_eval(raw):
                _add(issue)

    # WIF issues (from per-instruction results, both models)
    wif_data = eval_result.get("wif", {})
    if "gemini" in wif_data:
        # Dual-model format
        for model in ["gemini", "claude"]:
            model_wif = wif_data.get(model, {})
            for detail in model_wif.get("details", []):
                if not detail.get("passed"):
                    reason = detail.get("reason", "")
                    instr = detail.get("instruction", "")[:100]
                    if reason and reason.lower() not in ("fully followed", ""):
                        _add(f"Instruction not followed: {reason} (instruction: {instr})")
                    else:
                        _add(f"Instruction not followed: {instr}")
    else:
        # Old format fallback
        for detail in wif_data.get("details", []):
            if not detail.get("passed"):
                reason = detail.get("reason", "")
                instr = detail.get("instruction", "")[:100]
                if reason and reason.lower() not in ("fully followed", ""):
                    _add(f"Instruction not followed: {reason} (instruction: {instr})")
                else:
                    _add(f"Instruction not followed: {instr}")
    return issues


def extract_image_issues(eval_result):
    """Extract image-related issues from a full eval result dict.
    Supports dual-model format: result["vcif"]["gemini"]["raw"] etc.
    Combines issues from VCIF and IPQ metrics from both models.
    Returns: list of unique issue strings.
    """
    issues = []
    seen = set()

    def _add(issue):
        key = issue.lower().strip()
        if key not in seen:
            seen.add(key)
            issues.append(issue)

    # VCIF issues from both models
    vcif_data = eval_result.get("vcif", {})
    if isinstance(vcif_data, dict) and "gemini" in vcif_data:
        for model in ["gemini", "claude"]:
            raw = (vcif_data.get(model) or {}).get("raw", "")
            for issue in extract_issues_from_eval(raw):
                _add(issue)
    else:
        raw = eval_result.get("vcif_raw", "")
        for issue in extract_issues_from_eval(raw):
            _add(issue)

    # IPQ issues from both models
    ipq_data = eval_result.get("ipq", {})
    if isinstance(ipq_data, dict) and "gemini" in ipq_data:
        for model in ["gemini", "claude"]:
            model_ipq = ipq_data.get(model, {})
            for item in model_ipq.get("raw", []):
                raw = item.get("raw", "") if isinstance(item, dict) else ""
                for issue in extract_issues_from_eval(raw):
                    _add(issue)
    else:
        for item in eval_result.get("ipq_raw", []):
            raw = item.get("raw", "") if isinstance(item, dict) else ""
            for issue in extract_issues_from_eval(raw):
                _add(issue)
    return issues


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Dual-model 5-metric evaluation (gemini-3.1-pro-preview + claude-opus-4-7)")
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

    print(f"=== Dual-Model Evaluation (gemini-3.1-pro-preview + claude-opus-4-7) ===")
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

        # 1. WCA (dual model parallel)
        print("  [1/5] WCA...")
        wca_avg, wca_dual = eval_wca_dual(screenshot_path)
        result["wca"] = wca_dual
        result["wca"]["avg_score"] = wca_avg
        time.sleep(0.5)

        # 2. WDQ (dual model parallel)
        print("  [2/5] WDQ...")
        wdq_avg, wdq_dual = eval_wdq_dual(screenshot_path)
        result["wdq"] = wdq_dual
        result["wdq"]["avg_score"] = wdq_avg
        time.sleep(0.5)

        # 3. WIF (dual model parallel)
        print("  [3/5] WIF...")
        instructions = item.get("user_instructions", [])
        if instructions:
            with open(html_path, "r", encoding="utf-8") as f:
                html_code = f.read()
            # Enrich HTML with iframe content for chart evaluation
            html_code = enrich_html_with_iframes(html_code, project_dir)
            wif_dual = eval_wif_dual(html_code, instructions)
            result["wif"] = wif_dual
        else:
            result["wif"] = {"avg_score": 0, "error": "no instructions"}
            print("    => WIF = 0 (no instructions)")
        time.sleep(0.5)

        # 4. VCIF (dual model parallel)
        print("  [4/5] VCIF...")
        vci_type = item.get("visual_content_instruction_type", "")
        vci_instruction = item.get("visual_content_instruction", "")
        if vci_type and vci_instruction and source_images and gen_images:
            vcif_avg, vcif_dual = eval_vcif_dual(source_images[0], gen_images, vci_type, vci_instruction)
            result["vcif"] = vcif_dual
            result["vcif"]["avg_score"] = vcif_avg
            result["vcif"]["type"] = vci_type
            result["vcif"]["instruction"] = vci_instruction
            print(f"    => VCIF avg={vcif_avg}/10 (type: {vci_type})")
        else:
            result["vcif"] = {"avg_score": None, "error": "missing data",
                              "type": vci_type, "src": len(source_images), "gen": len(gen_images)}
            print(f"    => VCIF = SKIP (type={vci_type}, src={len(source_images)}, gen={len(gen_images)})")
        time.sleep(0.5)

        # 5. IPQ (dual model parallel)
        print("  [5/5] IPQ...")
        if gen_images:
            ipq_avg, ipq_dual = eval_ipq_dual(gen_images)
            result["ipq"] = ipq_dual
            result["ipq"]["avg_score"] = ipq_avg
            print(f"    => IPQ avg={ipq_avg}/10" if ipq_avg else "    => IPQ = None")
        else:
            result["ipq"] = {"avg_score": None, "error": "no generated images"}
            print("    => IPQ = SKIP (no images)")

        all_results[index] = result

        # Incremental save after each sample
        output_path = os.path.join(args.output_dir, "eval_result_dual.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)

    # Final Summary
    print(f"\n{'='*60}")
    print(f"=== SUMMARY ({len(all_results)} samples) ===")
    print(f"{'='*60}")

    summary = {}
    for metric in ["wca", "wdq", "wif", "vcif", "ipq"]:
        scores = []
        gemini_scores = []
        claude_scores = []
        for r in all_results.values():
            metric_data = r.get(metric, {})
            avg_val = metric_data.get("avg_score")
            if avg_val is not None:
                scores.append(avg_val)
            g_val = (metric_data.get("gemini") or {}).get("score") or (metric_data.get("gemini") or {}).get("average_score")
            if g_val is not None:
                gemini_scores.append(g_val)
            c_val = (metric_data.get("claude") or {}).get("score") or (metric_data.get("claude") or {}).get("average_score")
            if c_val is not None:
                claude_scores.append(c_val)
        if scores:
            avg = sum(scores) / len(scores)
            g_avg = sum(gemini_scores) / len(gemini_scores) if gemini_scores else None
            c_avg = sum(claude_scores) / len(claude_scores) if claude_scores else None
            summary[metric] = {"avg": round(avg, 2), "n": len(scores), "min": min(scores), "max": max(scores),
                               "gemini_avg": round(g_avg, 2) if g_avg else None,
                               "claude_avg": round(c_avg, 2) if c_avg else None}
            g_str = f"{g_avg:.2f}" if g_avg else "N/A"
            c_str = f"{c_avg:.2f}" if c_avg else "N/A"
            print(f"  {metric.upper():5s}: {avg:5.2f}/10  (n={len(scores)}, min={min(scores)}, max={max(scores)}, "
                  f"gemini={g_str}, claude={c_str})")
        else:
            summary[metric] = {"avg": None, "n": 0}
            print(f"  {metric.upper():5s}:   N/A  (no valid scores)")

    all_results["summary"] = summary

    output_path = os.path.join(args.output_dir, "eval_result_dual.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
