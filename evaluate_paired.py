"""
配对基准评估脚本 - 支持WIF清单化 + CTA/RLQ/BCS新指标

评估指标:
  所有Level: WCA, WDQ, WIF(checklist), VCIF, IPQ
  Level 3额外: CTA(对比表格准确性), RLQ(推荐逻辑质量), BCS(品牌一致性)

用法:
  cd MM-WebAgent-main
  source setup_env.sh
  python evaluate_paired.py \
    --benchmark_path datasets/paired_benchmark_test.json \
    --inference_dir outputs/pwg_paired_test \
    --output_dir outputs/pwg_paired_eval \
    --level 3
"""
import json
import os
import sys
import base64
import argparse
import time
import re
import requests as req_lib
from pathlib import Path
from datetime import datetime

REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
PWG_ROOT = os.path.join(REPO_ROOT, "..", "ProductWebGen-main")

# ============================================================
# Evaluation backend configuration
# ============================================================
# Default: evamux (qwen3.7-plus)
# Alternative: routify (gemini-3.1-pro-preview, etc.)
EVAL_BACKENDS = {
    "evamux": {
        "base_url": "https://evamux.alibaba-inc.com/v1",
        "api_key": "sk-20l5-nVm44PF94MHMPejQA",
        "default_model": "qwen3.7-plus",
    },
    "routify": {
        "base_url": "https://routify.alibaba-inc.com/protocol/openai/v1",
        "api_key": "sk-9eba1adb38fa4cb1af5dca05f58f8472",
        "default_model": "gemini-3.1-pro-preview",
        "extra_headers": {"bizCode": "default"},
    },
}

# Global eval backend (set via command-line arg)
_EVAL_BACKEND = "evamux"
_EVAL_MODEL = None  # None = use backend default


def _get_eval_config():
    """Return (base_url, api_key, model, extra_headers) for evaluation."""
    backend = EVAL_BACKENDS[_EVAL_BACKEND]
    model = _EVAL_MODEL or backend["default_model"]
    return backend["base_url"], backend["api_key"], model, backend.get("extra_headers", {})


# ============================================================
# API helpers (self-contained, no external imports)
# ============================================================

def request_text(user_prompt, system_prompt=None, model=None, max_retries=3, timeout=180):
    """Call text model via OpenAI-compatible API. Uses eval backend by default."""
    base_url, api_key, default_model, extra_headers = _get_eval_config()
    model = model or default_model
    url = f"{base_url.rstrip('/')}/chat/completions"

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    headers.update(extra_headers)

    for attempt in range(max_retries):
        try:
            resp = req_lib.post(url, headers=headers,
                json={"model": model, "messages": messages, "max_tokens": 4096, "temperature": 0.0},
                timeout=timeout)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"    [API ERROR] attempt {attempt+1} ({model}@{_EVAL_BACKEND}): {e}")
            if attempt < max_retries - 1:
                time.sleep(3)
    return None


def request_multimodal(image_paths, user_prompt, system_prompt=None, model=None, max_retries=3, timeout=180):
    """Call multimodal model with images. Uses eval backend by default."""
    base_url, api_key, default_model, extra_headers = _get_eval_config()
    model = model or default_model
    url = f"{base_url.rstrip('/')}/chat/completions"

    content = []
    if system_prompt:
        text_part = system_prompt + "\n\n" + user_prompt
        content.append({"type": "text", "text": text_part})
    else:
        content.append({"type": "text", "text": user_prompt})

    for path in image_paths:
        if not os.path.exists(path):
            continue
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        ext = os.path.splitext(path)[1].lower()
        mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
        content.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})

    messages = [{"role": "user", "content": content}]

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    headers.update(extra_headers)

    for attempt in range(max_retries):
        try:
            resp = req_lib.post(url, headers=headers,
                json={"model": model, "messages": messages, "max_tokens": 4096, "temperature": 0.0},
                timeout=timeout)
            resp.raise_for_status()
            return resp.json()["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"    [API ERROR] attempt {attempt+1} ({model}@{_EVAL_BACKEND}): {e}")
            if attempt < max_retries - 1:
                time.sleep(3)
    return None


def encode_image_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


# ============================================================
# Evaluation Prompts
# ============================================================

# --- WIF Checklist: evaluate each item independently ---
WIF_CHECKLIST_SYSTEM = """You are an HTML/CSS instruction compliance evaluator. You will be given:
1. A specific instruction/check item
2. The generated HTML code

Your task: Determine if the HTML code fully follows the given instruction.
- If the HTML code clearly and completely follows the instruction, output "yes".
- If the HTML code fails to follow the instruction, or only partially follows it, output "no".
- Output exactly one word: "yes" or "no" (lowercase)."""

WIF_CHECKLIST_USER = """Instruction to check:
{instruction}

Generated HTML code:
{html_code}"""

# --- WCA: Website Conversion Ability ---
WCA_SYSTEM = """You will be shown a screenshot of a product display webpage. Evaluate the page's effectiveness at driving customer interest and purchase intent. Output one integer from 0 to 10."""

WCA_USER = """Evaluate this webpage screenshot. Consider: clarity of value proposition, visual emphasis on product/price, trust signals, call-to-action strength, ease of decision-making, emotional appeal.
Output ONLY a single integer (0-10)."""

# --- WDQ: Website Design Quality ---
WDQ_SYSTEM = """You will be shown a screenshot of a product-display webpage. Evaluate the static visual quality across five criteria. For each, assign an integer score from 0 to 10."""

WDQ_USER = """Evaluate this webpage screenshot on these 5 criteria (output as JSON array of 5 integers):
1) Visual hierarchy & message clarity
2) Layout & spacing
3) Image sizing & cropping
4) Color harmony / palette cohesion
5) Overall aesthetic appeal
Output ONLY a JSON array like [8,7,6,5,9]."""

# --- VCIF: Visual Content Instruction Following ---
# Load from ProductWebGen prompts
_vcif_prompts = {}
_prompt_path = os.path.join(PWG_ROOT, "utils", "prompt.py")
if os.path.exists(_prompt_path):
    import importlib.util
    _spec = importlib.util.spec_from_file_location("pwg_prompts", _prompt_path)
    _pwg_mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_pwg_mod)
    _vcif_prompts = {
        "model": _pwg_mod.character_prompt,
        "viewpoint": _pwg_mod.angle_prompt,
        "watermark": _pwg_mod.watermark_prompt,
        "background": _pwg_mod.background_prompt,
    }

# --- IPQ: Image Perceptual Quality ---
IPQ_SYSTEM = """You are an expert image quality evaluator. You will be shown AI-generated images. Rate the overall perceptual quality (realism, detail, clarity, absence of artifacts) on a scale of 0 to 10. Output ONLY a single integer."""

# --- CTA: Comparison Table Accuracy (Level 3) ---
CTA_SYSTEM = """You are an expert evaluator for product comparison webpages. You will be given:
1. The product comparison requirements (what should be compared)
2. The generated HTML code containing a comparison table

Evaluate the comparison table's accuracy:
- Does it include all required comparison dimensions?
- Are the values correct for each product?
- Is the table structure clear and easy to read?

Output a JSON object:
{
  "dimensions_covered": <number of comparison dimensions found>,
  "dimensions_required": <number of comparison dimensions required>,
  "values_accurate": <0-10 accuracy score>,
  "structure_clarity": <0-10 clarity score>,
  "score": <overall 0-10 score>
}"""

# --- RLQ: Recommendation Logic Quality (Level 3) ---
RLQ_SYSTEM = """You are an expert evaluator for product recommendation systems. You will be given:
1. The recommendation rules (conditions for recommending each product)
2. The generated HTML code containing recommendation sections

Evaluate the recommendation logic quality:
- Are the recommendation conditions clearly stated?
- Does each recommendation logically match the stated condition?
- Are the recommendations helpful and actionable?
- Is the reasoning convincing?

Output a JSON object:
{
  "conditions_clear": <0-10>,
  "logic_match": <0-10>,
  "helpfulness": <0-10>,
  "reasoning_quality": <0-10>,
  "score": <overall 0-10 score>
}"""

# --- BCS: Brand Consistency Score (Level 3) ---
BCS_SYSTEM = """You are an expert brand consistency evaluator. You will be given:
1. Brand description and style requirements
2. The generated HTML code (screenshot if available)

Evaluate brand consistency across the two product sections:
- Do both product areas use the same brand colors, fonts, and style?
- Is the brand name consistently displayed?
- Does the overall page feel like it belongs to one unified brand?
- Are brand elements (logo, colors, typography) used consistently?

Output a JSON object:
{
  "color_consistency": <0-10>,
  "typography_consistency": <0-10>,
  "brand_identity": <0-10>,
  "overall_unity": <0-10>,
  "score": <overall 0-10 score>
}"""


# ============================================================
# Evaluation Functions
# ============================================================

def evaluate_wif_checklist(html_code, checklist_items):
    """Evaluate each WIF checklist item independently. Returns list of {item, passed}."""
    results = []
    for item in checklist_items:
        user_prompt = WIF_CHECKLIST_USER.format(instruction=item, html_code=html_code[:16000])
        response = request_text(user_prompt, system_prompt=WIF_CHECKLIST_SYSTEM)
        passed = False
        if response:
            response = response.strip().lower()
            passed = "yes" in response
        results.append({"item": item, "passed": passed, "response": response})
        time.sleep(0.5)
    return results


def evaluate_wca(screenshot_path):
    """Evaluate Website Conversion Ability from screenshot."""
    if not os.path.exists(screenshot_path):
        return {"score": 0, "error": "screenshot not found"}
    response = request_multimodal([screenshot_path], WCA_USER, system_prompt=WCA_SYSTEM)
    if response:
        try:
            score = int(re.search(r'\d+', response).group())
            return {"score": max(0, min(10, score)), "raw": response}
        except:
            pass
    return {"score": 0, "raw": response}


def evaluate_wdq(screenshot_path):
    """Evaluate Website Design Quality from screenshot."""
    if not os.path.exists(screenshot_path):
        return {"score": 0, "error": "screenshot not found"}
    response = request_multimodal([screenshot_path], WDQ_USER, system_prompt=WDQ_SYSTEM)
    if response:
        try:
            # Try to parse JSON array
            match = re.search(r'\[[\d,\s]+\]', response)
            if match:
                scores = json.loads(match.group())
                avg = sum(scores) / len(scores)
                return {"score": round(avg, 2), "sub_scores": scores, "raw": response}
        except:
            pass
    return {"score": 0, "raw": response}


def evaluate_vcif(instruction_type, instruction, image_paths):
    """Evaluate Visual Content Instruction Following."""
    if instruction_type not in _vcif_prompts:
        return {"score": 0, "error": f"unknown type: {instruction_type}"}
    
    prompt_template = _vcif_prompts[instruction_type]
    filled_prompt = prompt_template.replace("{global_pattern}", instruction)
    
    response = request_multimodal(image_paths, filled_prompt)
    if response:
        try:
            score = int(re.search(r'\d+', response).group())
            return {"score": max(0, min(5, score)), "raw": response}
        except:
            pass
    return {"score": 0, "raw": response}


def evaluate_ipq(image_paths):
    """Evaluate Image Perceptual Quality."""
    existing = [p for p in image_paths if os.path.exists(p)]
    if not existing:
        return {"score": 0, "error": "no images found"}
    response = request_multimodal(existing[:4], IPQ_SYSTEM)  # limit to 4 images
    if response:
        try:
            score = int(re.search(r'\d+', response).group())
            return {"score": max(0, min(10, score)), "raw": response}
        except:
            pass
    return {"score": 0, "raw": response}


def evaluate_cta(html_code, comparison_requirements):
    """Evaluate Comparison Table Accuracy (Level 3)."""
    req_text = "\n".join([f"- {r}" for r in comparison_requirements])
    user_prompt = f"""Comparison Requirements:
{req_text}

Generated HTML:
{html_code[:16000]}"""
    response = request_text(user_prompt, system_prompt=CTA_SYSTEM)
    if response:
        try:
            # Try to extract JSON
            match = re.search(r'\{[^}]+\}', response, re.DOTALL)
            if match:
                result = json.loads(match.group())
                return {"score": result.get("score", 0), "detail": result, "raw": response}
        except:
            pass
    return {"score": 0, "raw": response}


def evaluate_rlq(html_code, recommendation_rules):
    """Evaluate Recommendation Logic Quality (Level 3)."""
    rules_text = "\n".join([f"- {r}" for r in recommendation_rules])
    user_prompt = f"""Recommendation Rules:
{rules_text}

Generated HTML:
{html_code[:16000]}"""
    response = request_text(user_prompt, system_prompt=RLQ_SYSTEM)
    if response:
        try:
            match = re.search(r'\{[^}]+\}', response, re.DOTALL)
            if match:
                result = json.loads(match.group())
                return {"score": result.get("score", 0), "detail": result, "raw": response}
        except:
            pass
    return {"score": 0, "raw": response}


def evaluate_bcs(html_code, brand_name, brand_description):
    """Evaluate Brand Consistency Score (Level 3)."""
    user_prompt = f"""Brand Name: {brand_name}
Brand Description: {brand_description}

Generated HTML:
{html_code[:16000]}"""
    response = request_text(user_prompt, system_prompt=BCS_SYSTEM)
    if response:
        try:
            match = re.search(r'\{[^}]+\}', response, re.DOTALL)
            if match:
                result = json.loads(match.group())
                return {"score": result.get("score", 0), "detail": result, "raw": response}
        except:
            pass
    return {"score": 0, "raw": response}


# ============================================================
# Main Evaluation Pipeline
# ============================================================

def evaluate_novice(html_code, case_data, screenshot_path=None):
    """Evaluate novice input style - assess agent's decision-making quality"""
    eval_guide = case_data.get("novice_eval_guide", {})
    dimensions = eval_guide.get("eval_dimensions", [])
    
    if not dimensions:
        return {"error": "No eval dimensions defined"}
    
    raw_input = case_data.get("raw_user_input", "")
    brand_name = case_data.get("brand_name", "")
    
    # Build evaluation prompt
    dim_descriptions = "\n".join(
        f"- **{d['name']}**: {d['description']}\n  Scoring: {d['scoring']}"
        for d in dimensions
    )
    
    prompt = f"""You are evaluating an AI agent's ability to handle a NOVICE user input.

## The Novice User's Raw Input (vague, informal, may contain errors)
"{raw_input}"

## Agent's Generated HTML (truncated)
{html_code[:16000]}

## Evaluation Dimensions
{dim_descriptions}

## Task
For each dimension, provide:
1. A score from 0-10
2. A brief justification (1-2 sentences)

Output JSON format:
{{
  "dimension_scores": [
    {{"name": "dimension_name", "score": 8, "justification": "..."}},
    ...
  ],
  "overall_reasoning": "Brief summary of agent's decision-making quality"
}}"""
    
    response = request_text(prompt, system_prompt="You are an expert evaluator for AI agent capabilities.")
    if not response:
        return {"error": "API call failed"}
    
    # Parse response
    try:
        import re
        json_match = re.search(r'\{[\s\S]*\}', response)
        if json_match:
            result = json.loads(json_match.group())
            # Calculate average score
            dim_scores = result.get("dimension_scores", [])
            if dim_scores:
                avg_score = sum(d.get("score", 0) for d in dim_scores) / len(dim_scores)
                result["novice_score"] = round(avg_score, 2)
            return result
    except Exception as e:
        print(f"  [PARSE ERROR] {e}")
    
    return {"raw_response": response, "error": "Failed to parse"}


def evaluate_level3(case_data, project_dir):
    """Run full evaluation for a Level 3 case."""
    index = case_data["index"]
    input_style = case_data.get("input_style", "expert")
    print(f"\n{'='*60}")
    print(f"Evaluating: {index} (Level 3, input_style={input_style})")
    print(f"{'='*60}")
    
    html_path = os.path.join(project_dir, "main.html")
    if not os.path.exists(html_path):
        print(f"  [ERROR] main.html not found: {html_path}")
        return None
    
    with open(html_path, "r", encoding="utf-8") as f:
        html_code = f.read()
    
    assets_dir = os.path.join(project_dir, "assets")
    gen_images = sorted([
        os.path.join(assets_dir, f) for f in os.listdir(assets_dir)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]) if os.path.exists(assets_dir) else []
    
    # Screenshot path (if available)
    screenshot_path = os.path.join(project_dir, "screenshots", "main.png")
    
    results = {
        "index": index,
        "difficulty_level": 3,
        "input_style": input_style,
        "project_dir": project_dir,
        "timestamp": datetime.now().isoformat(),
    }
    
    # === For NOVICE input style: use different evaluation path ===
    if input_style == "novice":
        print("\n--- Novice Evaluation (Agent Decision Quality) ---")
        novice_result = evaluate_novice(html_code, case_data, screenshot_path)
        results["novice_eval"] = novice_result
        if "novice_score" in novice_result:
            results["novice_score"] = novice_result["novice_score"]
            print(f"  Novice Score: {novice_result['novice_score']}/10")
        
        # Still run WCA/WDQ/VCIF/IPQ for visual quality
        print("\n--- WCA ---")
        if os.path.exists(screenshot_path):
            wca_result = evaluate_wca(screenshot_path)
            results["wca"] = wca_result
            print(f"  Score: {wca_result['score']}/10")
        else:
            print("  [SKIP] No screenshot found")
            results["wca"] = {"score": 0, "error": "no screenshot"}
        
        print("\n--- WDQ ---")
        if os.path.exists(screenshot_path):
            wdq_result = evaluate_wdq(screenshot_path)
            results["wdq"] = wdq_result
            print(f"  Score: {wdq_result['score']}/10")
        else:
            print("  [SKIP] No screenshot found")
            results["wdq"] = {"score": 0, "error": "no screenshot"}
        
        print("\n--- VCIF ---")
        vcif_results = {}
        for prod_key in ["product_A", "product_B"]:
            prod = case_data.get(prod_key, {})
            vcis = prod.get("visual_content_instructions", [])
            prod_images = [p for p in gen_images if prod_key.lower() in os.path.basename(p).lower()]
            
            for vci in vcis:
                vci_type = vci.get("type", "model")
                vci_instr = vci.get("instruction", "")
                if vci_type in _vcif_prompts:
                    src_idx = prod.get("source_index", 0)
                    src_img = os.path.join(project_dir, "source_images", f"{src_idx}.jpg")
                    eval_images = [src_img] + prod_images if os.path.exists(src_img) else prod_images
                    
                    key = f"{prod_key}_{vci_type}"
                    vcif_result = evaluate_vcif(vci_type, vci_instr, eval_images)
                    vcif_results[key] = vcif_result
                    print(f"  {key}: {vcif_result['score']}/5")
                    time.sleep(0.5)
        
        results["vcif"] = vcif_results
        if vcif_results:
            avg_vcif = sum(v["score"] for v in vcif_results.values()) / len(vcif_results)
            results["vcif_avg"] = round(avg_vcif, 2)
            results["vcif_score"] = round(avg_vcif * 2, 2)
            print(f"  Average: {avg_vcif:.2f}/5 = {results['vcif_score']}/10")
        
        print("\n--- IPQ ---")
        if gen_images:
            ipq_result = evaluate_ipq(gen_images)
            results["ipq"] = ipq_result
            print(f"  Score: {ipq_result['score']}/10")
        else:
            results["ipq"] = {"score": 0, "error": "no images"}
        
        # Compute final score for novice
        scores = {}
        if "novice_score" in results:
            scores["novice"] = results["novice_score"]
        if results.get("wca", {}).get("score") is not None:
            scores["wca"] = results["wca"]["score"]
        if results.get("wdq", {}).get("score") is not None:
            scores["wdq"] = results["wdq"]["score"]
        if "vcif_score" in results:
            scores["vcif"] = results["vcif_score"]
        if results.get("ipq", {}).get("score") is not None:
            scores["ipq"] = results["ipq"]["score"]
        
        if scores:
            # Weights for novice: novice=2, wca=1, wdq=1, vcif=1.5, ipq=1
            weights = {"novice": 2, "wca": 1, "wdq": 1, "vcif": 1.5, "ipq": 1}
            total_weight = sum(weights.get(k, 1) for k in scores)
            weighted_sum = sum(scores[k] * weights.get(k, 1) for k in scores)
            final_score = weighted_sum / total_weight if total_weight > 0 else 0
            results["final_score"] = round(final_score, 2)
            results["sub_scores"] = scores
        else:
            results["final_score"] = 0
        
        print(f"\n=== Final Score: {results['final_score']}/10 ===")
        return results
    
    # === EXPERT input style: standard evaluation ===
    print("\n--- WIF Checklist ---")
    checklist = case_data.get("wif_checklist", [])
    if checklist:
        wif_results = evaluate_wif_checklist(html_code, checklist)
        passed_count = sum(1 for r in wif_results if r["passed"])
        wif_score = passed_count / len(checklist) * 10 if checklist else 0
        results["wif_checklist"] = wif_results
        results["wif_score"] = round(wif_score, 2)
        print(f"  Passed: {passed_count}/{len(checklist)} = {wif_score:.1f}/10")
    
    # 2. WCA (needs screenshot)
    print("\n--- WCA ---")
    if os.path.exists(screenshot_path):
        wca_result = evaluate_wca(screenshot_path)
        results["wca"] = wca_result
        print(f"  Score: {wca_result['score']}/10")
    else:
        print("  [SKIP] No screenshot found")
        results["wca"] = {"score": 0, "error": "no screenshot"}
    
    # 3. WDQ (needs screenshot)
    print("\n--- WDQ ---")
    if os.path.exists(screenshot_path):
        wdq_result = evaluate_wdq(screenshot_path)
        results["wdq"] = wdq_result
        print(f"  Score: {wdq_result['score']}/10")
    else:
        print("  [SKIP] No screenshot found")
        results["wdq"] = {"score": 0, "error": "no screenshot"}
    
    # 4. VCIF (per product, per instruction type)
    print("\n--- VCIF ---")
    vcif_results = {}
    for prod_key in ["product_A", "product_B"]:
        prod = case_data.get(prod_key, {})
        vcis = prod.get("visual_content_instructions", [])
        prod_images = [p for p in gen_images if prod_key.lower().replace("product_", "product_") in os.path.basename(p).lower()]
        
        for vci in vcis:
            vci_type = vci.get("type", "model")
            vci_instr = vci.get("instruction", "")
            if vci_type in _vcif_prompts:
                # Use source image + generated images
                src_idx = prod.get("source_index", 0)
                src_img = os.path.join(project_dir, "source_images", f"{src_idx}.jpg")
                eval_images = [src_img] + prod_images if os.path.exists(src_img) else prod_images
                
                key = f"{prod_key}_{vci_type}"
                vcif_result = evaluate_vcif(vci_type, vci_instr, eval_images)
                vcif_results[key] = vcif_result
                print(f"  {key}: {vcif_result['score']}/5")
                time.sleep(0.5)
    
    results["vcif"] = vcif_results
    if vcif_results:
        avg_vcif = sum(v["score"] for v in vcif_results.values()) / len(vcif_results)
        results["vcif_avg"] = round(avg_vcif, 2)
        # Scale to 0-10
        results["vcif_score"] = round(avg_vcif * 2, 2)
        print(f"  Average: {avg_vcif:.2f}/5 = {results['vcif_score']}/10")
    
    # 5. IPQ
    print("\n--- IPQ ---")
    if gen_images:
        ipq_result = evaluate_ipq(gen_images)
        results["ipq"] = ipq_result
        print(f"  Score: {ipq_result['score']}/10")
    else:
        results["ipq"] = {"score": 0, "error": "no images"}
    
    # 6. CTA (Level 3 only)
    print("\n--- CTA (Comparison Table Accuracy) ---")
    comp_reqs = case_data.get("comparison_requirements", [])
    if comp_reqs:
        cta_result = evaluate_cta(html_code, comp_reqs)
        results["cta"] = cta_result
        print(f"  Score: {cta_result['score']}/10")
    
    # 7. RLQ (Level 3 only)
    print("\n--- RLQ (Recommendation Logic Quality) ---")
    rec_rules = case_data.get("recommendation_rules", [])
    if rec_rules:
        rlq_result = evaluate_rlq(html_code, rec_rules)
        results["rlq"] = rlq_result
        print(f"  Score: {rlq_result['score']}/10")
    
    # 8. BCS (Level 3 only)
    print("\n--- BCS (Brand Consistency Score) ---")
    brand_name = case_data.get("brand_name", "")
    brand_desc = case_data.get("brand_description", "")
    if brand_name:
        bcs_result = evaluate_bcs(html_code, brand_name, brand_desc)
        results["bcs"] = bcs_result
        print(f"  Score: {bcs_result['score']}/10")
    
    # Compute final score (weighted average)
    scores = {}
    if "wif_score" in results:
        scores["wif"] = results["wif_score"]
    if results.get("wca", {}).get("score") is not None:
        scores["wca"] = results["wca"]["score"]
    if results.get("wdq", {}).get("score") is not None:
        scores["wdq"] = results["wdq"]["score"]
    if "vcif_score" in results:
        scores["vcif"] = results["vcif_score"]
    if results.get("ipq", {}).get("score") is not None:
        scores["ipq"] = results["ipq"]["score"]
    if "cta" in results:
        scores["cta"] = results["cta"]["score"]
    if "rlq" in results:
        scores["rlq"] = results["rlq"]["score"]
    if "bcs" in results:
        scores["bcs"] = results["bcs"]["score"]
    
    if scores:
        # Weights: WIF=1.5, WCA=1, WDQ=1, VCIF=1.5, IPQ=1, CTA=1.5, RLQ=1.5, BCS=1
        weights = {"wif": 1.5, "wca": 1, "wdq": 1, "vcif": 1.5, "ipq": 1, "cta": 1.5, "rlq": 1.5, "bcs": 1}
        total_weight = sum(weights.get(k, 1) for k in scores)
        weighted_sum = sum(scores[k] * weights.get(k, 1) for k in scores)
        final_score = weighted_sum / total_weight if total_weight > 0 else 0
        results["final_score"] = round(final_score, 2)
        results["sub_scores"] = scores
    else:
        results["final_score"] = 0
    
    print(f"\n=== Final Score: {results['final_score']}/10 ===")
    return results


def main():
    global _EVAL_BACKEND, _EVAL_MODEL
    parser = argparse.ArgumentParser(description="Paired benchmark evaluation")
    parser.add_argument("--benchmark_path", type=str, required=True, help="Path to paired_benchmark_test.json")
    parser.add_argument("--inference_dir", type=str, required=True, help="Directory containing generated outputs")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory for evaluation results")
    parser.add_argument("--level", type=int, choices=[1, 2, 3], default=3, help="Difficulty level to evaluate")
    parser.add_argument("--eval_backend", type=str, choices=["evamux", "routify"], default="evamux",
                        help="Evaluation backend (default: evamux/qwen3.7-plus)")
    parser.add_argument("--eval_model", type=str, default=None,
                        help="Override evaluation model (default: backend default)")
    args = parser.parse_args()
    
    # Set global eval config
    _EVAL_BACKEND = args.eval_backend
    _EVAL_MODEL = args.eval_model
    
    with open(args.benchmark_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Filter cases by level
    cases = [c for c in dataset if c.get("difficulty_level", 1) == args.level]
    
    eval_model_display = _EVAL_MODEL or EVAL_BACKENDS[_EVAL_BACKEND]["default_model"]
    print(f"=== Paired Benchmark Evaluation ===")
    print(f"Level: {args.level}")
    print(f"Eval backend: {_EVAL_BACKEND} (model: {eval_model_display})")
    print(f"Cases: {len(cases)}")
    print(f"Inference dir: {args.inference_dir}")
    print(f"Output dir: {args.output_dir}")
    
    all_results = []
    for case_data in cases:
        index = case_data["index"]
        project_dir = os.path.join(args.inference_dir, index)
        
        if not os.path.exists(os.path.join(project_dir, "main.html")):
            print(f"\n[SKIP] {index}: main.html not found")
            continue
        
        if args.level == 3:
            result = evaluate_level3(case_data, project_dir)
        else:
            # TODO: Level 1/2 evaluation
            print(f"\n[TODO] Level {args.level} evaluation not yet implemented")
            continue
        
        if result:
            all_results.append(result)
    
    # Save results
    model_tag = eval_model_display.replace("/", "_").replace(".", "_")
    output_path = os.path.join(args.output_dir, f"eval_result_level{args.level}_{model_tag}.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    
    # Summary
    if all_results:
        avg_final = sum(r["final_score"] for r in all_results) / len(all_results)
        print(f"\n{'='*60}")
        print(f"=== Evaluation Summary (Level {args.level}) ===")
        print(f"{'='*60}")
        print(f"Total evaluated: {len(all_results)}")
        print(f"Average final score: {avg_final:.2f}/10")
        
        # Per-metric averages
        metric_sums = {}
        metric_counts = {}
        for r in all_results:
            for k, v in r.get("sub_scores", {}).items():
                metric_sums[k] = metric_sums.get(k, 0) + v
                metric_counts[k] = metric_counts.get(k, 0) + 1
        
        print(f"\nPer-metric averages:")
        for k in sorted(metric_sums.keys()):
            avg = metric_sums[k] / metric_counts[k]
            print(f"  {k}: {avg:.2f}/10")
        
        print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
