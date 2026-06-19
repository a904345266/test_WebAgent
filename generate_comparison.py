#!/usr/bin/env python3
"""
双商品对比页面生成脚本 (Level 3)
支持难度分层: Level 1/2/3
"""

import os
import sys
import json
import shutil
import base64
import requests
import time
import traceback
from pathlib import Path

# Add project root to path
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


# ─────────────────────────────────────────────
# 文本生成 (调用 qwen3.7-plus)
# ─────────────────────────────────────────────
def request_text(user_prompt, system_prompt, model="qwen3.7-plus", max_retries=3, timeout=180):
    """Request text generation from LLM"""
    base_url = os.environ.get("OPENAI_BASE_URL", "")
    api_key = os.environ.get("OPENAI_API_KEY", "")
    
    url = f"{base_url}/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    
    for attempt in range(max_retries):
        try:
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "temperature": 0.7,
                "max_tokens": 8192,
            }
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            resp.raise_for_status()
            result = resp.json()
            content = result["choices"][0]["message"]["content"]
            return content, True
        except Exception as e:
            print(f"  [TEXT FAIL] Attempt {attempt+1}: {e}")
            if attempt < max_retries - 1:
                time.sleep(5)
    return "Text generation failed", False


# ─────────────────────────────────────────────
# 环境配置
# ─────────────────────────────────────────────
def load_env():
    """Load environment variables from setup_env.sh"""
    env_file = os.path.join(REPO_ROOT, "setup_env.sh")
    if os.path.exists(env_file):
        with open(env_file) as f:
            for line in f:
                line = line.strip()
                if line.startswith("export ") and "=" in line:
                    kv = line[7:]  # remove "export "
                    key, val = kv.split("=", 1)
                    val = val.strip('"').strip("'")
                    os.environ[key.strip()] = val


# ─────────────────────────────────────────────
# 图像生成 (raw HTTP, 与 run_gpts.py 一致)
# ─────────────────────────────────────────────
def generate_image(prompt, save_path, size="1024x1024"):
    """Generate image using gpt-image-2 via raw HTTP"""
    image_base_url = os.environ.get("OPENAI_IMAGE_BASE_URL", "")
    image_api_key = os.environ.get("OPENAI_IMAGE_API_KEY", "")
    image_model = os.environ.get("OPENAI_IMAGE_MODEL", "gpt-image-2")

    url = f"{image_base_url}/images/generations"
    headers = {
        "Authorization": f"Bearer {image_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": image_model,
        "prompt": prompt,
        "size": size,
        "n": 1,
        "response_format": "b64_json",
    }

    for attempt in range(3):
        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=120)
            resp.raise_for_status()
            result = resp.json()
            b64_data = result["data"][0]["b64_json"]
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            with open(save_path, "wb") as f:
                f.write(base64.b64decode(b64_data))
            print(f"  [OK] Generated: {os.path.basename(save_path)}")
            return True
        except Exception as e:
            print(f"  [FAIL] Attempt {attempt+1}: {e}")
            if attempt < 2:
                time.sleep(5)
    print(f"  [FAIL] Could not generate: {os.path.basename(save_path)}")
    return False


# ─────────────────────────────────────────────
# Planner (使用 qwen3.7-plus)
# ─────────────────────────────────────────────
PLANNER_SYSTEM_PROMPT = """You are an expert web page planner. Given a user request, you must output a valid JSON object with the following structure:

{
  "image_generation": [
    {
      "prompt": "detailed image generation prompt",
      "save_path": "assets/filename.png",
      "size": "1024x1024"
    }
  ],
  "code_generation": [
    {
      "prompt": "detailed HTML generation prompt that references all image paths"
    }
  ]
}

Rules:
- Each image_generation entry must have a unique save_path under "assets/"
- The code_generation prompt must reference all image save_paths
- The code_generation prompt must include ALL user requirements
- Output ONLY the JSON, no markdown fences, no extra text
"""


def run_planner(user_prompt, model="qwen3.7-plus"):
    """Run planner to get generation plan"""
    
    output, success = request_text(
        user_prompt=user_prompt,
        system_prompt=PLANNER_SYSTEM_PROMPT,
        model=model,
        max_retries=3,
        timeout=180,
    )
    
    if not success:
        print(f"[ERROR] Planner failed: {output}")
        return None
    
    # Strip markdown fences
    output = output.strip()
    if output.startswith("```"):
        output = output.replace("```json", "", 1).replace("```", "", 1).strip()
    if output.endswith("```"):
        output = output[:-3].strip()
    
    try:
        plan = json.loads(output)
        return plan
    except json.JSONDecodeError as e:
        print(f"[ERROR] Failed to parse planner output: {e}")
        print(f"Output: {output[:500]}")
        return None


# ─────────────────────────────────────────────
# HTML 生成 (使用 qwen3.7-plus)
# ─────────────────────────────────────────────
HTML_SYSTEM_PROMPT = """You are an expert HTML developer. Given a detailed prompt, generate a complete, single-file HTML page. 
Output ONLY the HTML code, no explanations, no markdown fences.
The HTML must be valid, self-contained, and reference images using relative paths (e.g., "assets/image.png").
"""


def generate_html(prompt, save_path, model="qwen3.7-plus"):
    """Generate HTML page"""
    
    output, success = request_text(
        user_prompt=prompt,
        system_prompt=HTML_SYSTEM_PROMPT,
        model=model,
        max_retries=3,
        timeout=180,
    )
    
    if not success:
        print(f"[ERROR] HTML generation failed: {output}")
        return False
    
    # Strip markdown fences
    output = output.strip()
    if output.startswith("```"):
        output = output.replace("```html", "", 1).replace("```html\n", "", 1).replace("```", "", 1).strip()
    if output.endswith("```"):
        output = output[:-3].strip()
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        f.write(output)
    print(f"[OK] HTML saved: {save_path}")
    return True


# ─────────────────────────────────────────────
# Level 3: 双商品对比页面生成
# ─────────────────────────────────────────────
def build_novice_level3_prompt(case_data, project_dir):
    """Build prompt for novice input style - raw, vague user input that needs inference"""
    
    raw_input = case_data.get("raw_user_input", "")
    brand = case_data.get("brand_name", "")
    prod_a = case_data["product_A"]
    prod_b = case_data["product_B"]
    
    # Extract what we can from the novice input
    vci_a_parts = []
    for vci in prod_a.get("visual_content_instructions", []):
        vci_a_parts.append(f"[{vci['type']}] {vci['instruction']}")
    vci_a = "; ".join(vci_a_parts) if vci_a_parts else "(none specified)"
    
    vci_b_parts = []
    for vci in prod_b.get("visual_content_instructions", []):
        vci_b_parts.append(f"[{vci['type']}] {vci['instruction']}")
    vci_b = "; ".join(vci_b_parts) if vci_b_parts else "(none specified)"
    
    # Price might be missing currency symbol
    price_a = prod_a.get("price", "")
    price_b = prod_b.get("price", "")
    if price_a and not price_a.startswith("¥") and not price_a.startswith("$"):
        price_a = f"¥{price_a}"
    if price_b and not price_b.startswith("¥") and not price_b.startswith("$"):
        price_b = f"¥{price_b}"
    
    # Product names might be null for novice
    prod_a_name = prod_a.get("product_name") or "(商家没给名字，你根据产品特点起一个)"
    prod_b_name = prod_b.get("product_name") or "(商家没给名字，你根据产品特点起一个)"
    
    # Key features might be null
    prod_a_features = prod_a.get("key_features")
    prod_b_features = prod_b.get("key_features")
    features_a_text = ', '.join(prod_a_features) if prod_a_features else "(商家没给，你根据产品类型自行编写合理的卖点)"
    features_b_text = ', '.join(prod_b_features) if prod_b_features else "(商家没给，你根据产品类型自行编写合理的卖点)"
    
    prompt = f"""You are a professional e-commerce web designer. A merchant who is NOT familiar with e-commerce has given you the following raw, informal request:

## Merchant's Raw Request (verbatim, may contain typos and vague language)
"{raw_input}"

## What We Know
- Brand name: {brand}
- Brand description: (not provided - you need to infer a suitable brand style)

## Product A (limited info from merchant)
- Source image: source_images/{prod_a['source_index']}.jpg
- Price: {price_a}
- Product name: {prod_a_name}
- Key features: {features_a_text}
- Visual instructions (vague): {vci_a}

## Product B (limited info from merchant)
- Source image: source_images/{prod_b['source_index']}.jpg
- Price: {price_b}
- Product name: {prod_b_name}
- Key features: {features_b_text}
- Visual instructions (vague): {vci_b}

## Your Task
As a professional, you need to:
1. **Infer brand style**: Choose appropriate colors, fonts, and overall aesthetic for a premium kitchenware brand. The merchant said "要大气" (impressive/grand).
2. **Complete missing info**: Create professional product names, key features, and comparison dimensions that the merchant didn't specify.
3. **Design comparison table**: Choose relevant comparison dimensions (e.g., price, material, weight, heat resistance, lifespan) based on the product types.
4. **Interpret recommendation logic**: The merchant said "不会做饭的就买便宜的 老手就买贵的" - translate this into clear, helpful recommendation conditions.
5. **Refine visual instructions**: Expand vague instructions like "厨房的感觉" into specific, detailed image generation prompts.
6. **Fix errors**: Add currency symbols to prices, ensure consistency.

## Requirements
1. Generate exactly 4 images (2 for Product A, 2 for Product B)
2. The page must include 6 <img> tags total: 2 source images + 4 generated images
3. The page must have a comparison table with at least 4 dimensions
4. The page must have a recommendation section
5. Both product areas must maintain unified brand style
6. The layout is up to you
7. Every <img> tag must have a detailed alt attribute

Plan the image generation and HTML code generation tasks."""
    
    return prompt


def build_level3_prompt(case_data, project_dir):
    """Build the planner prompt for Level 3 comparison page"""
    
    input_style = case_data.get("input_style", "expert")
    
    if input_style == "novice":
        return build_novice_level3_prompt(case_data, project_dir)
    
    brand = case_data["brand_name"]
    brand_desc = case_data["brand_description"]
    prod_a = case_data["product_A"]
    prod_b = case_data["product_B"]
    
    # Build VCI descriptions for each product
    vci_a_parts = []
    for vci in prod_a["visual_content_instructions"]:
        vci_a_parts.append(f"[{vci['type']}] {vci['instruction']}")
    vci_a = "; ".join(vci_a_parts)
    
    vci_b_parts = []
    for vci in prod_b["visual_content_instructions"]:
        vci_b_parts.append(f"[{vci['type']}] {vci['instruction']}")
    vci_b = "; ".join(vci_b_parts)
    
    # Build comparison requirements
    comparison_text = "\n".join(f"- {req}" for req in case_data["comparison_requirements"])
    
    # Build recommendation rules
    rec_text = "\n".join(
        f"- {r['condition']} → Recommend Product {r['recommend']}: {r['reason']}"
        for r in case_data["recommendation_rules"]
    )
    
    prompt = f"""You are building a product comparison webpage for the brand "{brand}".

## Brand Information
{brand_desc}

## Product A: {prod_a['product_name']}
- Source image: source_images/{prod_a['source_index']}.jpg
- Price: {prod_a['price']}
- Key features: {', '.join(prod_a['key_features'])}
- Visual content instructions: {vci_a}
- Additional info: {'; '.join(prod_a['user_instructions'])}

## Product B: {prod_b['product_name']}
- Source image: source_images/{prod_b['source_index']}.jpg
- Price: {prod_b['price']}
- Key features: {', '.join(prod_b['key_features'])}
- Visual content instructions: {vci_b}
- Additional info: {'; '.join(prod_b['user_instructions'])}

## Comparison Requirements
{comparison_text}

## Recommendation Rules
{rec_text}

## Requirements
1. Generate exactly 4 images (2 for Product A, 2 for Product B) following the visual content instructions
2. The page must include 6 <img> tags total: 2 source images + 4 generated images
3. The page must have a comparison table
4. The page must have a recommendation section based on user conditions
5. Both product areas must maintain unified brand style (colors, fonts, navigation)
6. The layout is up to you - design it freely
7. Every <img> tag must have a detailed alt attribute

Plan the image generation and HTML code generation tasks."""
    
    return prompt


def find_source_image(source_image_path, source_index=None):
    """Find source image in multiple possible locations"""
    # List of possible base directories
    search_dirs = [
        os.path.join(REPO_ROOT, "..", "ProductWebGen-main"),
        os.path.join(REPO_ROOT, "outputs", "pwg_15"),
    ]
    
    # If we have a source index, also check pwg_15/{index}/source_images/
    if source_index is not None:
        search_dirs.append(os.path.join(REPO_ROOT, "outputs", "pwg_15", f"{source_index:03d}"))
        search_dirs.append(os.path.join(REPO_ROOT, "outputs", "pwg_15", str(source_index)))
    
    fname = os.path.basename(source_image_path)
    
    for base_dir in search_dirs:
        # Try full path
        full_path = os.path.join(base_dir, source_image_path)
        if os.path.exists(full_path):
            return full_path
        # Try just filename in source_images subdir
        src_subdir = os.path.join(base_dir, "source_images")
        if os.path.exists(os.path.join(src_subdir, fname)):
            return os.path.join(src_subdir, fname)
    
    return None


def generate_level3(case_data, save_dir):
    """Generate Level 3 comparison page"""
    project_dir = os.path.join(save_dir, case_data["index"])
    os.makedirs(project_dir, exist_ok=True)
    os.makedirs(os.path.join(project_dir, "assets"), exist_ok=True)
    
    prod_a = case_data["product_A"]
    prod_b = case_data["product_B"]
    
    # Copy source images
    src_a = find_source_image(prod_a["source_image"], prod_a.get("source_index"))
    src_b = find_source_image(prod_b["source_image"], prod_b.get("source_index"))
    
    src_dir = os.path.join(project_dir, "source_images")
    os.makedirs(src_dir, exist_ok=True)
    
    if src_a and os.path.exists(src_a):
        shutil.copy2(src_a, os.path.join(src_dir, f"{prod_a['source_index']}.jpg"))
        print(f"[OK] Copied source image A: {src_a}")
    else:
        print(f"[WARN] Source image A not found: {prod_a['source_image']}")
    
    if src_b and os.path.exists(src_b):
        shutil.copy2(src_b, os.path.join(src_dir, f"{prod_b['source_index']}.jpg"))
        print(f"[OK] Copied source image B: {src_b}")
    else:
        print(f"[WARN] Source image B not found: {prod_b['source_image']}")
    
    # Step 1: Run planner
    print("\n=== Step 1: Planning ===")
    planner_prompt = build_level3_prompt(case_data, project_dir)
    plan = run_planner(planner_prompt)
    
    if plan is None:
        # Fallback: create a manual plan
        print("[FALLBACK] Creating manual plan...")
        plan = create_manual_plan(case_data, project_dir)
    
    # Save planner output
    with open(os.path.join(project_dir, "planner_output.json"), "w") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)
    
    # Step 2: Generate images
    print("\n=== Step 2: Image Generation ===")
    img_tasks = plan.get("image_generation", [])
    img_results = {}
    for task in img_tasks:
        prompt = task["prompt"]
        save_path = os.path.join(project_dir, task["save_path"])
        size = task.get("size", "1024x1024")
        success = generate_image(prompt, save_path, size)
        img_results[task["save_path"]] = success
    
    # Step 3: Generate HTML
    print("\n=== Step 3: HTML Generation ===")
    code_tasks = plan.get("code_generation", [])
    if code_tasks:
        html_prompt = code_tasks[0]["prompt"]
    else:
        html_prompt = build_fallback_html_prompt(case_data, img_results)
    
    html_path = os.path.join(project_dir, "main.html")
    generate_html(html_prompt, html_path)
    
    # Save run summary
    summary = {
        "index": case_data["index"],
        "difficulty_level": 3,
        "project_dir": project_dir,
        "images_generated": {k: v for k, v in img_results.items()},
        "html_generated": os.path.exists(html_path),
    }
    with open(os.path.join(project_dir, "run_summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    print(f"\n[DONE] Level 3 output: {project_dir}")
    return project_dir


def create_manual_plan(case_data, project_dir):
    """Create a manual generation plan when planner fails"""
    prod_a = case_data["product_A"]
    prod_b = case_data["product_B"]
    
    # Build image prompts from VCI instructions
    vci_a = " ".join(v["instruction"] for v in prod_a["visual_content_instructions"])
    vci_b = " ".join(v["instruction"] for v in prod_b["visual_content_instructions"])
    
    plan = {
        "image_generation": [
            {
                "prompt": f"Product photography of {prod_a['product_name']}. {vci_a}. High quality, professional product photo.",
                "save_path": "assets/prod_a_1.png",
                "size": "1024x1024"
            },
            {
                "prompt": f"Product photography of {prod_a['product_name']} from a different angle. {vci_a}. High quality, professional product photo.",
                "save_path": "assets/prod_a_2.png",
                "size": "1024x1024"
            },
            {
                "prompt": f"Product photography of {prod_b['product_name']}. {vci_b}. High quality, professional product photo.",
                "save_path": "assets/prod_b_1.png",
                "size": "1024x1024"
            },
            {
                "prompt": f"Product photography of {prod_b['product_name']} from a different angle. {vci_b}. High quality, professional product photo.",
                "save_path": "assets/prod_b_2.png",
                "size": "1024x1024"
            },
        ],
        "code_generation": [
            {
                "prompt": build_fallback_html_prompt(case_data, {
                    "assets/prod_a_1.png": True,
                    "assets/prod_a_2.png": True,
                    "assets/prod_b_1.png": True,
                    "assets/prod_b_2.png": True,
                })
            }
        ]
    }
    return plan


def build_fallback_html_prompt(case_data, img_results):
    """Build HTML generation prompt"""
    brand = case_data["brand_name"]
    brand_desc = case_data["brand_description"]
    prod_a = case_data["product_A"]
    prod_b = case_data["product_B"]
    
    comparison_text = "\n".join(f"  - {req}" for req in case_data["comparison_requirements"])
    rec_text = "\n".join(
        f"  - {r['condition']} → Recommend Product {r['recommend']}: {r['reason']}"
        for r in case_data["recommendation_rules"]
    )
    
    generated_images = [k for k, v in img_results.items() if v]
    
    prompt = f"""Generate a complete, single-file HTML page for a product comparison webpage.

## Brand: {brand}
{brand_desc}

## Product A: {prod_a['product_name']}
- Source image: source_images/{prod_a['source_index']}.jpg
- Price: {prod_a['price']}
- Features: {', '.join(prod_a['key_features'])}
- Generated images: {', '.join(generated_images[:2])}

## Product B: {prod_b['product_name']}
- Source image: source_images/{prod_b['source_index']}.jpg
- Price: {prod_b['price']}
- Features: {', '.join(prod_b['key_features'])}
- Generated images: {', '.join(generated_images[2:4])}

## Page Requirements
1. The page MUST contain exactly 6 <img> tags:
   - source_images/{prod_a['source_index']}.jpg (Product A source)
   - source_images/{prod_b['source_index']}.jpg (Product B source)
   - {chr(10).join(f'   - {p}' for p in generated_images)}
2. Every <img> tag MUST have a detailed alt attribute
3. Include a comparison table with: price, material, weight, heat resistance, lifespan
4. Include a recommendation section:
{rec_text}
5. Both product areas must maintain unified brand style
6. The layout is freely designed - be creative!

## Design Specs
- Color palette: white, black, sage green
- Heading font: Playfair Display (Google Fonts)
- Body font: Montserrat (Google Fonts)
- Brand name '{brand}' prominently in header
- Navigation: Home, Shop All, Compare, Contact, Cart

Output only the complete HTML code."""
    
    return prompt


# ─────────────────────────────────────────────
# Level 1 & 2: 单商品页面生成 (复用现有流程)
# ─────────────────────────────────────────────
def generate_level1_or_2(case_data, save_dir):
    """Generate Level 1 or Level 2 single product page"""
    project_dir = os.path.join(save_dir, case_data["index"])
    os.makedirs(project_dir, exist_ok=True)
    os.makedirs(os.path.join(project_dir, "assets"), exist_ok=True)
    
    # Copy source image
    src = find_source_image(case_data["source_image"])
    src_dir = os.path.join(project_dir, "source_images")
    os.makedirs(src_dir, exist_ok=True)
    
    if src and os.path.exists(src):
        # Extract filename from path like "source_images/122.jpg"
        src_fname = os.path.basename(case_data["source_image"])
        shutil.copy2(src, os.path.join(src_dir, src_fname))
        print(f"[OK] Copied source image: {src}")
    
    # Use the final_user_instruction as prompt
    prompt = case_data["final_user_instruction"]
    
    # Add source image reference
    src_fname = os.path.basename(case_data["source_image"])
    full_prompt = f"[Source product image: source_images/{src_fname}]\n\n{prompt}"
    
    # Step 1: Plan
    print(f"\n=== Step 1: Planning (Level {case_data['difficulty_level']}) ===")
    plan = run_planner(full_prompt)
    
    if plan is None:
        print("[FALLBACK] Creating manual plan...")
        plan = {
            "image_generation": [
                {"prompt": f"Product photography of the product. High quality.", "save_path": f"assets/showcase_{i+1}.png", "size": "1024x1024"}
                for i in range(4)
            ],
            "code_generation": [{"prompt": full_prompt}]
        }
    
    with open(os.path.join(project_dir, "planner_output.json"), "w") as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)
    
    # Step 2: Generate images
    print("\n=== Step 2: Image Generation ===")
    img_results = {}
    for task in plan.get("image_generation", []):
        save_path = os.path.join(project_dir, task["save_path"])
        success = generate_image(task["prompt"], save_path, task.get("size", "1024x1024"))
        img_results[task["save_path"]] = success
    
    # Step 3: Generate HTML
    print("\n=== Step 3: HTML Generation ===")
    code_tasks = plan.get("code_generation", [])
    html_prompt = code_tasks[0]["prompt"] if code_tasks else full_prompt
    
    html_path = os.path.join(project_dir, "main.html")
    generate_html(html_prompt, html_path)
    
    # Save summary
    summary = {
        "index": case_data["index"],
        "difficulty_level": case_data["difficulty_level"],
        "project_dir": project_dir,
        "images_generated": img_results,
        "html_generated": os.path.exists(html_path),
    }
    with open(os.path.join(project_dir, "run_summary.json"), "w") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    
    print(f"\n[DONE] Level {case_data['difficulty_level']} output: {project_dir}")
    return project_dir


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate comparison/single product pages")
    parser.add_argument("--data", default="datasets/paired_benchmark_test.json", help="Benchmark data file")
    parser.add_argument("--save-dir", default="outputs/pwg_paired_test", help="Output directory")
    parser.add_argument("--level", type=int, default=None, help="Run only specific level (1/2/3)")
    parser.add_argument("--index", type=str, default=None, help="Run only specific case by index")
    args = parser.parse_args()
    
    load_env()
    
    with open(args.data, "r") as f:
        cases = json.load(f)
    
    # Filter cases
    if args.level is not None:
        cases = [c for c in cases if c["difficulty_level"] == args.level]
    if args.index is not None:
        cases = [c for c in cases if c["index"] == args.index]
    
    print(f"[INFO] Running {len(cases)} case(s)")
    
    for case in cases:
        level = case["difficulty_level"]
        print(f"\n{'='*60}")
        print(f"Processing: {case['index']} (Level {level})")
        print(f"{'='*60}")
        
        if level == 3:
            generate_level3(case, args.save_dir)
        else:
            generate_level1_or_2(case, args.save_dir)
    
    print(f"\n[ALL DONE] Outputs saved to: {args.save_dir}")


if __name__ == "__main__":
    main()
