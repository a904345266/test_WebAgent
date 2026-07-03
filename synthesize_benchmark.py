"""
Benchmark 指令合成脚本

将原始 benchmark 数据（少量指令）合成为 14 类型全覆盖的增强版本。
通过 LLM API 自动生成缺失指令类型，同时执行信息掩蔽和句式多样性检查。

流程:
  Step 1: 分析已有指令 → 识别已覆盖类型 + 缺失类型
  Step 2: LLM API 生成缺失类型指令 (含信息掩蔽 + 句式多样性约束)
  Step 3: 信息掩蔽后处理扫描 (检测泄漏的产品类别词)
  Step 4: 句式多样性检查 (同类型指令前10词不重复)
  Step 5: 合并指令 + 重建 final_user_instruction

用法:
  # dry-run: 只分析缺失类型，不调用 LLM
  python synthesize_benchmark.py \
    --input ProductWebGen-main/ProductWebGen_benchmark_15_v2.json \
    --output ProductWebGen-main/ProductWebGen_benchmark_15_v8.json \
    --dry-run

  # 正式合成: 调用 routify qwen3.7-plus
  python synthesize_benchmark.py \
    --input ProductWebGen-main/ProductWebGen_benchmark_15_v2.json \
    --output ProductWebGen-main/ProductWebGen_benchmark_15_v8.json \
    --api_url https://routify.alibaba-inc.com/protocol/openai/v1/chat/completions \
    --api_key sk-9eba1adb38fa4cb1af5dca05f58f8472 \
    --model qwen3.7-plus \
    --workers 4 \
    --auto-fix

  # 正式合成: 调用 evamux claude
  python synthesize_benchmark.py \
    --input ProductWebGen-main/ProductWebGen_benchmark_15_v2.json \
    --output ProductWebGen-main/ProductWebGen_benchmark_15_v8.json \
    --api_url https://evamux.alibaba-inc.com/v1/chat/completions \
    --api_key sk-iNa43u9LYkFUXCkMib0kNA \
    --model claude-opus-4-7 \
    --workers 2
"""

import json
import os
import re
import argparse
import copy
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.request import Request, urlopen
from urllib.error import URLError, HTTPError

# ============================================================
# 14 种指令类型定义
# ============================================================

INSTRUCTION_TYPES = {
    "PRODUCT_INFO":   {"sub_items": ["image", "description", "price", "showcase"],
                       "description": "产品信息展示（图片、描述、价格、主展示区）"},
    "DESIGN_STYLING": {"sub_items": ["color", "font", "theme"],
                       "description": "设计样式（配色方案、字体选择、视觉主题）"},
    "HEADER":         {"sub_items": ["header"],
                       "description": "页面头部导航区域（logo、导航链接、搜索栏）"},
    "FOOTER":         {"sub_items": ["footer"],
                       "description": "页面底部信息区域（品牌链接、订阅、版权）"},
    "REVIEW":         {"sub_items": ["rating", "star", "testimonial"],
                       "description": "用户评价（评分、星级、买家证言）"},
    "QUOTED_TEXT":    {"sub_items": ["brand_name", "tagline", "copyright"],
                       "description": "引用文本（品牌名、标语、版权声明）"},
    "LAYOUT":         {"sub_items": ["grid", "column", "responsive"],
                       "description": "布局结构（网格布局、分栏、响应式断点）"},
    "FEATURE_SPEC":   {"sub_items": ["key_feature", "spec_table", "alt_text"],
                       "description": "商品特性与规格（卖点图标、规格表、alt文本）"},
    "CONTENT_TEXT":   {"sub_items": ["promo_text", "product_name"],
                       "description": "内容文本（促销文案、产品全称、滚动字幕）"},
    "TITLE_HEADING":  {"sub_items": ["page_title", "section_heading"],
                       "description": "标题（浏览器页面标题、区域标题、SEO标题）"},
    "ANIMATION":      {"sub_items": ["hover_effect", "scroll_button"],
                       "description": "动画/交互效果（悬停效果、滚动动画、过渡）"},
    "BUTTON_CTA":     {"sub_items": ["buy_button", "subscribe_button"],
                       "description": "按钮与行动号召（购买按钮、订阅按钮、心愿单）"},
    "NAVIGATION":     {"sub_items": ["menu_items", "breadcrumb"],
                       "description": "导航链接（菜单项、面包屑、mega-menu）"},
    "ECHARTS_CHART":  {"sub_items": ["chart"],
                       "description": "ECharts 图表（bar/line/radar/pie/gauge/funnel/heatmap/area等）"},
}

ALL_TYPE_NAMES = list(INSTRUCTION_TYPES.keys())

# ============================================================
# 产品类别词黑名单（信息掩蔽）
# ============================================================

PRODUCT_CATEGORY_BLACKLIST = [
    # 服饰穿戴
    "t-shirt", "tee", "shirt", "blouse", "dress", "skirt", "pants", "jeans",
    "jacket", "coat", "sweater", "hoodie", "shorts", "socks", "hat", "cap",
    "shoes", "sneakers", "boots", "sandals", "bag", "handbag", "backpack",
    "trousers", "leggings", "blazer", "cardigan", "vest",
    # 生活家居
    "cup", "mug", "glass", "bowl", "plate", "pot", "pan", "wok",
    "sofa", "couch", "chair", "table", "desk", "lamp", "shelf",
    "pillow", "blanket", "curtain", "rug", "carpet",
    # 电子产品
    "speaker", "headphone", "earphone", "earbuds", "phone", "smartphone",
    "tablet", "laptop", "camera", "monitor", "keyboard", "mouse",
    "smartwatch", "charger", "cable", "router",
    # 其他
    "pen holder", "safety pin", "dice", "candle", "vase",
    "cashmere pants", "tai chi pants", "dance dress", "tablet case",
    "carved ball", "biscuit", "cookie",
]

# 自动替换建议（仅在 --auto-fix 模式下使用）
AUTO_REPLACEMENTS = {
    "t-shirt": "Essential piece",
    "tee": "Essential",
    "shirt": "piece",
    "dress": "piece",
    "pants": "piece",
    "jeans": "piece",
    "jacket": "piece",
    "blazer": "piece",
    "speaker": "device",
    "headphone": "device",
    "sofa": "piece",
    "couch": "piece",
    "cup": "piece",
    "mug": "piece",
    "wok": "piece",
    "pen holder": "piece",
    "tablet case": "protective piece",
    "safety pin": "fastener piece",
    "dice": "gaming piece",
    "carved ball": "spherical piece",
    "tablet": "device",
    "camera": "device",
}


# ============================================================
# 类型分类器
# ============================================================

def classify_instruction(text: str) -> set[str]:
    """基于关键词匹配，将一条指令分类到一个或多个类型。"""
    t = text.lower()
    matched = set()

    rules = [
        ("PRODUCT_INFO",   ["product image", "image gallery", "showcase", "display", "gallery",
                             "model is featured", "photo-realistic", "product overview"]),
        ("DESIGN_STYLING", ["color palette", "palette", "font", "color of", "aesthetic",
                             "theme", "typography", "color block"]),
        ("HEADER",         ["header", "top bar"]),
        ("FOOTER",         ["footer"]),
        ("REVIEW",         ["review", "rating", "star", "testimonial", "buyer", "endorsement",
                             "aggregate rating"]),
        ("QUOTED_TEXT",    ["brand name", "tagline", "copyright", "quoted", "embroidered",
                             "engraved", "printed on", "woven"]),
        ("LAYOUT",         ["grid", "column", "responsive", "layout", "asymmetric",
                             "stacked", "dual-column", "viewport", "mobile", "below 768px"]),
        ("FEATURE_SPEC",   ["feature", "spec", "alt text", "alt attribute", "material:",
                             "weight:", "care guide", "specification"]),
        ("CONTENT_TEXT",   ["promo", "countdown", "sale", "discount", "marquee", "scrolling",
                             "limited-edition", "limited edition", "promotional", "banner text",
                             "banner reads", "announcement banner"]),
        ("TITLE_HEADING",  ["page title", "section heading", "browser tab", "seo-optimized",
                             "page title", "heading \""]),
        ("ANIMATION",      ["hover", "scroll", "animation", "transition", "fade", "cross-fade",
                             "lazy-loading", "float", "lift"]),
        ("BUTTON_CTA",     ["button", "add to cart", "buy now", "subscribe", "cta", "wishlist",
                             "heart-shaped"]),
        ("NAVIGATION",     ["menu", "breadcrumb", "mega-menu", "navigation link", "nav link",
                             "dropdown"]),
        ("ECHARTS_CHART",  ["echarts", "e-chart", "bar chart", "line chart", "radar chart",
                             "pie chart", "gauge chart", "funnel chart", "heatmap", "area chart",
                             "stacked bar", "horizontal bar"]),
    ]

    for type_name, keywords in rules:
        if any(kw in t for kw in keywords):
            matched.add(type_name)

    return matched


def analyze_sample(item: dict) -> tuple[set[str], set[str], dict[str, list[str]]]:
    """分析一个样本，返回 (已覆盖类型, 缺失类型, {类型: [指令文本]})"""
    instructions = item.get("user_instructions", [])
    covered = set()
    type_map: dict[str, list[str]] = {t: [] for t in ALL_TYPE_NAMES}

    for inst in instructions:
        types = classify_instruction(inst)
        for t in types:
            covered.add(t)
            type_map[t].append(inst)

    missing = set(ALL_TYPE_NAMES) - covered
    return covered, missing, type_map


# ============================================================
# LLM API 调用
# ============================================================

def call_llm(api_url: str, api_key: str, model: str, system_prompt: str,
             user_prompt: str, max_tokens: int = 4096, temperature: float = 0.7,
             max_retries: int = 5) -> str:
    """调用 OpenAI 兼容 API，返回文本响应。"""
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    data = json.dumps(payload).encode("utf-8")

    for attempt in range(max_retries):
        try:
            req = Request(api_url, data=data, headers=headers, method="POST")
            with urlopen(req, timeout=120) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                return result["choices"][0]["message"]["content"]
        except Exception as e:
            if attempt < max_retries - 1:
                wait = 10 * (attempt + 1)  # 10s, 20s, 30s, 40s, 50s
                print(f"    [RETRY] {type(e).__name__}: {e}, waiting {wait}s...")
                time.sleep(wait)
            else:
                raise RuntimeError(f"LLM API failed after {max_retries} retries: {e}") from e


# ============================================================
# LLM 生成 Prompt
# ============================================================

SYSTEM_PROMPT = """You are a benchmark instruction generator for e-commerce product webpage evaluation.

Your task: Given a product sample's existing HTML instructions, generate NEW instructions for the MISSING instruction types.

Rules:
1. Each instruction must be 1-3 sentences, highly specific with concrete values (colors as hex codes, sizes in px, font names, timing values)
2. Use the sample's brand name, color palette, font choices, and product context from existing instructions to maintain consistency
3. INFORMATION MASKING: Keep brand names, product names, specs, materials, colors, but NEVER directly state the product category (e.g., don't say "shirt", "dress", "speaker", "cup", "sofa"). Use neutral terms like "product", "item", "piece", or the brand's product name instead
4. NO video/audio players. No media playback features. Use static displays (galleries, infographics, spec panels) instead
5. Each instruction's first 10 words must be completely different from all other instructions' first 10 words — vary sentence structure aggressively
6. Include specific CSS values, pixel sizes, hex colors, font names, transition durations where applicable
7. Make instructions realistic — they should read like genuine product page requirements, not templated filler

Output ONLY a valid JSON array, no markdown fences, no extra text:
[{"type": "TYPE_NAME", "instruction": "..."}, ...]"""


def build_generation_prompt(item: dict, covered_types: set[str],
                            missing_types: set[str],
                            existing_openings: list[str]) -> str:
    """为单个样本构建 LLM 生成 prompt。"""
    instructions = item.get("user_instructions", [])
    index = item.get("index", "?")

    # 提取品牌和配色上下文
    all_text = " ".join(instructions)
    brand_match = re.search(r'"([A-Z][A-Z\s&]+?)"', all_text)
    brand = brand_match.group(1) if brand_match else "Unknown Brand"

    # 已有指令开头（用于多样性约束）
    openings_text = "\n".join(f"  - {op}" for op in existing_openings)

    # 已有指令
    existing_text = "\n".join(f"  [{i+1}] {inst[:150]}" for i, inst in enumerate(instructions))

    # 缺失类型及描述
    missing_text = "\n".join(
        f"  - {t}: {INSTRUCTION_TYPES[t]['description']} (sub_items: {', '.join(INSTRUCTION_TYPES[t]['sub_items'])})"
        for t in sorted(missing_types)
    )

    return f"""Sample index: {index}
Brand context: {brand}

=== Existing instructions ({len(instructions)} items) ===
{existing_text}

=== Already covered types ===
{', '.join(sorted(covered_types))}

=== Existing instruction openings (for diversity — your new instructions must NOT start like these) ===
{openings_text}

=== MISSING types to generate ({len(missing_types)} types) ===
{missing_text}

Generate exactly {len(missing_types)} new instructions, one per missing type.
Each instruction should be specific to THIS product sample — use its brand name, colors, fonts, and context.
Remember: NO product category words. NO video/audio players. Varied sentence openings.
Output JSON array only."""


def parse_llm_response(response: str) -> list[dict]:
    """解析 LLM 返回的 JSON 数组。"""
    # 清理 markdown fences
    text = response.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    try:
        result = json.loads(text)
        if isinstance(result, list):
            return result
    except json.JSONDecodeError:
        # 尝试提取 JSON 数组
        match = re.search(r'\[.*\]', text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass

    print(f"    [ERROR] Failed to parse LLM response as JSON")
    print(f"    Raw response (first 500 chars): {text[:500]}")
    return []


# ============================================================
# 信息掩蔽
# ============================================================

def scan_information_masking(instructions: list[str], sample_index: int) -> list[dict]:
    """扫描所有指令中的产品类别词泄漏，返回发现的问题列表。"""
    issues = []
    for i, inst in enumerate(instructions):
        t_lower = inst.lower()
        for word in PRODUCT_CATEGORY_BLACKLIST:
            # 使用 word boundary 匹配
            pattern = r'\b' + re.escape(word) + r'\b'
            matches = list(re.finditer(pattern, t_lower, re.IGNORECASE))
            for m in matches:
                # 提取上下文
                start = max(0, m.start() - 20)
                end = min(len(inst), m.end() + 20)
                context = inst[start:end]
                issues.append({
                    "sample_index": sample_index,
                    "instruction_index": i,
                    "word": word,
                    "context": f"...{context}...",
                    "suggestion": AUTO_REPLACEMENTS.get(word, "piece"),
                })
    return issues


def auto_fix_masking(instructions: list[str], issues: list[dict]) -> list[str]:
    """自动修复信息掩蔽问题。"""
    fixed = list(instructions)
    for issue in issues:
        idx = issue["instruction_index"]
        word = issue["word"]
        replacement = issue["suggestion"]
        # 大小写感知替换
        pattern = r'\b' + re.escape(word) + r'\b'
        def case_aware_replace(m):
            original = m.group()
            if original[0].isupper():
                return replacement[0].upper() + replacement[1:]
            return replacement
        fixed[idx] = re.sub(pattern, case_aware_replace, fixed[idx], flags=re.IGNORECASE)
    return fixed


# ============================================================
# 句式多样性检查
# ============================================================

def check_diversity(all_instructions_by_type: dict[str, list[str]]) -> list[str]:
    """检查同类型指令跨样本的前10词多样性，返回警告列表。"""
    warnings = []
    for type_name, instructions in all_instructions_by_type.items():
        if len(instructions) < 2:
            continue
        openings = []
        for inst in instructions:
            words = inst.split()[:10]
            openings.append(" ".join(words).lower())

        seen = {}
        for i, op in enumerate(openings):
            if op in seen:
                warnings.append(
                    f"[DIVERSITY] {type_name}: opening #{i} duplicates #{seen[op]}: \"{op[:50]}...\""
                )
            else:
                seen[op] = i

    return warnings


# ============================================================
# final_user_instruction 重建
# ============================================================

def build_final_user_instruction(item: dict) -> str:
    """重建 final_user_instruction，格式与 v7 一致。"""
    vci = item.get("visual_content_instruction", "")
    base = (
        f"You are provided a product image. Generate a complete, single-file HTML page "
        f"that showcases the product. The page MUST contain exactly five <img> tags in total: "
        f"one for the source product image and four for additional product showcase images. "
        f"{vci} No other <img> tags are permitted on the page. Use the provided image as the "
        f"page's source product image. Every <img> tag MUST include an exceptionally clear, "
        f"detailed, and descriptive `alt` attribute. The `alt` text must comprehensively describe "
        f"the image content, including the product's appearance, texture, color, angle, and any "
        f"relevant context or surrounding elements. You may include elements such as a product "
        f"title and price, a detailed product description, features, selectors (color/size), "
        f"CTAs (Add to cart / Buy now), a review section, or any other sections you find useful "
        f"to make an effective product page."
    )

    parts = [base]
    for inst in item.get("user_instructions", []):
        parts.append(inst)
    parts.append("Output only the complete HTML code (no extra explanation or comments outside the HTML).")

    return " ".join(parts)


# ============================================================
# 单样本合成
# ============================================================

def synthesize_sample(item: dict, args) -> dict:
    """合成单个样本。"""
    index = item.get("index", "?")
    result = copy.deepcopy(item)

    # Step 1: 分析已有指令
    covered, missing, type_map = analyze_sample(item)
    print(f"  [{index}] Covered: {len(covered)}/{len(ALL_TYPE_NAMES)} types, "
          f"Missing: {len(missing)} types: {sorted(missing)}")

    if not missing:
        print(f"  [{index}] All 14 types covered, no generation needed")
        return result

    if args.dry_run:
        return result

    # 收集已有指令的前10词（用于多样性约束）
    existing_openings = [inst.split()[:10] for inst in item.get("user_instructions", [])]
    existing_openings_str = [" ".join(w) for w in existing_openings]

    # Step 2: LLM 生成缺失指令
    prompt = build_generation_prompt(item, covered, missing, existing_openings_str)
    print(f"  [{index}] Calling LLM ({args.model}) for {len(missing)} instructions...")

    try:
        response = call_llm(
            api_url=args.api_url,
            api_key=args.api_key,
            model=args.model,
            system_prompt=SYSTEM_PROMPT,
            user_prompt=prompt,
            max_tokens=4096,
            temperature=0.8,
        )
    except RuntimeError as e:
        print(f"  [{index}] [ERROR] LLM call failed: {e}")
        return result

    new_instructions = parse_llm_response(response)
    if not new_instructions:
        print(f"  [{index}] [ERROR] No valid instructions generated")
        return result

    print(f"  [{index}] Generated {len(new_instructions)} instructions")

    # 验证生成结果
    generated_types = set()
    for gen in new_instructions:
        gen_type = gen.get("type", "")
        gen_text = gen.get("instruction", "")
        if gen_type not in missing:
            print(f"  [{index}] [WARN] Generated type '{gen_type}' not in missing set")
        if not gen_text:
            print(f"  [{index}] [WARN] Empty instruction for type '{gen_type}'")
            continue
        generated_types.add(gen_type)

    # 检查是否覆盖了所有缺失类型
    still_missing = missing - generated_types
    if still_missing:
        print(f"  [{index}] [WARN] Still missing types after generation: {sorted(still_missing)}")

    # Step 3: 合并指令
    existing_instructions = result.get("user_instructions", [])
    for gen in new_instructions:
        gen_text = gen.get("instruction", "").strip()
        if gen_text:
            existing_instructions.append(gen_text)

    result["user_instructions"] = existing_instructions

    # 信息掩蔽扫描 + 自动修复
    all_issues = scan_information_masking(result["user_instructions"], index)
    if all_issues:
        print(f"  [{index}] [MASKING] Found {len(all_issues)} category word leak(s):")
        for issue in all_issues:
            print(f"    #{issue['instruction_index']}: \"{issue['word']}\" → {issue['context']}")
        if args.auto_fix:
            result["user_instructions"] = auto_fix_masking(
                result["user_instructions"], all_issues
            )
            print(f"  [{index}] [MASKING] Auto-fixed {len(all_issues)} leak(s)")
    else:
        print(f"  [{index}] [MASKING] Clean — no category words detected")

    # Step 5: 重建 final_user_instruction
    result["final_user_instruction"] = build_final_user_instruction(result)

    return result


# ============================================================
# 主流程
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Benchmark 指令合成脚本")
    parser.add_argument("--input", required=True, help="输入 benchmark JSON 文件路径")
    parser.add_argument("--output", required=True, help="输出合成 JSON 文件路径")
    parser.add_argument("--api_url", default="", help="LLM API URL (OpenAI 兼容格式)")
    parser.add_argument("--api_key", default="", help="LLM API Key")
    parser.add_argument("--model", default="qwen3.7-plus", help="模型名称")
    parser.add_argument("--workers", type=int, default=1, help="并行 worker 数")
    parser.add_argument("--dry-run", action="store_true",
                        help="只分析缺失类型，不调用 LLM")
    parser.add_argument("--auto-fix", action="store_true",
                        help="自动修复信息掩蔽泄漏")
    parser.add_argument("--start_index", type=int, default=None, help="起始样本 index")
    parser.add_argument("--end_index", type=int, default=None, help="结束样本 index (不含)")
    args = parser.parse_args()

    if not args.dry_run and (not args.api_url or not args.api_key):
        parser.error("--api_url and --api_key are required when not using --dry-run")

    # 加载输入数据
    print(f"Loading: {args.input}")
    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"  Loaded {len(data)} samples")

    # 过滤样本范围
    if args.start_index is not None or args.end_index is not None:
        start = args.start_index or 0
        end = args.end_index or float("inf")
        data = [item for item in data if start <= item.get("index", 0) < end]
        print(f"  Filtered to {len(data)} samples (index {start}-{end})")

    # 合成
    print(f"\n{'='*60}")
    if args.dry_run:
        print(f"  DRY RUN MODE — analyzing only, no LLM calls")
    else:
        print(f"  SYNTHESIS MODE — model={args.model}, workers={args.workers}")
    print(f"{'='*60}\n")

    results = []
    if args.dry_run or args.workers <= 1:
        # 串行处理
        for i, item in enumerate(data):
            result = synthesize_sample(item, args)
            results.append(result)
            # 串行时加间隔避免限流
            if not args.dry_run and i < len(data) - 1:
                time.sleep(3)
    else:
        # 并行处理
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(synthesize_sample, item, args): item
                       for item in data}
            for future in as_completed(futures):
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    item = futures[future]
                    print(f"  [{item.get('index', '?')}] [ERROR] {e}")
                    results.append(item)

    # 按 index 排序
    results.sort(key=lambda x: x.get("index", 0))

    # 全局句式多样性检查
    print(f"\n{'='*60}")
    print(f"  GLOBAL DIVERSITY CHECK")
    print(f"{'='*60}")
    all_by_type: dict[str, list[str]] = {t: [] for t in ALL_TYPE_NAMES}
    for item in results:
        for inst in item.get("user_instructions", []):
            for t in classify_instruction(inst):
                all_by_type[t].append(inst)

    diversity_warnings = check_diversity(all_by_type)
    if diversity_warnings:
        print(f"  Found {len(diversity_warnings)} diversity issue(s):")
        for w in diversity_warnings[:10]:  # 最多显示 10 条
            print(f"    {w}")
        if len(diversity_warnings) > 10:
            print(f"    ... and {len(diversity_warnings) - 10} more")
    else:
        print(f"  All clear — no duplicate sentence openings found")

    # 全局覆盖统计
    print(f"\n{'='*60}")
    print(f"  COVERAGE SUMMARY")
    print(f"{'='*60}")
    for item in results:
        covered, missing, _ = analyze_sample(item)
        status = "OK" if not missing else f"MISSING {len(missing)}"
        idx = item.get("index", "?")
        n = len(item.get("user_instructions", []))
        print(f"  [{idx:3d}] {n:2d} instructions, {len(covered):2d}/14 types [{status}]")

    # 写入输出
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nOutput written: {args.output} ({len(results)} samples)")


if __name__ == "__main__":
    main()
