"""
v1 评估驱动反思 Prompt

设计原则（与原框架一致）：
- 评估器输出 issues + 分数 → extract_issues 提取 issues（去掉分数和指标名）→ 传给反思模型
- 反思模型只看到具体问题描述，不知道指标名称（WCA/WDQ 等）和分数
- HTML 反思：基于评估器发现的问题修复 HTML
- 图片反思：基于评估器发现的问题重新生成图片
"""

# ============================================================
# HTML 修复 Prompt（纯文字，基于评估器输出的 issues）
# ============================================================

V1_HTML_FIX_SYSTEM = """You are a senior front-end developer. Fix the identified issues in the HTML code.

Critical rules:
- Fix ONLY the listed issues. Do not change anything that already works.
- Keep ALL <img> tags and their src paths UNCHANGED. The page must still have exactly the same number of <img> tags.
- Keep the source product image path (e.g., source_images/10.jpg) and asset paths (e.g., assets/showcase_black.png) exactly as they are.
- Output ONLY the complete fixed HTML code. No explanations, no markdown fences.
- Do NOT mention any scores, metrics, or evaluation criteria."""

V1_HTML_FIX_PROMPT = """Design Brief:
{design_brief}

Current HTML Code:
{html_code}

Issues Found:
{issues_list}

Fix all the above issues while keeping everything else unchanged. Output the complete fixed HTML code."""


# ============================================================
# 图片修复 Prompt（用于 regenerate_image 的 feedback 构建）
# ============================================================

V1_IMAGE_FIX_SYSTEM = """You are an expert product image regeneration assistant. Based on the issues found, provide actionable feedback for regenerating product showcase images."""

V1_IMAGE_FIX_PROMPT = """Visual Content Instruction:
{vci_instruction}

Image Issues Found:
{issues_list}

Based on the issues above, provide concise, actionable feedback for regenerating the product showcase images."""
"""
v1 Plan 驱动反思 Prompt（零指标泄露）

设计原则：
- HTML 反思：对照 final_user_instruction（design brief）逐条自查，不涉及任何评估指标
- 图片反思：对照 visual_content_instruction + 源产品图自查，不涉及任何评估指标
- 反思模型只看到 plan（执行词）和生成结果，看不到 WCA/WDQ/WIF/VCIF/IPQ 分数或评分标准
"""

# ============================================================
# HTML 检查 Prompt（纯文字，对照 design brief 自查）
# ============================================================

V1_HTML_CHECK_SYSTEM = """You are a senior front-end code reviewer. Your task is to compare generated HTML code against a design brief and identify any mismatches.

Rules:
- Check EACH requirement in the design brief against the HTML code.
- For each requirement, judge: PASS / PARTIAL / FAIL
- PARTIAL: describe what is incomplete or incorrect
- FAIL: describe what is missing entirely
- ONLY output PARTIAL and FAIL items. Skip PASS items.
- If all requirements are met, output exactly: ALL_PASS
- Do NOT mention any scores, metrics, or evaluation criteria. Focus solely on the design brief requirements."""

V1_HTML_CHECK_PROMPT = """Design Brief:
{final_user_instruction}

Generated HTML Code:
{html_code}

Task: Compare each requirement in the design brief against the HTML code. For each requirement that is PARTIAL or FAIL, output a line in this format:
[PARTIAL/FAIL] <requirement description>: <what is wrong or missing>

If all requirements are fully implemented, output: ALL_PASS"""


# ============================================================
# HTML 修复 Prompt（纯文字，基于检查结果修复）
# ============================================================

V1_HTML_FIX_SYSTEM = """You are a senior front-end developer. Fix the identified issues in the HTML code.

Critical rules:
- Fix ONLY the listed issues. Do not change anything that already works.
- Keep ALL <img> tags and their src paths UNCHANGED. The page must still have exactly 5 <img> tags.
- Keep the source product image path (e.g., source_images/10.jpg) and asset paths (e.g., assets/showcase_black.png) exactly as they are.
- Output ONLY the complete fixed HTML code. No explanations, no markdown fences.
- Do NOT mention any scores, metrics, or evaluation criteria."""

V1_HTML_FIX_PROMPT = """Design Brief:
{design_brief}

Current HTML Code:
{html_code}

Issues Found:
{issues_list}

Fix all the above issues while keeping everything else unchanged. Output the complete fixed HTML code."""


# ============================================================
# 图片检查 Prompt（多模态：文字 + 5 张图片）
# ============================================================

V1_IMAGE_CHECK_SYSTEM = """You are an expert visual content reviewer for product showcase images. Your task is to compare AI-generated product images against a visual content instruction and the source product photo, and to assess their perceptual quality.

Rules:
- The FIRST image is the source product photo (reference).
- The remaining images are AI-generated showcase images that need to be checked.
- Check if the generated images follow the visual content instruction.
- Also assess the perceptual quality of each generated image (sharpness, lighting, composition, visual appeal, professionalism).
- Identify specific, actionable issues for both instruction compliance and quality.
- Do NOT mention any scores, metrics, or evaluation criteria."""

V1_IMAGE_CHECK_PROMPT = """Visual Content Instruction:
{vci_instruction}

The first image is the source product photo. The remaining {num_images} images are AI-generated showcase images.

Task: Check if the {num_images} generated images follow the visual content instruction above. Compare them with the source product photo and with each other.

For EACH generated image, evaluate:
1. Consistency with other generated images (model/background/viewpoint/watermark/lighting - whichever applies)
2. Match with the source product photo
3. Whether the specific requirements in the instruction are followed
4. Image perceptual quality: Is the image sharp, well-lit, well-composed, and visually professional? Flag issues like blur, poor lighting, artifacts, unnatural distortion, or low visual appeal.

A generated image should be marked FAIL if it fails ANY of the above 4 checks, including poor perceptual quality.

Output your findings as a JSON object with per-image status:
{{
  "images": [
    {{"index": 1, "status": "PASS", "issues": [], "suggestions": []}},
    {{"index": 2, "status": "FAIL", "issues": ["Specific issue 1"], "suggestions": ["Actionable suggestion 1"]}},
    ...
  ]
}}

Rules:
- index starts from 1 for the first generated image (not the source photo)
- status must be "PASS" or "FAIL"
- An image is PASS only if it follows the instruction AND has acceptable perceptual quality
- If an image has quality issues (blur, bad lighting, artifacts, distortion), set status to "FAIL" with specific issues and regeneration suggestions
- If all images pass on both instruction compliance and quality, all entries should have status "PASS"

Output ONLY the JSON object, nothing else."""
