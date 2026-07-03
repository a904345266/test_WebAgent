"""
基模自查反思提示词模块（v1 版本）

提供反思阶段使用的 6 组提示词模板，供 run_v1_reflection.py 导入：

  V1_HTML_CHECK_SYSTEM / V1_HTML_CHECK_PROMPT
    HTML 自查：基模对照 design brief 逐条检查 HTML 是否满足指令要求，输出 issues 列表

  V1_HTML_FIX_SYSTEM / V1_HTML_FIX_PROMPT
    HTML 修复：根据自查发现的 issues，基模修复 HTML 代码（仅修改问题部分，保留已正确的内容）

  V1_IMAGE_CHECK_SYSTEM / V1_IMAGE_CHECK_PROMPT
    图片四维自查：基模对 4 张生成图进行 VCI一致性 / 源图匹配 / 指令遵循 / 画质 四个维度的检查，
    输出每张图的 PASS/FAIL 判定及修复建议

设计原则：
  - Plan 驱动：对照 design brief（final_user_instruction）自查，不接触评估分数
  - 零指标泄露：提示词中不包含任何评估指标名称或评分标准
  - 最小修改：HTML 修复仅改动问题部分，不重写已正确的内容
"""

# ============================================================
# HTML 修复 Prompt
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
