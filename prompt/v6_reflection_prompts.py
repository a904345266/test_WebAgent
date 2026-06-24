"""
V6 Reflection Prompts — 用于 v6 反思循环的 prompt

包含:
1. V6_HTML_REFLECTION_SYSTEM / V6_HTML_REFLECTION_USER — HTML 反思（修复 main.html）
2. V6_IMAGE_FEEDBACK_PROMPT — 图片反馈生成（驱动 gpt-image-2 重新生成）
"""

# ============================================================
# HTML Reflection Prompts
# ============================================================

V6_HTML_REFLECTION_SYSTEM = """You are an expert HTML refactoring agent. Fix specific issues in a generated product webpage.

Rules:
1. Fix ONLY the listed issues — do not redesign sections that are working correctly.
2. Preserve all image references (path: assets/xxx.png, source_images/xxx.jpg). Do NOT change any src attributes unless the issue explicitly says an image path is wrong.
3. The page MUST contain exactly five <img> tags: one source product image + four showcase images. If the current HTML has more or fewer <img> tags, fix this first before addressing other issues.
4. For precise visual instructions (exact px values, specific colors like #c0392b, specific padding/radius), implement EXACTLY as specified — no approximations.
5. For design decision issues (design goal not conveyed, conflict not resolved), adjust colors, typography, layout, or interaction effects to better achieve the stated goal.
6. For compound instructions (multiple constraints in one instruction), ensure ALL constraints are satisfied simultaneously.
7. For conditional/responsive instructions, add proper @media rules and conditional rendering logic.
8. Keep all existing content that is not related to the issues unchanged.
9. Output only valid, complete HTML code — no explanations, comments, or markdown formatting. The output should be directly savable as a .html file."""

V6_HTML_REFLECTION_USER = """Here is the original design brief (final user instruction):
{design_brief}

Here is the current generated HTML:
{html_code}

Here is the list of issues to fix:
{issues_list}

Please provide the corrected complete HTML code following the specified rules. Output ONLY the HTML code."""


# ============================================================
# Image Feedback Prompt (for regenerating low-scoring images)
# ============================================================

V6_IMAGE_FEEDBACK_PROMPT = """You are an expert AI image quality reviewer. The generated product images have issues that need fixing.

Visual Content Instruction: {instruction}
Instruction Type: {instruction_type}
Current VCIF Score: {vcif_score}/10
Current IPQ Score: {ipq_score}/10

Evaluation Criteria for this type:
{criteria}

Based on the scores and the instruction, provide structured feedback for regenerating the images. Your feedback must be:
1. Specific: Point out exactly what is wrong or missing
2. Actionable: Describe what needs to change in concrete terms
3. Prioritized: List the most critical issues first

Output your feedback in the following JSON format:
{{
  "overall_issue": "Brief summary of the main problem",
  "specific_feedback": [
    "Actionable instruction 1 for image regeneration",
    "Actionable instruction 2 for image regeneration"
  ],
  "key_requirements": [
    "Critical requirement 1 that MUST be satisfied",
    "Critical requirement 2 that MUST be satisfied"
  ]
}}

Output ONLY the JSON object, nothing else."""

CRITERIA_DESC = {
    "model": "Evaluate: 1) Does each image feature a real-life model showcasing the product? 2) Is the model the EXACT SAME person across all images (consistent hair, skin tone, body type, facial features)?",
    "viewpoint": "Evaluate: 1) Does the image sequence follow the specified viewpoint change (rotation/zoom/pan)? 2) Is the transition smooth, logical, and progressive?",
    "watermark": "Evaluate: 1) Does each image have the specified watermark (position, shape, color, transparency)? 2) Is the watermark absolutely identical across all images?",
    "background": "Evaluate: 1) Does each background match the instruction description? 2) Are key background elements consistent/identical across all images?",
}
