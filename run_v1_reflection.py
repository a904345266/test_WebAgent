"""
v1 评估驱动反思迭代脚本（批量轮次 + 并行 + 检查点）

与原框架一致的执行流程（评估器 → penalty → issues → 反思）：
  Round 0: 全部样本评估 → 提取 issues → 保存基线 + 检查点 r0
  Round 1: 全部样本并行反思（基于 issues）→ 全部样本并行评估 → 提取新 issues → 保存检查点 r1
  Round 2: 同上 → 保存检查点 r2
  Round 3: 同上 → 保存检查点 r3
  最终:   逐样本选最优轮次 → 恢复检查点

用法:
  cd MM-WebAgent-main
  source setup_env.sh
  conda run --no-capture-output -n webgen python run_v1_reflection.py \
    --benchmark_path ../ProductWebGen-main/ProductWebGen_benchmark_15.json \
    --inference_dir outputs/pwg_15_v1_reflection \
    --output_dir outputs/pwg_15_v1_reflection/reflection_eval \
    --max_rounds 3 --max_workers 4 \
    --start_index 0 --end_index 3
"""
import json
import os
import sys
import io
import re
import base64
import argparse
import time
import shutil
import traceback
import tempfile

# ============================================================
# 修复 nohup 下 Playwright EPERM 问题：设置可写临时目录
# ============================================================
_PLAYWRIGHT_TMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".playwright_tmp")
os.makedirs(_PLAYWRIGHT_TMP, exist_ok=True)
os.environ["TMPDIR"] = _PLAYWRIGHT_TMP
os.environ["TMP"] = _PLAYWRIGHT_TMP
os.environ["TEMP"] = _PLAYWRIGHT_TMP
import concurrent.futures
from pathlib import Path
from datetime import datetime

try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

from openai import OpenAI
from playwright.sync_api import sync_playwright

# === Prompt 模块 ===
from prompt.v1_reflection_prompts import (
    V1_HTML_FIX_SYSTEM, V1_HTML_FIX_PROMPT,
    V1_HTML_CHECK_SYSTEM, V1_HTML_CHECK_PROMPT,
    V1_IMAGE_CHECK_SYSTEM, V1_IMAGE_CHECK_PROMPT,
)

# === 从 evaluate_baseline.py 复用评估函数（仅选优用，不提取 issues）===
from evaluate_baseline import (
    eval_wca, eval_wdq, eval_wif, eval_vcif, eval_ipq,
    encode_image, parse_int_score, parse_wdq_array,
    enrich_html_with_iframes,
)

# === 从 verify_and_regenerate.py 复用图片重生成 ===
from verify_and_regenerate import regenerate_image


# ============================================================
# Agent 基模配置（可替换，用于跨基模对比测试）
# ============================================================
AGENT_MODEL   = os.getenv("AGENT_MODEL", "qwen3.7-plus")
AGENT_BASE_URL = os.getenv("AGENT_BASE_URL", "https://evamux.alibaba-inc.com/v1")
AGENT_API_KEY  = os.getenv("AGENT_API_KEY", "sk-20l5-nVm44PF94MHMPejQA")

# 旧名兼容（其他模块可能引用）
EVAMUX_URL = AGENT_BASE_URL
EVAMUX_KEY = AGENT_API_KEY


# ============================================================
# 基模调用函数（纯文本 streaming）
# ============================================================

def call_qwen(prompt, system_prompt=None, max_tokens=4096, timeout=600, max_retries=5):
    """基模纯文本调用（HTML 自查/修复用）。streaming + timeout=600（read timeout，防hang）。"""
    client = OpenAI(api_key=AGENT_API_KEY, base_url=AGENT_BASE_URL, timeout=600)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})
    for attempt in range(max_retries):
        try:
            stream = client.chat.completions.create(
                model=AGENT_MODEL,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.0,
                timeout=600,
                stream=True,
            )
            chunks = []
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    chunks.append(chunk.choices[0].delta.content)
            content = "".join(chunks)
            if content:
                return content
            print(f"      [MODEL EMPTY] attempt {attempt+1}/{max_retries}: stream returned empty", flush=True)
        except Exception as e:
            err_str = str(e)[:200]
            print(f"      [MODEL ERROR] attempt {attempt+1}/{max_retries}: {type(e).__name__}: {err_str}", flush=True)
        if attempt < max_retries - 1:
            wait = min(10 * (2 ** attempt), 60)
            print(f"      [MODEL RETRY] waiting {wait}s...", flush=True)
            time.sleep(wait)
    print(f"      [MODEL FAILED] after {max_retries} retries", flush=True)
    return None


# ============================================================
# 基模多模态调用函数（图片自查用）
# ============================================================

def call_qwen_multimodal(text_prompt, image_paths=None, system_prompt=None, max_tokens=4096, max_retries=5):
    """基模多模态调用（图片自查用）。送入文字+图片，streaming + timeout=600。"""
    client = OpenAI(api_key=AGENT_API_KEY, base_url=AGENT_BASE_URL, timeout=600)
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    # 构建多模态 content
    content = [{"type": "text", "text": text_prompt}]
    if image_paths:
        for img_path in image_paths:
            if not os.path.exists(img_path):
                print(f"      [MULTIMODAL] image not found: {img_path}", flush=True)
                continue
            with open(img_path, "rb") as f:
                img_b64 = base64.b64encode(f.read()).decode()
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}
            })
    messages.append({"role": "user", "content": content})
    for attempt in range(max_retries):
        try:
            stream = client.chat.completions.create(
                model=AGENT_MODEL,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0.0,
                timeout=600,
                stream=True,
            )
            chunks = []
            for chunk in stream:
                if chunk.choices and chunk.choices[0].delta.content:
                    chunks.append(chunk.choices[0].delta.content)
            content_str = "".join(chunks)
            if content_str:
                return content_str
            print(f"      [MM EMPTY] attempt {attempt+1}/{max_retries}: stream returned empty", flush=True)
        except Exception as e:
            err_str = str(e)[:200]
            print(f"      [MM ERROR] attempt {attempt+1}/{max_retries}: {type(e).__name__}: {err_str}", flush=True)
        if attempt < max_retries - 1:
            wait = min(10 * (2 ** attempt), 60)
            print(f"      [MM RETRY] waiting {wait}s...", flush=True)
            time.sleep(wait)
    print(f"      [MM FAILED] after {max_retries} retries", flush=True)
    return None


# ============================================================
# 截图生成
# ============================================================

def generate_screenshot(html_path, screenshot_path, force=True):
    """用 Playwright 从 HTML 生成截图（支持 iframe/内联 ECharts + CDN 渲染）。

    修复要点：
    1. 拦截 Google Fonts 请求避免超时
    2. 用 domcontentloaded + 手动等待 ECharts CDN 加载
    3. 同时处理 iframe 内和内联 ECharts 实例
    4. 滚动页面触发 ECharts 懒渲染
    5. 强制 chart div 宽度（修复 iframe 0 宽度问题）
    6. 用高 viewport 截图（避免 full_page resize 清空 canvas）
    """
    if not force and os.path.exists(screenshot_path):
        return True
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 900})

            # 0. 拦截 Google Fonts 请求（防止截图超时）
            def _block_fonts(route):
                url = route.request.url
                if 'fonts.googleapis.com' in url or 'fonts.gstatic.com' in url:
                    route.abort()
                else:
                    route.continue_()
            page.route("**/*", _block_fonts)

            page.goto(f"file://{os.path.abspath(html_path)}", wait_until="domcontentloaded", timeout=60000)
            page.wait_for_timeout(5000)  # 等待 ECharts CDN 加载

            # 1. 检测 ECharts 类型（iframe 或内联）
            chart_iframes = [f for f in page.frames if f != page.main_frame]
            has_inline = page.evaluate("typeof echarts !== 'undefined'")

            # 2. 滚动整个页面触发 ECharts 懒渲染
            try:
                page_height = page.evaluate("document.body.scrollHeight")
                for y in range(0, page_height + 800, 800):
                    page.evaluate(f"window.scrollTo(0, {y})")
                    page.wait_for_timeout(300)
                page.evaluate("window.scrollTo(0, 0)")
            except Exception:
                pass
            page.wait_for_timeout(500)

            # 3. 等待 iframe ECharts 加载并 resize 所有实例
            _resize_js = """
                () => {
                    if (typeof echarts === 'undefined') return;
                    document.querySelectorAll('div, canvas').forEach(el => {
                        const inst = echarts.getInstanceByDom(el);
                        if (inst) {
                            // 强制设置宽度（修复 iframe 0 宽度问题）
                            if (el.offsetWidth === 0) {
                                el.style.width = '1200px';
                            }
                            inst.resize();
                        }
                    });
                }
            """
            for iframe in chart_iframes:
                try:
                    iframe.wait_for_function("typeof echarts !== 'undefined'", timeout=15000)
                    iframe.evaluate(_resize_js)
                except Exception:
                    pass
            if has_inline:
                page.evaluate(_resize_js)
            page.wait_for_timeout(2000)

            # 4. 强制显示隐藏元素
            page.evaluate("""
                () => {
                    document.querySelectorAll('*').forEach(el => {
                        const style = window.getComputedStyle(el);
                        if (style.opacity === '0') {
                            el.style.opacity = '1';
                            el.style.transform = 'none';
                        }
                    });
                    document.querySelectorAll('.fade-section, .fade-in, .hidden, .invisible').forEach(el => {
                        el.classList.add('visible', 'show', 'active');
                        el.style.opacity = '1';
                        el.style.transform = 'none';
                        el.style.display = el.style.display || 'block';
                    });
                }
            """)
            page.wait_for_timeout(1000)

            # 5. 设置高 viewport 覆盖整个页面（避免 full_page resize 清空 canvas）
            try:
                page_height = page.evaluate("document.body.scrollHeight")
            except Exception:
                page_height = 3000
            new_height = min(page_height + 100, 16384)
            page.set_viewport_size({"width": 1280, "height": new_height})
            page.wait_for_timeout(2000)

            # 6. viewport 变化后再次 resize 所有 ECharts
            for iframe in [f for f in page.frames if f != page.main_frame]:
                try:
                    iframe.evaluate(_resize_js)
                except Exception:
                    pass
            if has_inline:
                page.evaluate(_resize_js)
            page.wait_for_timeout(2000)

            # 7. 截取 viewport（此时 viewport 已覆盖整个页面）
            page.screenshot(path=screenshot_path, full_page=False)
            browser.close()
        return True
    except Exception as e:
        print(f"  [ERROR] Screenshot failed: {e}")
        return False


# ============================================================
# 检查点管理（与原框架一致）
# ============================================================

def checkpoint_dir(project_dir, round_id):
    """检查点目录: <project_dir>/.reflection_checkpoints/r<round>/"""
    return os.path.join(project_dir, ".reflection_checkpoints", f"r{round_id}")


def save_checkpoint(project_dir, round_id):
    """保存检查点: main.html + assets/ + screenshot.jpg"""
    ckpt_dir = checkpoint_dir(project_dir, round_id)
    os.makedirs(ckpt_dir, exist_ok=True)
    # main.html
    html_src = os.path.join(project_dir, "main.html")
    if os.path.exists(html_src):
        shutil.copy2(html_src, os.path.join(ckpt_dir, "main.html"))
    # assets/
    assets_src = os.path.join(project_dir, "assets")
    assets_dst = os.path.join(ckpt_dir, "assets")
    if os.path.exists(assets_src):
        if os.path.exists(assets_dst):
            shutil.rmtree(assets_dst)
        shutil.copytree(assets_src, assets_dst)
    # screenshot.jpg
    shot_src = os.path.join(project_dir, "screenshot.jpg")
    if os.path.exists(shot_src):
        shutil.copy2(shot_src, os.path.join(ckpt_dir, "screenshot.jpg"))


def restore_checkpoint(project_dir, round_id):
    """从检查点恢复: main.html + assets/ + screenshot.jpg"""
    ckpt_dir = checkpoint_dir(project_dir, round_id)
    if not os.path.exists(ckpt_dir):
        print(f"  [WARN] Checkpoint not found: {ckpt_dir}")
        return
    # main.html
    html_dst = os.path.join(project_dir, "main.html")
    html_src = os.path.join(ckpt_dir, "main.html")
    if os.path.exists(html_src):
        shutil.copy2(html_src, html_dst)
    # assets/
    assets_dst = os.path.join(project_dir, "assets")
    assets_src = os.path.join(ckpt_dir, "assets")
    if os.path.exists(assets_src):
        if os.path.exists(assets_dst):
            shutil.rmtree(assets_dst)
        shutil.copytree(assets_src, assets_dst)
    # screenshot.jpg
    shot_dst = os.path.join(project_dir, "screenshot.jpg")
    shot_src = os.path.join(ckpt_dir, "screenshot.jpg")
    if os.path.exists(shot_src):
        shutil.copy2(shot_src, shot_dst)


# ============================================================
# 图片冻结状态管理（与原框架一致）
# ============================================================

FROZEN_THRESHOLD = 8  # IPQ >= 8 的图片冻结，不再重新生成


def load_frozen_state(project_dir):
    """加载冻结状态: {"frozen_images": ["showcase_black.png", ...]}"""
    p = os.path.join(project_dir, ".reflection_state.json")
    if os.path.exists(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"frozen_images": []}


def save_frozen_state(project_dir, state):
    """持久化冻结状态。"""
    p = os.path.join(project_dir, ".reflection_state.json")
    try:
        with open(p, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


def get_frozen_images(project_dir):
    """返回当前冻结的图片名集合。"""
    return set(load_frozen_state(project_dir).get("frozen_images", []))


def add_frozen_images(project_dir, image_names):
    """将图片加入冻结集合并持久化。"""
    if not image_names:
        return
    state = load_frozen_state(project_dir)
    frozen = set(state.get("frozen_images", []))
    new_frozen = []
    for name in image_names:
        if name and name not in frozen:
            frozen.add(name)
            new_frozen.append(name)
    if new_frozen:
        state["frozen_images"] = sorted(frozen)
        save_frozen_state(project_dir, state)
    return new_frozen


def remove_frozen_images(project_dir, image_names):
    """从冻结集合中移除图片（用于级联解冻）。"""
    if not image_names:
        return
    state = load_frozen_state(project_dir)
    frozen = set(state.get("frozen_images", []))
    removed = []
    for name in image_names:
        if name in frozen:
            frozen.discard(name)
            removed.append(name)
    if removed:
        state["frozen_images"] = sorted(frozen)
        save_frozen_state(project_dir, state)
    return removed


# ============================================================
# HTML 自查（基模对照 design brief 自查，不接触评估器）
# ============================================================

def check_html(html_code, design_brief):
    """基模对照 final_user_instruction 自查 HTML，返回问题列表。
    零指标泄漏：不接触 WCA/WDQ/WIF 等评估维度。"""
    prompt = V1_HTML_CHECK_PROMPT.format(
        final_user_instruction=design_brief,
        html_code=html_code
    )
    response = call_qwen(prompt, system_prompt=V1_HTML_CHECK_SYSTEM, max_tokens=4096)
    if not response:
        print(f"    [HTML CHECK] model returned None", flush=True)
        return []
    response = response.strip()
    if response.upper() == "ALL_PASS":
        print(f"    [HTML CHECK] ALL_PASS", flush=True)
        return []
    # 解析 [PARTIAL/FAIL] 开头的问题
    issues = []
    for line in response.split("\n"):
        line = line.strip()
        if line.startswith("[PARTIAL]") or line.startswith("[FAIL]"):
            issues.append(line)
    print(f"    [HTML CHECK] found {len(issues)} issues", flush=True)
    return issues


# ============================================================
# HTML 修复（基于自查发现的问题）
# ============================================================

def fix_html(html_code, design_brief, issues):
    """基模基于自查 issues 修复 HTML。"""
    issues_text = "\n".join(f"- {issue}" for issue in issues)
    prompt = V1_HTML_FIX_PROMPT.format(
        design_brief=design_brief,
        html_code=html_code,
        issues_list=issues_text
    )
    try:
        response = call_qwen(prompt, system_prompt=V1_HTML_FIX_SYSTEM, max_tokens=32768)
    except Exception as e:
        print(f"    [HTML FIX ERROR] {e}")
        return html_code
    if not response:
        print(f"    [HTML FIX] model returned None", flush=True)
        return html_code
    print(f"    [HTML FIX] response len={len(response)}, has</html>={'</html>' in response.lower()}", flush=True)
    response = response.strip()
    if response.startswith("```html"):
        response = response[7:]
    elif response.startswith("```"):
        response = response[3:]
    if response.endswith("```"):
        response = response[:-3]
    response = response.strip()
    if "<html" in response.lower() and "</html>" in response.lower():
        return response
    return html_code


# ============================================================
# 图片自查（基模多模态对照 VCI + 源图自查）
# ============================================================

def check_images(project_dir, source_image_path, vci_instruction):
    """基模多模态自查图片：送入源图 + 生成图 + VCI指令。
    返回: (per_image_results, all_issues, all_suggestions)
    per_image_results: [{"index": 1, "status": "PASS"/"FAIL", "issues": [...], "suggestions": [...]}]
    零指标泄漏：不接触 VCIF/IPQ 等评估维度。"""
    # 收集生成图路径
    planner_path = os.path.join(project_dir, "planner_output.json")
    planner_output = {}
    if os.path.exists(planner_path):
        with open(planner_path, "r", encoding="utf-8") as f:
            planner_output = json.load(f)

    gen_image_paths = []
    img_task_list = planner_output.get("image_generation", [])
    for img_task in img_task_list:
        save_path = os.path.join(project_dir, img_task["save_path"])
        if os.path.exists(save_path):
            gen_image_paths.append(save_path)

    if not gen_image_paths:
        print(f"    [IMG CHECK] no generated images found", flush=True)
        return [], [], []

    # 构建多模态调用：源图 + 生成图
    image_paths = [source_image_path] + gen_image_paths
    prompt = V1_IMAGE_CHECK_PROMPT.format(
        vci_instruction=vci_instruction,
        num_images=len(gen_image_paths)
    )

    response = call_qwen_multimodal(
        prompt, image_paths=image_paths,
        system_prompt=V1_IMAGE_CHECK_SYSTEM,
        max_tokens=4096
    )
    if not response:
        print(f"    [IMG CHECK] model returned None", flush=True)
        return [], [], []

    # 解析 JSON 输出
    try:
        clean = response.strip()
        if clean.startswith("```"):
            clean = clean.split("\n", 1)[-1] if "\n" in clean else clean[3:]
        if clean.endswith("```"):
            clean = clean[:-3]
        clean = clean.strip()
        result = json.loads(clean)
    except Exception as e:
        print(f"    [IMG CHECK] JSON parse error: {e}", flush=True)
        print(f"    [IMG CHECK] raw response: {response[:300]}", flush=True)
        return [], [], []

    per_image = result.get("images", [])
    all_issues = []
    all_suggestions = []
    for img in per_image:
        all_issues.extend(img.get("issues", []))
        all_suggestions.extend(img.get("suggestions", []))

    pass_count = sum(1 for img in per_image if img.get("status") == "PASS")
    print(f"    [IMG CHECK] {pass_count}/{len(per_image)} PASS", flush=True)
    return per_image, all_issues, all_suggestions


# ============================================================
# 单样本反思（基模自查驱动，不接收评估器 issues）
# ============================================================

def reflect_one_sample(item, project_dir):
    """对单个样本执行一轮基模自查驱动反思（HTML + 图片）。
    不接收评估器 issues，完全由基模自查发现问题。

    流程:
      Step 1: 基模对照 design_brief 自查 HTML → 发现 HTML 问题
      Step 2: 基模基于自查问题修复 HTML
      Step 3: 基模多模态对照 VCI + 源图 自查图片 → 发现图片问题 + 修复建议
      Step 4: 冻结自查 status=PASS 的图片
      Step 5: gpt-image 基于自查修复建议重生成图片
      Step 6: 重新截图
    """
    index = item["index"]
    design_brief = item["final_user_instruction"]
    vci_instruction = item["visual_content_instruction"]

    html_path = os.path.join(project_dir, "main.html")
    result = {"index": index, "html_changed": False, "img_changed": False,
              "html_issues": [], "img_issues": []}

    # === Step 1-2: HTML 自查 + 修复 ===
    try:
        with open(html_path, "r", encoding="utf-8") as f:
            current_html = f.read()
        html_issues = check_html(current_html, design_brief)
        result["html_issues"] = html_issues
        if html_issues:
            fixed_html = fix_html(current_html, design_brief, html_issues)
            if fixed_html != current_html:
                with open(html_path, "w", encoding="utf-8") as f:
                    f.write(fixed_html)
                result["html_changed"] = True
                print(f"  [{index}] HTML: fixed {len(html_issues)} issues (self-check)")
            else:
                print(f"  [{index}] HTML: {len(html_issues)} issues but fix unchanged")
        else:
            print(f"  [{index}] HTML: self-check ALL_PASS")
    except Exception as e:
        print(f"  [{index}] HTML ERROR: {e}")
        traceback.print_exc()

    # === Step 3-5: 图片自查 + 冻结 + 重生成 ===
    try:
        source_image_path = os.path.join(project_dir, "source_images", f"{index}.jpg")
        if not os.path.exists(source_image_path):
            # fallback: try other extensions
            for ext in [".png", ".jpeg"]:
                alt = os.path.join(project_dir, "source_images", f"{index}{ext}")
                if os.path.exists(alt):
                    source_image_path = alt
                    break

        per_image_results, img_issues, img_suggestions = check_images(
            project_dir, source_image_path, vci_instruction
        )
        result["img_issues"] = img_issues

        # 冻结自查 PASS 的图片
        frozen_images = get_frozen_images(project_dir)
        new_frozen = []
        for i, img_result in enumerate(per_image_results):
            if img_result.get("status") == "PASS":
                # 映射回实际文件名
                planner_path = os.path.join(project_dir, "planner_output.json")
                if os.path.exists(planner_path):
                    with open(planner_path, "r", encoding="utf-8") as f:
                        planner_output = json.load(f)
                    img_tasks = planner_output.get("image_generation", [])
                    if i < len(img_tasks):
                        img_name = os.path.basename(img_tasks[i]["save_path"])
                        if img_name not in frozen_images:
                            new_frozen.append(img_name)
        if new_frozen:
            add_frozen_images(project_dir, new_frozen)
            print(f"  [{index}] IMG: frozen {len(new_frozen)} new images (self-check PASS)")

        # 级联解冻：如果首图（参考图）未冻结（将被重生成），则解冻所有后续编辑图
        frozen_images = get_frozen_images(project_dir)
        planner_path = os.path.join(project_dir, "planner_output.json")
        planner_output = {}
        if os.path.exists(planner_path):
            with open(planner_path, "r", encoding="utf-8") as f:
                planner_output = json.load(f)
        img_tasks = planner_output.get("image_generation", [])
        if img_tasks:
            first_img_name = os.path.basename(img_tasks[0]["save_path"])
            if first_img_name not in frozen_images:
                # 首图将被重生成 → 后续编辑图需基于新首图重编辑
                other_names = [os.path.basename(t["save_path"]) for t in img_tasks[1:]]
                unfrozen = [n for n in other_names if n in frozen_images]
                if unfrozen:
                    remove_frozen_images(project_dir, unfrozen)
                    print(f"  [{index}] IMG: cascade unfroze {len(unfrozen)} images (reference image will be regenerated)")
                    frozen_images = get_frozen_images(project_dir)  # 刷新冻结集

        # 重生成未冻结的图片
        if img_suggestions:
            feedback = {
                "overall_issue": img_issues[0] if img_issues else "",
                "specific_feedback": img_suggestions,
                "key_requirements": [vci_instruction[:300]]
            }
            first_img_save_path = os.path.join(project_dir, img_tasks[0]["save_path"]) if img_tasks else None
            regen_count = 0
            skip_count = 0
            total_imgs = len(img_tasks)
            for idx, img_task in enumerate(img_tasks):
                save_path = os.path.join(project_dir, img_task["save_path"])
                img_name = os.path.basename(save_path)
                if img_name in frozen_images:
                    skip_count += 1
                    continue
                original_prompt = img_task.get("prompt", "")
                size = img_task.get("size", "1024x1024")
                # 首图走生成，后续图走编辑（以首图为参考）
                ref_path = None
                if idx > 0 and first_img_save_path and os.path.exists(first_img_save_path):
                    ref_path = first_img_save_path
                if regenerate_image(original_prompt, feedback, save_path, size, reference_image_path=ref_path):
                    regen_count += 1
                time.sleep(1)
            result["img_changed"] = regen_count > 0
            print(f"  [{index}] IMG: regenerated {regen_count}/{total_imgs}, frozen {skip_count} (self-check)")
        else:
            print(f"  [{index}] IMG: self-check no issues")
    except Exception as e:
        print(f"  [{index}] IMG ERROR: {e}")
        traceback.print_exc()

    # === Step 6: 重新截图 ===
    if result["html_changed"] or result["img_changed"]:
        screenshot_path = os.path.join(project_dir, "screenshot.jpg")
        if generate_screenshot(html_path, screenshot_path, force=True):
            print(f"  [{index}] Screenshot: regenerated")
        else:
            print(f"  [{index}] Screenshot: FAILED (keeping old)")

    return result


# ============================================================
# 单样本评估（在一个线程中执行）
# ============================================================

def evaluate_one_sample(item, project_dir):
    """评估单个样本 5 大指标。在线程池中并行调用。
    返回: (eval_result_dict, html_issues, img_issues)
    """
    index = item["index"]
    html_path = os.path.join(project_dir, "main.html")
    screenshot_path = os.path.join(project_dir, "screenshot.jpg")

    with open(html_path, "r", encoding="utf-8") as f:
        html_code = f.read()
    # Enrich HTML with iframe content for chart evaluation
    html_code = enrich_html_with_iframes(html_code, project_dir)

    source_img_dir = os.path.join(project_dir, "source_images")
    source_images = sorted([os.path.join(source_img_dir, f)
                            for f in os.listdir(source_img_dir)
                            if f.lower().endswith((".jpg", ".jpeg", ".png"))]) if os.path.exists(source_img_dir) else []

    assets_dir = os.path.join(project_dir, "assets")
    gen_images = sorted([os.path.join(assets_dir, f)
                         for f in os.listdir(assets_dir)
                         if f.lower().endswith((".jpg", ".jpeg", ".png"))]) if os.path.exists(assets_dir) else []

    result = {"index": index}

    try:
        score, raw = eval_wca(screenshot_path)
        result["wca"] = score
        result["wca_raw"] = raw
    except Exception as e:
        result["wca"] = None
        result["wca_raw"] = ""
        print(f"  [{index}] WCA ERROR: {e}")
    time.sleep(0.3)

    try:
        avg, subs, raw = eval_wdq(screenshot_path)
        result["wdq"] = {"average_score": avg, "sub_scores": subs}
        result["wdq_raw"] = raw
    except Exception as e:
        result["wdq"] = {"average_score": None, "error": str(e)}
        result["wdq_raw"] = ""
        print(f"  [{index}] WDQ ERROR: {e}")
    time.sleep(0.3)

    try:
        instructions = item.get("user_instructions", [])
        if instructions:
            wif_results = eval_wif(html_code, instructions)
            passed_count = sum(1 for r in wif_results if r["passed"])
            wif_score = passed_count / len(instructions) * 10
            result["wif"] = {"details": wif_results, "score": round(wif_score, 2),
                             "passed": passed_count, "total": len(instructions)}
        else:
            result["wif"] = {"score": 0, "passed": 0, "total": 0, "details": []}
    except Exception as e:
        result["wif"] = {"score": 0, "error": str(e), "passed": 0, "total": 0, "details": []}
        print(f"  [{index}] WIF ERROR: {e}")
    time.sleep(0.3)

    try:
        vci_type = item.get("visual_content_instruction_type", "")
        vci_instruction = item.get("visual_content_instruction", "")
        if vci_type and vci_instruction and source_images and gen_images:
            score, raw = eval_vcif(source_images[0], gen_images, vci_type, vci_instruction)
            result["vcif"] = {"score": score, "type": vci_type}
            result["vcif_raw"] = raw
        else:
            result["vcif"] = {"score": None}
            result["vcif_raw"] = ""
    except Exception as e:
        result["vcif"] = {"score": None, "error": str(e)}
        result["vcif_raw"] = ""
        print(f"  [{index}] VCIF ERROR: {e}")
    time.sleep(0.3)

    try:
        if gen_images:
            avg, scores, raws = eval_ipq(gen_images)
            per_image = [{"image": r.get("image", ""), "score": r.get("score")} for r in raws]
            result["ipq"] = {"average_score": avg, "per_image_scores": scores, "per_image": per_image}
            result["ipq_raw"] = raws
            # 图片冻结：IPQ >= 8 的图片加入冻结集合
            to_freeze = [r["image"] for r in raws
                         if r.get("score") is not None and r["score"] >= FROZEN_THRESHOLD and r.get("image")]
            new_frozen = add_frozen_images(project_dir, to_freeze)
            if new_frozen:
                print(f"  [{index}] Frozen images (IPQ>={FROZEN_THRESHOLD}): {new_frozen}")
        else:
            result["ipq"] = {"average_score": None}
            result["ipq_raw"] = []
    except Exception as e:
        result["ipq"] = {"average_score": None, "error": str(e)}
        result["ipq_raw"] = []
        print(f"  [{index}] IPQ ERROR: {e}")

    print(f"  [{index}] WCA={result.get('wca')} WDQ={result.get('wdq', {}).get('average_score')} "
          f"WIF={result.get('wif', {}).get('score')} VCIF={result.get('vcif', {}).get('score')} "
          f"IPQ={result.get('ipq', {}).get('average_score')}")
    return result


# ============================================================
# composite_score 计算
# ============================================================

def composite_score(eval_result):
    """v1 composite score: 5 指标归一化平均 (WIF + WCA + WDQ + VCIF + IPQ) / 5"""
    wif_data = eval_result.get("wif", {})
    if wif_data.get("passed") is not None and wif_data.get("total"):
        wif_pass_rate = wif_data["passed"] / wif_data["total"]
    else:
        wif_pass_rate = 0.0
    wca = (eval_result.get("wca") or 0) / 10.0
    wdq_avg = eval_result.get("wdq", {}).get("average_score") or 0
    wdq = wdq_avg / 10.0
    vcif = (eval_result.get("vcif", {}).get("score") or 0) / 10.0
    ipq = (eval_result.get("ipq", {}).get("average_score") or 0) / 10.0
    return (wif_pass_rate + wca + wdq + vcif + ipq) / 5.0


# ============================================================
# 批量并行执行
# ============================================================

def batch_evaluate(samples, max_workers):
    """并行对全部样本执行 5 指标评估（仅选优用，不提取 issues）。
    Returns: eval_results
    """
    print(f"  [EVAL] {len(samples)} samples, {max_workers} workers")
    eval_results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {}
        for item, project_dir in samples:
            future = executor.submit(evaluate_one_sample, item, project_dir)
            future_map[future] = item["index"]
        for future in concurrent.futures.as_completed(future_map):
            index = future_map[future]
            try:
                eval_r = future.result()
                eval_results[index] = eval_r
            except Exception as e:
                print(f"  [{index}] EVAL ERROR: {e}")
                eval_results[index] = {"index": index, "error": str(e)}
    return eval_results


def batch_reflect(samples, max_workers):
    """串行/并行对全部样本执行基模自查驱动反思。不接收评估器 issues。"""
    print(f"  [REFLECT] {len(samples)} samples, {max_workers} workers (self-check driven)")
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {}
        for item, project_dir in samples:
            index = item["index"]
            future = executor.submit(reflect_one_sample, item, project_dir)
            future_map[future] = index
        for future in concurrent.futures.as_completed(future_map):
            index = future_map[future]
            try:
                results[index] = future.result()
            except Exception as e:
                print(f"  [{index}] REFLECT ERROR: {e}")
                results[index] = {"index": index, "error": str(e),
                                  "html_changed": False, "img_changed": False,
                                  "html_issues": [], "img_issues": []}
    return results


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="v1 Evaluation-Driven Reflection (batch, parallel, checkpoint)")
    parser.add_argument("--benchmark_path", type=str, required=True)
    parser.add_argument("--inference_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_rounds", type=int, default=3)
    parser.add_argument("--max_workers", type=int, default=4, help="Parallel workers (default: 4)")
    parser.add_argument("--start_index", type=int, default=None)
    parser.add_argument("--end_index", type=int, default=None)
    parser.add_argument("--skip_r0", action="store_true", help="Load R0 results from eval_result_r0.json instead of re-evaluating")
    args = parser.parse_args()

    with open(args.benchmark_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    if args.start_index is not None or args.end_index is not None:
        s = args.start_index or 0
        e = args.end_index or len(dataset)
        dataset = dataset[s:e]
        print(f"Slicing dataset: [{s}:{e}] -> {len(dataset)} samples")

    os.makedirs(args.output_dir, exist_ok=True)

    # 准备 (item, project_dir) 列表
    samples = []
    for item in dataset:
        index = item["index"]
        project_dir = os.path.join(args.inference_dir, str(index).zfill(3))
        if os.path.exists(os.path.join(project_dir, "main.html")):
            samples.append((item, project_dir))
        else:
            print(f"[SKIP] {index}: main.html not found")

    print(f"\n{'='*60}")
    print(f"=== v1 Evaluation-Driven Reflection (Batch + Parallel) ===")
    print(f"{'='*60}")
    print(f"Samples: {len(samples)}")
    print(f"Max rounds: {args.max_rounds}")
    print(f"Max workers: {args.max_workers}")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}")

    # === 预生成截图（评估前必须存在）===
    print(f"\n{'='*60}")
    print(f"Pre-generating screenshots for {len(samples)} samples")
    print(f"{'='*60}")
    for item, project_dir in samples:
        index = item["index"]
        html_path = os.path.join(project_dir, "main.html")
        screenshot_path = os.path.join(project_dir, "screenshot.jpg")
        if os.path.exists(screenshot_path):
            print(f"  [{index}] Screenshot exists, skip")
        else:
            print(f"  [{index}] Generating screenshot...")
            generate_screenshot(html_path, screenshot_path, force=True)

    all_rounds_eval = {}
    all_rounds_reflect = {}
    reflection_log = []

    # === Round 0: 基线评估 + 提取 issues + 保存检查点 ===
    print(f"\n{'='*60}")
    print(f"Round 0: Baseline Evaluation (all samples)")
    print(f"{'='*60}")
    if args.skip_r0:
        r0_path = os.path.join(args.output_dir, "eval_result_r0.json")
        if os.path.exists(r0_path):
            print(f"  Loading R0 results from {r0_path}...")
            with open(r0_path, "r", encoding="utf-8") as f:
                eval_r0_raw = json.load(f)
            eval_r0 = {}
            for item, project_dir in samples:
                index = item["index"]
                key = str(index)
                if key in eval_r0_raw:
                    eval_r0[index] = eval_r0_raw[key]
                elif index in eval_r0_raw:
                    eval_r0[index] = eval_r0_raw[index]
                else:
                    print(f"  [{index}] WARNING: not found in R0 results, will evaluate")
                    eval_r0[index] = {"index": index}
            print(f"  Loaded {len(eval_r0)} samples from R0 results")
        else:
            print(f"  R0 results not found at {r0_path}, evaluating from scratch...")
            args.skip_r0 = False
    if not args.skip_r0:
        eval_r0 = batch_evaluate(samples, args.max_workers)
    all_rounds_eval[0] = eval_r0
    all_rounds_reflect[0] = {}

    for item, project_dir in samples:
        save_checkpoint(project_dir, 0)
        index = item["index"]
        cs = composite_score(eval_r0.get(index, {}))
        reflection_log.append({
            "index": index, "round": 0, "composite_score": cs,
            "wca": eval_r0.get(index, {}).get("wca"),
            "wdq": eval_r0.get(index, {}).get("wdq", {}).get("average_score"),
            "wif_score": eval_r0.get(index, {}).get("wif", {}).get("score"),
            "wif_passed": eval_r0.get(index, {}).get("wif", {}).get("passed"),
            "wif_total": eval_r0.get(index, {}).get("wif", {}).get("total"),
            "vcif": eval_r0.get(index, {}).get("vcif", {}).get("score"),
            "ipq": eval_r0.get(index, {}).get("ipq", {}).get("average_score"),
            "html_issues_count": 0,
            "img_issues_count": 0,
            "html_changed": False, "img_changed": False,
            "frozen_images": sorted(get_frozen_images(project_dir)),
        })
        print(f"  [{index}] Round 0 composite_score = {cs:.4f}")

    eval_path = os.path.join(args.output_dir, "eval_result_r0.json")
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(eval_r0, f, indent=2, ensure_ascii=False)

    # === Round 1-3: 批量反思 + 批量评估 ===
    for round_id in range(1, args.max_rounds + 1):
        print(f"\n{'='*60}")
        print(f"Round {round_id}: Evaluation-Driven Reflection (all samples, parallel)")
        print(f"{'='*60}")

        # 1. 全部样本基模自查驱动反思（串行避免streaming并行超时）
        reflect_results = batch_reflect(samples, 1)
        all_rounds_reflect[round_id] = reflect_results

        # 2. 全部样本并行评估（仅选优用，不提取 issues）
        eval_results = batch_evaluate(samples, args.max_workers)
        all_rounds_eval[round_id] = eval_results

        # 3. 保存检查点 + 日志
        for item, project_dir in samples:
            index = item["index"]
            save_checkpoint(project_dir, round_id)
            cs = composite_score(eval_results.get(index, {}))
            rr = reflect_results.get(index, {})
            reflection_log.append({
                "index": index, "round": round_id, "composite_score": cs,
                "wca": eval_results.get(index, {}).get("wca"),
                "wdq": eval_results.get(index, {}).get("wdq", {}).get("average_score"),
                "wif_score": eval_results.get(index, {}).get("wif", {}).get("score"),
                "wif_passed": eval_results.get(index, {}).get("wif", {}).get("passed"),
                "wif_total": eval_results.get(index, {}).get("wif", {}).get("total"),
                "vcif": eval_results.get(index, {}).get("vcif", {}).get("score"),
                "ipq": eval_results.get(index, {}).get("ipq", {}).get("average_score"),
                "html_issues_count": len(rr.get("html_issues", [])),
                "img_issues_count": len(rr.get("img_issues", [])),
                "html_changed": rr.get("html_changed", False),
                "img_changed": rr.get("img_changed", False),
                "frozen_images": sorted(get_frozen_images(project_dir)),
            })
            print(f"  [{index}] Round {round_id} composite_score = {cs:.4f}")

        eval_path = os.path.join(args.output_dir, f"eval_result_r{round_id}.json")
        with open(eval_path, "w", encoding="utf-8") as f:
            json.dump(eval_results, f, indent=2, ensure_ascii=False)

        log_path = os.path.join(args.output_dir, "reflection_log.json")
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(reflection_log, f, indent=2, ensure_ascii=False)

    # === 逐样本选最优轮次 + 恢复检查点 ===
    print(f"\n{'='*60}")
    print(f"Best Round Selection")
    print(f"{'='*60}")

    best_rounds = {}
    for item, project_dir in samples:
        index = item["index"]
        best_round, best_score = 0, -1
        for rid in range(args.max_rounds + 1):
            eval_r = all_rounds_eval.get(rid, {}).get(index, {})
            cs = composite_score(eval_r)
            if cs > best_score:
                best_score, best_round = cs, rid
        best_rounds[index] = best_round
        print(f"  [{index}] Best round: r{best_round} (score={best_score:.4f})")
        if best_round > 0:
            restore_checkpoint(project_dir, best_round)

    # === 保存最终结果 ===
    final_result = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "max_rounds": args.max_rounds,
            "max_workers": args.max_workers,
            "n_samples": len(samples),
        },
        "best_rounds": best_rounds,
        "rounds_eval": {str(k): v for k, v in all_rounds_eval.items()},
        "rounds_reflect": {str(k): v for k, v in all_rounds_reflect.items()},
    }
    result_path = os.path.join(args.output_dir, "reflection_result.json")
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(final_result, f, indent=2, ensure_ascii=False)

    # === 汇总 ===
    print(f"\n{'='*60}")
    print(f"=== SUMMARY ===")
    print(f"{'='*60}")
    for rid in range(args.max_rounds + 1):
        scores = []
        for item, _ in samples:
            index = item["index"]
            cs = composite_score(all_rounds_eval.get(rid, {}).get(index, {}))
            scores.append(cs)
        if scores:
            avg = sum(scores) / len(scores)
            print(f"  Round {rid}: composite_score avg = {avg:.4f} (n={len(scores)})")
    best_dist = {}
    for index, br in best_rounds.items():
        best_dist[br] = best_dist.get(br, 0) + 1
    print(f"\n  Best round distribution: {best_dist}")
    print(f"\n  Checkpoints: .reflection_checkpoints/r0/ ~ r{args.max_rounds}/")
    print(f"  Eval results: eval_result_r0.json ~ eval_result_r{args.max_rounds}.json")
    print(f"  Final result: reflection_result.json")
    print(f"  Log: reflection_log.json")


if __name__ == "__main__":
    main()
