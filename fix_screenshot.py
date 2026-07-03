#!/usr/bin/env python3
"""修复版截图脚本：解决 ECharts iframe display:none + 图片未加载 + 图表未渲染问题。

核心修复：
1. 拦截 Google Fonts 请求避免超时
2. 等待所有 <img> 加载完成
3. 移除所有 iframe 的 display:none 样式（图表可见）
4. 滚动页面触发 ECharts 懒渲染
5. 在 iframe 内 resize 所有 ECharts 实例
6. 用高 viewport 截图（避免 full_page resize 清空 canvas）
"""
import os
import sys
import argparse
from pathlib import Path
from playwright.sync_api import sync_playwright


def generate_screenshot_fixed(html_path, screenshot_path, force=True):
    """用 Playwright 从 HTML 生成截图（修复版）。"""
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

            # 1. 等待所有图片加载完成
            try:
                page.wait_for_function(
                    """() => {
                        const imgs = Array.from(document.images);
                        return imgs.every(img => img.complete && img.naturalWidth > 0);
                    }""",
                    timeout=30000
                )
            except Exception:
                print("  [WARN] Not all images loaded within 30s, continuing...")
            page.wait_for_timeout(2000)

            # 2. 移除所有 iframe 的 display:none 样式（关键修复！）
            page.evaluate("""
                () => {
                    document.querySelectorAll('iframe').forEach(iframe => {
                        if (iframe.style.display === 'none' ||
                            window.getComputedStyle(iframe).display === 'none') {
                            iframe.style.display = 'block';
                            iframe.style.visibility = 'visible';
                            iframe.style.opacity = '1';
                        }
                    });
                    // 同时移除其他隐藏元素
                    document.querySelectorAll('.fade-section, .fade-in, .hidden, .invisible, [style*="display:none"], [style*="display: none"]').forEach(el => {
                        el.style.display = 'block';
                        el.style.visibility = 'visible';
                        el.style.opacity = '1';
                        el.style.transform = 'none';
                    });
                    // 移除 clip-path 隐藏（gallery curtain-reveal 动画等）
                    document.querySelectorAll('.gallery-grid .frame, [class*="reveal"], [style*="clip-path"]').forEach(el => {
                        el.style.clipPath = 'none';
                        el.classList.add('reveal', 'visible', 'show', 'active');
                    });
                    // 通用：移除所有非 none 的 clip-path
                    document.querySelectorAll('*').forEach(el => {
                        const cs = window.getComputedStyle(el);
                        if (cs.clipPath && cs.clipPath !== 'none') {
                            el.style.clipPath = 'none';
                        }
                    });
                }
            """)
            page.wait_for_timeout(1000)

            # 3. 滚动整个页面触发 ECharts 懒渲染
            try:
                page_height = page.evaluate("document.body.scrollHeight")
                for y in range(0, page_height + 800, 800):
                    page.evaluate(f"window.scrollTo(0, {y})")
                    page.wait_for_timeout(300)
                page.evaluate("window.scrollTo(0, 0)")
            except Exception:
                pass
            page.wait_for_timeout(500)

            # 4. 等待 iframe 内 ECharts 加载并 resize
            _resize_js = """
                () => {
                    if (typeof echarts === 'undefined') return;
                    document.querySelectorAll('div, canvas').forEach(el => {
                        const inst = echarts.getInstanceByDom(el);
                        if (inst) {
                            if (el.offsetWidth === 0) {
                                el.style.width = '1200px';
                            }
                            inst.resize();
                        }
                    });
                }
            """
            chart_iframes = [f for f in page.frames if f != page.main_frame]
            for iframe in chart_iframes:
                try:
                    iframe.wait_for_function("typeof echarts !== 'undefined'", timeout=15000)
                    iframe.evaluate(_resize_js)
                except Exception:
                    pass
            # 也处理内联 ECharts
            has_inline = page.evaluate("typeof echarts !== 'undefined'")
            if has_inline:
                page.evaluate(_resize_js)
            page.wait_for_timeout(2000)

            # 5. 设置高 viewport 覆盖整个页面
            try:
                page_height = page.evaluate("document.body.scrollHeight")
            except Exception:
                page_height = 3000
            new_height = min(page_height + 100, 16384)
            page.set_viewport_size({"width": 1280, "height": new_height})
            page.wait_for_timeout(2000)

            # 6. viewport 变化后再次 resize ECharts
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
        import traceback
        traceback.print_exc()
        return False


def main():
    parser = argparse.ArgumentParser(description="Fix screenshots for specific samples")
    parser.add_argument("--output-dir", default="outputs/pwg_15_v6_new",
                        help="Output directory containing sample folders")
    parser.add_argument("--samples", nargs="+", required=True,
                        help="Sample IDs to screenshot (e.g., 100 101 132)")
    parser.add_argument("--force", action="store_true",
                        help="Force regenerate even if screenshot exists")
    args = parser.parse_args()

    base_dir = Path(__file__).parent
    output_dir = base_dir / args.output_dir

    for sample_id in args.samples:
        sample_dir = output_dir / sample_id
        html_path = sample_dir / "main.html"
        screenshot_path = sample_dir / "screenshot.jpg"

        if not html_path.exists():
            print(f"  [{sample_id}] SKIP: main.html not found")
            continue

        print(f"  [{sample_id}] Generating screenshot...")
        if generate_screenshot_fixed(str(html_path), str(screenshot_path), force=args.force):
            print(f"  [{sample_id}] OK: {screenshot_path}")
        else:
            print(f"  [{sample_id}] FAILED")


if __name__ == "__main__":
    main()
