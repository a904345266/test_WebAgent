#!/usr/bin/env python3
"""Minimal screenshot test with 100vh fix"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_PLAYWRIGHT_TMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".playwright_tmp")
os.makedirs(_PLAYWRIGHT_TMP, exist_ok=True)
os.environ["TMPDIR"] = _PLAYWRIGHT_TMP
os.environ["TMP"] = _PLAYWRIGHT_TMP
os.environ["TEMP"] = _PLAYWRIGHT_TMP

from playwright.sync_api import sync_playwright

html_path = os.path.abspath("outputs/pwg_15_v6_new/010/main.html")
screenshot_path = os.path.abspath("outputs/pwg_15_v6_new/010/screenshot.jpg")

print(f"HTML: {html_path}", flush=True)
print(f"Output: {screenshot_path}", flush=True)

with sync_playwright() as p:
    browser = p.chromium.launch()
    page = browser.new_page(viewport={"width": 1280, "height": 900})

    # Block Google Fonts
    def _block_fonts(route):
        url = route.request.url
        if 'fonts.googleapis.com' in url or 'fonts.gstatic.com' in url:
            route.abort()
        else:
            route.continue_()
    page.route("**/*", _block_fonts)

    print("Loading page...", flush=True)
    page.goto(f"file://{html_path}", wait_until="domcontentloaded", timeout=60000)

    # Wait for images
    try:
        page.wait_for_function(
            "() => Array.from(document.images).every(img => img.complete && img.naturalWidth > 0)",
            timeout=30000
        )
        print("All images loaded", flush=True)
    except:
        print("WARN: Not all images loaded in 30s", flush=True)
    page.wait_for_timeout(2000)

    # Remove hidden elements + clip-path
    print("Injecting JS fixes...", flush=True)
    page.evaluate("""
        () => {
            document.querySelectorAll('iframe').forEach(iframe => {
                if (iframe.style.display === 'none' || window.getComputedStyle(iframe).display === 'none') {
                    iframe.style.display = 'block';
                    iframe.style.visibility = 'visible';
                    iframe.style.opacity = '1';
                }
            });
            document.querySelectorAll('.fade-section, .fade-in, .hidden, .invisible, [style*="display:none"], [style*="display: none"]').forEach(el => {
                el.style.display = 'block';
                el.style.visibility = 'visible';
                el.style.opacity = '1';
                el.style.transform = 'none';
            });
            // clip-path fix
            document.querySelectorAll('.gallery-grid .frame, [class*="reveal"], [style*="clip-path"]').forEach(el => {
                el.style.clipPath = 'none';
                el.classList.add('reveal', 'visible', 'show', 'active');
            });
            document.querySelectorAll('*').forEach(el => {
                const cs = window.getComputedStyle(el);
                if (cs.clipPath && cs.clipPath !== 'none') el.style.clipPath = 'none';
            });
        }
    """)
    page.wait_for_timeout(1000)

    # Scroll through page
    print("Scrolling...", flush=True)
    page_height = page.evaluate("document.body.scrollHeight")
    print(f"  Initial scrollHeight: {page_height}", flush=True)
    for y in range(0, page_height + 800, 800):
        page.evaluate(f"window.scrollTo(0, {y})")
        page.wait_for_timeout(300)
    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_timeout(500)

    # ECharts resize
    chart_iframes = [f for f in page.frames if f != page.main_frame]
    _resize_js = """
        () => {
            if (typeof echarts === 'undefined') return;
            document.querySelectorAll('div, canvas').forEach(el => {
                const inst = echarts.getInstanceByDom(el);
                if (inst) { if (el.offsetWidth === 0) el.style.width = '1200px'; inst.resize(); }
            });
        }
    """
    for iframe in chart_iframes:
        try:
            iframe.wait_for_function("typeof echarts !== 'undefined'", timeout=15000)
            iframe.evaluate(_resize_js)
        except:
            pass
    has_inline = page.evaluate("typeof echarts !== 'undefined'")
    if has_inline:
        page.evaluate(_resize_js)
    page.wait_for_timeout(2000)

    # KEY FIX: Freeze 100vh elements before expanding viewport
    print("Freezing 100vh elements...", flush=True)
    frozen_count = page.evaluate("""
        () => {
            const vh = window.innerHeight;
            let count = 0;
            document.querySelectorAll('*').forEach(el => {
                const cs = window.getComputedStyle(el);
                if (parseInt(cs.height) === vh) {
                    el.style.setProperty('height', 'auto', 'important');
                    el.style.setProperty('min-height', vh + 'px', 'important');
                    count++;
                }
            });
            return count;
        }
    """)
    print(f"  Frozen {frozen_count} elements with 100vh", flush=True)
    page.wait_for_timeout(500)

    # Get scrollHeight after freezing
    page_height = page.evaluate("document.body.scrollHeight")
    print(f"  scrollHeight after freeze: {page_height}", flush=True)

    # Expand viewport
    new_height = min(page_height + 100, 16384)
    print(f"  Setting viewport to 1280x{new_height}", flush=True)
    page.set_viewport_size({"width": 1280, "height": new_height})
    page.wait_for_timeout(2000)

    # Re-resize ECharts
    for iframe in [f for f in page.frames if f != page.main_frame]:
        try:
            iframe.evaluate(_resize_js)
        except:
            pass
    if has_inline:
        page.evaluate(_resize_js)
    page.wait_for_timeout(2000)

    # Take screenshot
    print("Taking screenshot...", flush=True)
    page.screenshot(path=screenshot_path, full_page=False)
    browser.close()
    print("Done!", flush=True)

# Check result
from PIL import Image
import numpy as np
img = Image.open(screenshot_path)
arr = np.array(img)
print(f"Size: {img.size} (W x H)", flush=True)
for y in range(arr.shape[0]-1, 0, -1):
    if arr[y, :, :].mean() < 240:
        content_end = y
        break
else:
    content_end = 0
empty = arr.shape[0] - content_end
print(f"Content ends: y={content_end}/{arr.shape[0]}, empty={empty}px ({empty/arr.shape[0]*100:.1f}%)", flush=True)
