#!/usr/bin/env python3
"""Debug ECharts iframe rendering in screenshot_html.py"""
import os, sys, socket, subprocess, time, shutil
from pathlib import Path

_PLAYWRIGHT_TMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".playwright_tmp")
os.makedirs(_PLAYWRIGHT_TMP, exist_ok=True)
os.environ["TMPDIR"] = _PLAYWRIGHT_TMP
os.environ["TMP"] = _PLAYWRIGHT_TMP
os.environ["TEMP"] = _PLAYWRIGHT_TMP

from playwright.sync_api import sync_playwright

ROOT = Path("outputs/pwg_15_v7/010")
HTML_FILE = "main.html"

def debug():
    # Start HTTP server
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    
    server = subprocess.Popen(
        [sys.executable, "-m", "http.server", str(port), "--bind", "127.0.0.1", "--directory", "."],
        cwd=str(ROOT),
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    time.sleep(2)
    
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True, args=["--no-sandbox"])
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            
            # Block fonts
            def _block_fonts(route):
                u = route.request.url
                if "fonts.googleapis.com" in u or "fonts.gstatic.com" in u:
                    route.abort()
                else:
                    route.continue_()
            page.route("**/*", _block_fonts)
            
            url = f"http://localhost:{port}/{HTML_FILE}"
            print(f"[1] Opening {url}")
            page.goto(url, wait_until="load", timeout=60000)
            page.wait_for_timeout(3000)
            
            # Check iframes
            iframes = page.query_selector_all("iframe")
            print(f"\n[2] Found {len(iframes)} iframe(s)")
            for i, iframe in enumerate(iframes):
                src = iframe.get_attribute("src") or "N/A"
                box = iframe.bounding_box()
                style = iframe.evaluate("el => window.getComputedStyle(el).display")
                print(f"  iframe[{i}]: src={src}, box={box}, display={style}")
            
            # Scroll to trigger lazy loading
            print(f"\n[3] Scrolling page...")
            h = page.evaluate("document.body.scrollHeight")
            print(f"  Page height: {h}")
            for y in range(0, h + 800, 800):
                page.evaluate(f"window.scrollTo(0, {y})")
                page.wait_for_timeout(300)
            page.evaluate("window.scrollTo(0, 0)")
            page.wait_for_timeout(1000)
            
            # Unhide iframes
            print(f"\n[4] Unhiding iframes...")
            page.evaluate("""
                () => {
                    document.querySelectorAll('iframe').forEach(iframe => {
                        iframe.style.display = 'block';
                        iframe.style.visibility = 'visible';
                        iframe.style.opacity = '1';
                    });
                }
            """)
            page.wait_for_timeout(500)
            
            # Check ECharts in iframes
            chart_frames = [f for f in page.frames if f != page.main_frame]
            print(f"\n[5] Found {len(chart_frames)} sub-frame(s)")
            
            _resize_js = """
                () => {
                    if (typeof echarts === 'undefined') return {error: 'echarts not defined'};
                    const results = [];
                    document.querySelectorAll('div, canvas').forEach(el => {
                        const inst = echarts.getInstanceByDom(el);
                        if (inst) {
                            results.push({
                                tag: el.tagName,
                                width: el.offsetWidth,
                                height: el.offsetHeight,
                                has_canvas: !!el.querySelector('canvas'),
                                canvas_w: el.querySelector('canvas')?.width || 0,
                                canvas_h: el.querySelector('canvas')?.height || 0,
                            });
                            if (el.offsetWidth === 0) el.style.width = '1200px';
                            inst.resize();
                        }
                    });
                    return results;
                }
            """
            
            for i, iframe in enumerate(chart_frames):
                name = iframe.name or iframe.url
                print(f"  frame[{i}]: {name[:80]}")
                try:
                    has_echarts = iframe.evaluate("typeof echarts !== 'undefined'")
                    print(f"    echarts loaded: {has_echarts}")
                    if not has_echarts:
                        # Try waiting
                        print(f"    Waiting for echarts...")
                        try:
                            iframe.wait_for_function("typeof echarts !== 'undefined'", timeout=20000)
                            print(f"    echarts loaded after wait!")
                        except:
                            print(f"    echarts FAILED to load within 20s")
                            # Check if CDN loaded
                            scripts_loaded = iframe.evaluate("""
                                () => {
                                    const scripts = document.querySelectorAll('script[src]');
                                    return Array.from(scripts).map(s => ({src: s.src, loaded: !s.onerror}));
                                }
                            """)
                            print(f"    scripts: {scripts_loaded}")
                            continue
                    
                    result = iframe.evaluate(_resize_js)
                    print(f"    resize result: {result}")
                    
                    # Check canvas pixel data
                    has_content = iframe.evaluate("""
                        () => {
                            const canvas = document.querySelector('canvas');
                            if (!canvas) return {error: 'no canvas'};
                            try {
                                const ctx = canvas.getContext('2d');
                                const data = ctx.getImageData(0, 0, 10, 10).data;
                                const non_transparent = Array.from(data).filter((v, i) => i % 4 === 3 && v > 0).length;
                                return {
                                    width: canvas.width,
                                    height: canvas.height,
                                    non_transparent_10x10: non_transparent,
                                    total_pixels_10x10: 100,
                                };
                            } catch(e) {
                                return {error: e.message};
                            }
                        }
                    """)
                    print(f"    canvas content check: {has_content}")
                    
                except Exception as e:
                    print(f"    ERROR: {e}")
            
            # Also check inline ECharts
            print(f"\n[6] Checking inline ECharts...")
            has_inline = page.evaluate("typeof echarts !== 'undefined'")
            print(f"  Inline echarts: {has_inline}")
            
            # Freeze 100vh
            print(f"\n[7] Freezing 100vh elements...")
            page.evaluate("""
                () => {
                    const vh = window.innerHeight;
                    document.querySelectorAll('*').forEach(el => {
                        const cs = window.getComputedStyle(el);
                        if (parseInt(cs.height) === vh) {
                            el.style.setProperty('height', 'auto', 'important');
                            el.style.setProperty('min-height', vh + 'px', 'important');
                        }
                    });
                }
            """)
            
            # Expand viewport
            print(f"\n[8] Expanding viewport...")
            page_height = page.evaluate("document.body.scrollHeight")
            new_height = min(page_height + 100, 16384)
            print(f"  New viewport: 1280x{new_height}")
            page.set_viewport_size({"width": 1280, "height": new_height})
            page.wait_for_timeout(2000)
            
            # Re-resize ECharts
            print(f"\n[9] Re-resizing ECharts after viewport change...")
            for iframe in chart_frames:
                try:
                    result = iframe.evaluate(_resize_js)
                    print(f"  {iframe.url[:50]}: {result}")
                    
                    # Check canvas again after resize
                    has_content = iframe.evaluate("""
                        () => {
                            const canvas = document.querySelector('canvas');
                            if (!canvas) return {error: 'no canvas after resize'};
                            try {
                                const ctx = canvas.getContext('2d');
                                const mid_x = Math.floor(canvas.width / 2);
                                const mid_y = Math.floor(canvas.height / 2);
                                const pixel = ctx.getImageData(mid_x, mid_y, 1, 1).data;
                                return {
                                    width: canvas.width, height: canvas.height,
                                    center_pixel: [pixel[0], pixel[1], pixel[2], pixel[3]],
                                    is_bg_gray: pixel[0] === pixel[1] && pixel[1] === pixel[2] && pixel[0] > 200,
                                };
                            } catch(e) {
                                return {error: e.message};
                            }
                        }
                    """)
                    print(f"  canvas after resize: {has_content}")
                except Exception as e:
                    print(f"  ERROR: {e}")
            
            # Convert canvas to img
            print(f"\n[10] Converting canvas to img (safety net)...")
            for iframe in chart_frames:
                try:
                    result = iframe.evaluate("""
                        () => {
                            const canvas = document.querySelector('canvas');
                            if (!canvas) return {error: 'no canvas'};
                            try {
                                const dataUrl = canvas.toDataURL('image/png');
                                const hasData = dataUrl.length > 1000;
                                const img = document.createElement('img');
                                img.src = dataUrl;
                                img.style.width = '100%';
                                img.style.height = '100%';
                                img.style.objectFit = 'contain';
                                canvas.parentNode.replaceChild(img, canvas);
                                return {success: true, dataUrl_len: dataUrl.length};
                            } catch(e) {
                                return {error: e.message};
                            }
                        }
                    """)
                    print(f"  {iframe.url[:50]}: {result}")
                except Exception as e:
                    print(f"  ERROR: {e}")
            
            page.wait_for_timeout(500)
            
            # Take screenshot
            print(f"\n[11] Taking screenshot...")
            page.screenshot(path="outputs/pwg_15_v7/010/screenshot_debug.jpg", full_page=False)
            print(f"  Saved screenshot_debug.jpg")
            
            # Verify
            from PIL import Image
            import numpy as np
            img = Image.open("outputs/pwg_15_v7/010/screenshot_debug.jpg")
            arr = np.array(img)
            print(f"  Screenshot size: {img.size}")
            # Check the ECharts area specifically
            for i in range(0, arr.shape[0], 640):
                end = min(i+640, arr.shape[0])
                section = arr[i:end]
                colors = len(np.unique(section.reshape(-1, section.shape[-1]), axis=0))
                print(f"  y={i}-{end}: {colors} colors")
            
            browser.close()
    finally:
        server.terminate()

if __name__ == "__main__":
    debug()
