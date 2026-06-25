#!/usr/bin/env python3
"""Batch copy source images and generate screenshots for v1 samples."""
import os
import sys
import shutil
import json
from pathlib import Path
from playwright.sync_api import sync_playwright

BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "outputs" / "pwg_15_v1"
SOURCE_IMG_DIR = BASE_DIR.parent / "ProductWebGen-main" / "source_images"
DATASET_PATH = BASE_DIR / "datasets" / "pwg_15_dataset.jsonl"

def copy_source_images():
    """Copy source images to each sample's source_images/ directory."""
    with open(DATASET_PATH) as f:
        for line in f:
            d = json.loads(line)
            fid = d["file_id"]
            inp = d.get("input", "")
            # Extract source image filename
            if "source_images/" in inp:
                src_name = inp.split("source_images/")[1].split("]")[0]
            else:
                continue

            src_path = SOURCE_IMG_DIR / src_name
            dest_dir = OUTPUT_DIR / fid / "source_images"
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_path = dest_dir / src_name

            if not src_path.exists():
                print(f"  [WARN] Source image not found: {src_path}")
                continue
            if not dest_path.exists():
                shutil.copy2(src_path, dest_path)
                print(f"  Copied {src_name} -> {fid}/source_images/")
            else:
                print(f"  Already exists: {fid}/source_images/{src_name}")

def generate_screenshot(html_path, screenshot_path):
    """Generate screenshot using Playwright with JS opacity fix."""
    if os.path.exists(screenshot_path):
        return True
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.goto(f"file://{os.path.abspath(html_path)}", wait_until="load", timeout=30000)
            page.wait_for_timeout(2000)
            # Inject JS to reveal hidden elements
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
            page.screenshot(path=screenshot_path, full_page=True)
            browser.close()
        return True
    except Exception as e:
        print(f"  [ERROR] Screenshot failed: {e}")
        return False

def main():
    print("=== Step 1: Copy source images ===")
    copy_source_images()

    print("\n=== Step 2: Generate screenshots ===")
    sample_dirs = sorted([d for d in OUTPUT_DIR.iterdir() if d.is_dir()])
    success = 0
    failed = 0
    for d in sample_dirs:
        fid = d.name
        html_path = d / "main.html"
        screenshot_path = d / "screenshot.jpg"
        if not html_path.exists():
            print(f"  [SKIP] {fid}: main.html not found")
            failed += 1
            continue
        if screenshot_path.exists():
            print(f"  [EXISTS] {fid}: screenshot.jpg already exists")
            success += 1
            continue
        print(f"  [{fid}] Generating screenshot...")
        if generate_screenshot(str(html_path), str(screenshot_path)):
            print(f"  [{fid}] OK")
            success += 1
        else:
            print(f"  [{fid}] FAILED")
            failed += 1

    print(f"\n=== Done: {success} success, {failed} failed ===")

if __name__ == "__main__":
    main()
