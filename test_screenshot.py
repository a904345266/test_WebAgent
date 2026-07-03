#!/usr/bin/env python3
"""Test screenshot generation with 100vh fix"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

_PLAYWRIGHT_TMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".playwright_tmp")
os.makedirs(_PLAYWRIGHT_TMP, exist_ok=True)
os.environ["TMPDIR"] = _PLAYWRIGHT_TMP
os.environ["TMP"] = _PLAYWRIGHT_TMP
os.environ["TEMP"] = _PLAYWRIGHT_TMP

from run_v1_reflection import generate_screenshot

html_path = "outputs/pwg_15_v6_new/010/main.html"
screenshot_path = "outputs/pwg_15_v6_new/010/screenshot.jpg"

print("Generating screenshot...", flush=True)
result = generate_screenshot(html_path, screenshot_path, force=True)
print(f"Result: {result}", flush=True)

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
