#!/usr/bin/env python3
"""
测试 routify 是否支持 /images/edits 端点。

测试流程：
1. 调用 /images/generations 生成一张基准图（验证 API 密钥有效）
2. 调用 /images/edits 以基准图为参考做编辑（验证 edit 端点是否可用）
"""

import requests
import base64
import os
import sys
import time

# === 配置 ===
ROUTIFY_BASE = "https://routify.alibaba-inc.com/protocol/openai/v1"
API_KEY = os.getenv("OPENAI_IMAGE_API_KEY", "sk-9eba1adb38fa4cb1af5dca05f58f8472")
MODEL = os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-2")

# 测试用的参考图（已有的生成图）
REFERENCE_IMAGE = "/Users/fuje/benchmark_v4_test/MM-WebAgent-main/outputs/pwg_15_v6/010/assets/tee_midnight_black.png"

HEADERS = {
    "Authorization": f"Bearer {API_KEY}",
}


def test_generations():
    """测试1: /images/generations — 验证 API 密钥和模型可用"""
    print("=" * 60)
    print("测试1: /images/generations（文生图）")
    print("=" * 60)
    print(f"  URL: {ROUTIFY_BASE}/images/generations")
    print(f"  Model: {MODEL}")
    print()

    payload = {
        "model": MODEL,
        "prompt": "A simple white t-shirt on a plain gray background, product photography",
        "size": "1024x1024",
        "n": 1,
        "response_format": "b64_json",
    }

    try:
        print("  发送请求中...")
        start = time.time()
        resp = requests.post(
            f"{ROUTIFY_BASE}/images/generations",
            headers={**HEADERS, "Content-Type": "application/json"},
            json=payload,
            timeout=120,
        )
        elapsed = time.time() - start

        print(f"  HTTP Status: {resp.status_code}")
        print(f"  耗时: {elapsed:.1f}s")

        if resp.status_code == 200:
            data = resp.json()
            if "data" in data and len(data["data"]) > 0:
                img_b64 = data["data"][0].get("b64_json")
                if img_b64:
                    img_bytes = base64.b64decode(img_b64)
                    out_path = "/tmp/test_generation.png"
                    with open(out_path, "wb") as f:
                        f.write(img_bytes)
                    print(f"  ✅ 生成成功！保存到: {out_path} ({len(img_bytes)} bytes)")
                    return out_path
                else:
                    print(f"  ⚠️ 响应中无 b64_json: {str(data)[:200]}")
            else:
                print(f"  ⚠️ 响应格式异常: {str(data)[:200]}")
        else:
            print(f"  ❌ 请求失败: {resp.status_code}")
            print(f"  响应: {resp.text[:500]}")

        return None
    except Exception as e:
        print(f"  ❌ 异常: {e}")
        return None


def test_edits(reference_path):
    """测试2: /images/edits — 以参考图为基础做编辑"""
    print()
    print("=" * 60)
    print("测试2: /images/edits（图片编辑）")
    print("=" * 60)
    print(f"  URL: {ROUTIFY_BASE}/images/edits")
    print(f"  Model: {MODEL}")
    print(f"  参考图: {reference_path}")
    print()

    if not os.path.exists(reference_path):
        print(f"  ❌ 参考图不存在: {reference_path}")
        return None

    # multipart/form-data 上传
    try:
        print("  发送请求中...")
        start = time.time()
        with open(reference_path, "rb") as img_file:
            files = {
                "image": ("reference.png", img_file, "image/png"),
            }
            data = {
                "model": MODEL,
                "prompt": "Change the t-shirt color from black to bright red. Keep the same model, same pose, same background, same lighting. Only change the t-shirt color.",
                "size": "1024x1024",
                "n": "1",
                "response_format": "b64_json",
            }
            resp = requests.post(
                f"{ROUTIFY_BASE}/images/edits",
                headers=HEADERS,  # 不设 Content-Type，requests 自动加 multipart boundary
                files=files,
                data=data,
                timeout=180,
            )
        elapsed = time.time() - start

        print(f"  HTTP Status: {resp.status_code}")
        print(f"  耗时: {elapsed:.1f}s")

        if resp.status_code == 200:
            resp_data = resp.json()
            if "data" in resp_data and len(resp_data["data"]) > 0:
                img_b64 = resp_data["data"][0].get("b64_json")
                if img_b64:
                    img_bytes = base64.b64decode(img_b64)
                    out_path = "/tmp/test_edit.png"
                    with open(out_path, "wb") as f:
                        f.write(img_bytes)
                    print(f"  ✅ 编辑成功！保存到: {out_path} ({len(img_bytes)} bytes)")
                    return out_path
                else:
                    print(f"  ⚠️ 响应中无 b64_json: {str(resp_data)[:200]}")
            else:
                print(f"  ⚠️ 响应格式异常: {str(resp_data)[:200]}")
        else:
            print(f"  ❌ 请求失败: {resp.status_code}")
            print(f"  响应: {resp.text[:500]}")

        return None
    except Exception as e:
        print(f"  ❌ 异常: {e}")
        return None


def test_edits_with_mask(reference_path):
    """测试3: /images/edits + mask — 带遮罩的编辑（只改 T 恤区域）"""
    print()
    print("=" * 60)
    print("测试3: /images/edits + mask（带遮罩编辑）")
    print("=" * 60)
    print(f"  URL: {ROUTIFY_BASE}/images/edits")
    print(f"  Model: {MODEL}")
    print(f"  参考图: {reference_path}")
    print()

    if not os.path.exists(reference_path):
        print(f"  ❌ 参考图不存在: {reference_path}")
        return None

    # 创建一个简单的 mask（全白 = 全图可编辑）
    # 实际使用时应该只遮住 T 恤区域
    try:
        from PIL import Image, ImageDraw
        mask = Image.new("RGBA", (1024, 1024), (0, 0, 0, 0))
        draw = ImageDraw.Draw(mask)
        # 粗略遮住上半身（T 恤区域）
        draw.rectangle([200, 200, 824, 600], fill=(255, 255, 255, 255))
        mask_path = "/tmp/test_mask.png"
        mask.save(mask_path)
        print(f"  Mask 已创建: {mask_path}")
    except ImportError:
        print("  ⚠️ PIL 未安装，跳过 mask 测试")
        return None

    try:
        print("  发送请求中...")
        start = time.time()
        with open(reference_path, "rb") as img_file, open(mask_path, "rb") as mask_file:
            files = {
                "image": ("reference.png", img_file, "image/png"),
                "mask": ("mask.png", mask_file, "image/png"),
            }
            data = {
                "model": MODEL,
                "prompt": "Change the t-shirt color to bright red. Keep everything else identical.",
                "size": "1024x1024",
                "n": "1",
                "response_format": "b64_json",
            }
            resp = requests.post(
                f"{ROUTIFY_BASE}/images/edits",
                headers=HEADERS,
                files=files,
                data=data,
                timeout=180,
            )
        elapsed = time.time() - start

        print(f"  HTTP Status: {resp.status_code}")
        print(f"  耗时: {elapsed:.1f}s")

        if resp.status_code == 200:
            resp_data = resp.json()
            if "data" in resp_data and len(resp_data["data"]) > 0:
                img_b64 = resp_data["data"][0].get("b64_json")
                if img_b64:
                    img_bytes = base64.b64decode(img_b64)
                    out_path = "/tmp/test_edit_masked.png"
                    with open(out_path, "wb") as f:
                        f.write(img_bytes)
                    print(f"  ✅ 带遮罩编辑成功！保存到: {out_path} ({len(img_bytes)} bytes)")
                    return out_path
                else:
                    print(f"  ⚠️ 响应中无 b64_json: {str(resp_data)[:200]}")
            else:
                print(f"  ⚠️ 响应格式异常: {str(resp_data)[:200]}")
        else:
            print(f"  ❌ 请求失败: {resp.status_code}")
            print(f"  响应: {resp.text[:500]}")

        return None
    except Exception as e:
        print(f"  ❌ 异常: {e}")
        return None


if __name__ == "__main__":
    print()
    print("╔══════════════════════════════════════════════════════════╗")
    print("║   routify /images/edits 支持性测试                        ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print()

    # 测试1: 文生图（验证 API 密钥）
    gen_path = test_generations()

    # 测试2: 图片编辑（无 mask）
    edit_path = test_edits(REFERENCE_IMAGE)

    # 测试3: 图片编辑（带 mask）
    masked_path = test_edits_with_mask(REFERENCE_IMAGE)

    # 汇总
    print()
    print("=" * 60)
    print("测试汇总")
    print("=" * 60)
    print(f"  /images/generations: {'✅ 支持' if gen_path else '❌ 不支持/失败'}")
    print(f"  /images/edits (无mask): {'✅ 支持' if edit_path else '❌ 不支持/失败'}")
    print(f"  /images/edits (带mask): {'✅ 支持' if masked_path else '❌ 不支持/失败'}")
    print()

    if gen_path and edit_path:
        print("→ routify 支持 edit API，可以实施'首图生成 + 后续编辑'方案")
    elif gen_path and not edit_path:
        print("→ routify 不支持 edit API，需要换用其他方案")
    elif not gen_path:
        print("→ routify API 密钥可能失效，请先检查 API Key")
