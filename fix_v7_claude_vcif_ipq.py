#!/usr/bin/env python3
"""Re-evaluate missing VCIF and IPQ scores for v7 Claude evaluation."""
import json
import os
import sys
import time
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(__file__))

from evaluate_v6_claude import (
    eval_vcif, eval_ipq, parse_int_score,
    call_multimodal, call_api
)

BENCHMARK_PATH = "../ProductWebGen-main/ProductWebGen_benchmark_15_v7.json"
INFERENCE_DIR = "outputs/pwg_15_v7"
OUTPUT_DIR = "outputs/pwg_15_v7_eval_claude"

# Samples missing VCIF (all except 101 and 103)
VCIF_MISSING = [10, 11, 17, 21, 100, 106, 107, 110, 113, 117, 122, 148, 220]

# Samples missing IPQ (113, 148, 220)
IPQ_MISSING = [113, 148, 220]

def main():
    # Load benchmark
    with open(BENCHMARK_PATH) as f:
        benchmark = json.load(f)
    benchmark_map = {item["index"]: item for item in benchmark}

    # Load existing results
    vcif_path = os.path.join(OUTPUT_DIR, "VCIF_result.json")
    ipq_path = os.path.join(OUTPUT_DIR, "IPQ_result.json")
    eval_path = os.path.join(OUTPUT_DIR, "eval_result_claude_v6.json")

    with open(vcif_path) as f:
        vcif_data = json.load(f)
    with open(ipq_path) as f:
        ipq_data = json.load(f)
    with open(eval_path) as f:
        eval_data = json.load(f)

    print(f"=== Fixing VCIF ({len(VCIF_MISSING)} missing) and IPQ ({len(IPQ_MISSING)} missing) ===")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")

    # === Fix VCIF ===
    print("=== VCIF Re-evaluation ===")
    for idx in VCIF_MISSING:
        item = benchmark_map.get(idx)
        if not item:
            print(f"  [{idx:03d}] SKIP: not in benchmark")
            continue

        vci_type = item.get("visual_content_instruction_type", "")
        vci_instruction = item.get("visual_content_instruction", "")
        project_dir = os.path.join(INFERENCE_DIR, f"{idx:03d}")

        src_dir = os.path.join(project_dir, "source_images")
        src_images = sorted([os.path.join(src_dir, f) for f in os.listdir(src_dir)
                            if f.lower().endswith((".jpg", ".jpeg", ".png"))]) if os.path.exists(src_dir) else []

        assets_dir = os.path.join(project_dir, "assets")
        gen_images = sorted([os.path.join(assets_dir, f) for f in os.listdir(assets_dir)
                            if f.lower().endswith((".jpg", ".jpeg", ".png"))]) if os.path.exists(assets_dir) else []

        if not vci_type or not vci_instruction or not src_images or not gen_images:
            print(f"  [{idx:03d}] SKIP: missing data (type={vci_type}, src={len(src_images)}, gen={len(gen_images)})")
            continue

        print(f"  [{idx:03d}] VCIF (type={vci_type})...", end=" ", flush=True)
        score, response = eval_vcif(src_images[0], gen_images, vci_type, vci_instruction)
        print(f"=> {score}")

        # Update VCIF_result.json
        vcif_data["detailed_scores"] = [s for s in vcif_data["detailed_scores"] if s["index"] != idx]
        vcif_data["detailed_scores"].append({"index": idx, "score": score, "type": vci_type})
        vcif_data["detailed_scores"].sort(key=lambda x: x["index"])

        # Update eval_result_claude_v6.json
        key = str(idx)
        if key in eval_data:
            eval_data[key]["vcif"] = {"score": score, "type": vci_type, "instruction": vci_instruction}

        # Recalculate average
        valid_scores = [s["score"] for s in vcif_data["detailed_scores"] if s.get("score") is not None]
        vcif_data["average_score"] = round(sum(valid_scores) / len(valid_scores), 2) if valid_scores else None

        # Save incrementally
        with open(vcif_path, "w") as f:
            json.dump(vcif_data, f, indent=2, ensure_ascii=False)
        with open(eval_path, "w") as f:
            json.dump(eval_data, f, indent=2, ensure_ascii=False)

        time.sleep(1)

    # === Fix IPQ ===
    print("\n=== IPQ Re-evaluation ===")
    for idx in IPQ_MISSING:
        project_dir = os.path.join(INFERENCE_DIR, f"{idx:03d}")
        assets_dir = os.path.join(project_dir, "assets")
        gen_images = sorted([os.path.join(assets_dir, f) for f in os.listdir(assets_dir)
                            if f.lower().endswith((".jpg", ".jpeg", ".png"))]) if os.path.exists(assets_dir) else []

        if not gen_images:
            print(f"  [{idx:03d}] SKIP: no generated images")
            continue

        print(f"  [{idx:03d}] IPQ ({len(gen_images)} images)...", flush=True)
        ipq_avg, ipq_scores = eval_ipq(gen_images)
        print(f"  [{idx:03d}] => IPQ = {ipq_avg} (images: {len(ipq_scores) if ipq_scores else 0})")

        # Update IPQ_result.json
        ipq_data["detailed_scores"] = [s for s in ipq_data["detailed_scores"] if s["index"] != idx]
        if ipq_avg is not None:
            ipq_data["detailed_scores"].append({"index": idx, "score": ipq_avg, "per_image": ipq_scores})
        ipq_data["detailed_scores"].sort(key=lambda x: x["index"])

        # Update eval_result_claude_v6.json
        key = str(idx)
        if key in eval_data:
            eval_data[key]["ipq"] = {"average_score": ipq_avg, "per_image_scores": ipq_scores}

        # Recalculate average
        valid_scores = [s["score"] for s in ipq_data["detailed_scores"] if s.get("score") is not None]
        ipq_data["average_score"] = round(sum(valid_scores) / len(valid_scores), 2) if valid_scores else None

        # Save incrementally
        with open(ipq_path, "w") as f:
            json.dump(ipq_data, f, indent=2, ensure_ascii=False)
        with open(eval_path, "w") as f:
            json.dump(eval_data, f, indent=2, ensure_ascii=False)

        time.sleep(1)

    # === Update summary ===
    print("\n=== Updating summary ===")
    summary_path = os.path.join(OUTPUT_DIR, "summary.json")
    with open(summary_path) as f:
        summary = json.load(f)

    # Recalculate VCIF avg
    vcif_valid = [s["score"] for s in vcif_data["detailed_scores"] if s.get("score") is not None]
    summary["VCIF_avg"] = round(sum(vcif_valid) / len(vcif_valid), 2) if vcif_valid else None

    # Recalculate IPQ avg
    ipq_valid = [s["score"] for s in ipq_data["detailed_scores"] if s.get("score") is not None]
    summary["IPQ_avg"] = round(sum(ipq_valid) / len(ipq_valid), 2) if ipq_valid else None

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\n=== Done ===")
    print(f"VCIF: {len(vcif_valid)}/15 samples, avg={summary['VCIF_avg']}")
    print(f"IPQ: {len(ipq_valid)}/15 samples, avg={summary['IPQ_avg']}")

if __name__ == "__main__":
    main()
