#!/usr/bin/env python3
"""
Re-evaluate WIF instructions that were truncated/misjudged due to the parsing bug.
Reads HTML from checkpoint directories, re-runs WIF for affected instructions,
updates eval_result_r{0-3}.json, recalculates composite_score,
and updates reflection_log.json + reflection_result.json.
"""
import json
import os
import re
import time
import sys

# Import from evaluate_baseline (with the fix applied)
from evaluate_baseline import call_text, WIF_PROMPT

# ============================================================
# Config
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs", "pwg_15_v2_reflection")
EVAL_DIR = os.path.join(OUTPUT_DIR, "reflection_eval")
DATASET_PATH = os.path.join(BASE_DIR, "..", "ProductWebGen-main", "ProductWebGen_benchmark_15_v2.json")

# All 26 definitely-truncated instructions (round, sample, instruction_idx)
# 22 with "fully followed" + 4 suspicious
TRUNCATED = [
    # 22 clear misjudgments (reason="fully followed", passed=False)
    (0, "11", 0), (0, "11", 1), (0, "11", 2),
    (0, "17", 2),
    (0, "105", 0),
    (1, "10", 0), (1, "10", 1),
    (1, "11", 1), (1, "11", 2),
    (1, "117", 2),
    (1, "100", 0),
    (2, "10", 1),
    (2, "21", 0),
    (2, "25", 0),
    (3, "148", 0), (3, "148", 1),
    (3, "11", 2),
    (3, "10", 1),
    (3, "101", 0), (3, "101", 1), (3, "101", 2),
    (3, "117", 2),
    # 4 suspicious (truncated, unclear intent)
    (0, "25", 2),
    (1, "10", 2),
    (1, "25", 2),
    (3, "105", 0),
]


def eval_single_wif(html_code, instruction):
    """Re-evaluate a single WIF instruction with the fixed parsing logic."""
    prompt = WIF_PROMPT.format(instruction=instruction, html_code=html_code)
    passed = None
    reason = ""
    response = None
    attempt = 0
    while passed is None:
        attempt += 1
        response = call_text(prompt, max_tokens=256)
        if response:
            r = response.strip().lower()
            followed_match = re.search(r'followed:\s*(yes|no)', r)
            if followed_match:
                passed = followed_match.group(1) == "yes"
            else:
                if "yes" in r and "no" not in r:
                    passed = True
                elif "no" in r and "yes" not in r:
                    passed = False
                elif "yes" in r and "no" in r:
                    passed = r.startswith("yes")
                else:
                    # Neither yes nor no — truncated, retry
                    passed = None
            reason_match = re.search(r'reason:\s*(.+?)(?:\n|$)', response, re.IGNORECASE)
            if reason_match:
                reason = reason_match.group(1).strip()
        if passed is None:
            print(f"      [WIF FIX] parse failed (attempt={attempt}), retrying...")
            time.sleep(3)
    return {"instruction": instruction, "passed": passed, "reason": reason,
            "raw": response[:100] if response else ""}


def load_html(round_num, sample_id):
    """Load HTML from checkpoint directory."""
    sample_dir = os.path.join(OUTPUT_DIR, sample_id.zfill(3))
    ckpt_dir = os.path.join(sample_dir, ".reflection_checkpoints", f"r{round_num}")
    html_path = os.path.join(ckpt_dir, "main.html")
    if not os.path.exists(html_path):
        # Fallback: for R0, the main.html in the sample dir might be the R0 version
        # (but it could have been overwritten by later rounds)
        print(f"  [WARN] Checkpoint HTML not found: {html_path}")
        return None
    with open(html_path, "r", encoding="utf-8") as f:
        return f.read()


def load_instructions(sample_id):
    """Load user_instructions from the dataset."""
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        ds = json.load(f)
    for item in ds:
        if str(item["index"]) == sample_id:
            return item.get("user_instructions", [])
    return []


def calc_composite(sample):
    """Calculate composite_score following the same formula as run_v1_reflection.py composite_score()."""
    wif_data = sample.get("wif", {})
    if wif_data.get("passed") is not None and wif_data.get("total"):
        wif_pass_rate = wif_data["passed"] / wif_data["total"]
    else:
        wif_pass_rate = 0.0
    wca = (sample.get("wca") or 0) / 10.0
    wdq_avg = sample.get("wdq", {}).get("average_score") or 0
    wdq = wdq_avg / 10.0
    vcif = (sample.get("vcif", {}).get("score") or 0) / 10.0
    ipq = (sample.get("ipq", {}).get("average_score") or 0) / 10.0
    return (wif_pass_rate + wca + wdq + vcif + ipq) / 5.0


def main():
    # Group by (round, sample) to avoid reloading HTML/instructions
    from collections import defaultdict
    by_round_sample = defaultdict(list)
    for r, s, i in TRUNCATED:
        by_round_sample[(r, s)].append(i)

    print(f"=" * 80)
    print(f"WIF 截断误判修正脚本")
    print(f"=" * 80)
    print(f"待修正指令数: {len(TRUNCATED)}")
    print(f"涉及 (轮次,样本) 对: {len(by_round_sample)}")
    print()

    # Load all eval result files
    eval_results = {}
    for r in range(4):
        path = os.path.join(EVAL_DIR, f"eval_result_r{r}.json")
        with open(path, "r", encoding="utf-8") as f:
            eval_results[r] = json.load(f)
        print(f"  已加载 eval_result_r{r}.json ({len(eval_results[r])} samples)")

    # Re-evaluate each truncated instruction
    changes = []  # (round, sample, instr_idx, old_passed, new_passed, old_reason, new_reason)

    for (round_num, sample_id), instr_indices in sorted(by_round_sample.items()):
        print(f"\n--- R{round_num} 样本 {sample_id} (指令 {instr_indices}) ---")
        html = load_html(round_num, sample_id)
        if html is None:
            print(f"  跳过: HTML 未找到")
            continue
        instructions = load_instructions(sample_id)
        if not instructions:
            print(f"  跳过: 指令未找到")
            continue

        for idx in instr_indices:
            instr = instructions[idx]
            old_detail = eval_results[round_num][sample_id]["wif"]["details"][idx]
            old_passed = old_detail["passed"]
            old_reason = old_detail.get("reason", "")

            print(f"  指令 {idx}: '{instr[:60]}...'")
            print(f"    旧: passed={old_passed}, reason='{old_reason[:50]}'")

            new_result = eval_single_wif(html, instr)
            new_passed = new_result["passed"]
            new_reason = new_result["reason"]

            print(f"    新: passed={new_passed}, reason='{new_reason[:50]}'")
            print(f"    raw: {repr(new_result['raw'][:80])}")

            if old_passed != new_passed:
                print(f"    >>> 变更: {old_passed} -> {new_passed}")
            else:
                print(f"    >>> 无变更 (still {new_passed})")

            changes.append((round_num, sample_id, idx, old_passed, new_passed,
                           old_reason, new_reason))

            # Update the eval result
            eval_results[round_num][sample_id]["wif"]["details"][idx] = new_result

            time.sleep(0.5)

    # Recalculate WIF score and composite_score for affected samples
    print(f"\n{'=' * 80}")
    print("重新计算 WIF 分数和 composite_score")
    print(f"{'=' * 80}")

    affected_samples = set()
    for r, s, i in TRUNCATED:
        affected_samples.add((r, s))

    for round_num, sample_id in sorted(affected_samples):
        sample = eval_results[round_num][sample_id]
        wif = sample["wif"]
        details = wif["details"]
        passed_count = sum(1 for d in details if d["passed"])
        total = len(details)
        wif_score = round(passed_count / total * 10, 2) if total > 0 else 0

        old_wif_score = wif["score"]
        old_passed = wif["passed"]
        wif["score"] = wif_score
        wif["passed"] = passed_count

        # Recalculate composite_score
        new_composite = calc_composite(sample)
        old_composite = sample.get("composite_score", None)
        sample["composite_score"] = new_composite

        print(f"  R{round_num} 样本{sample_id}: WIF {old_wif_score}->{wif_score} ({old_passed}->{passed_count}/{total}), Composite {old_composite}->{new_composite}")

    # Save updated eval results
    print(f"\n{'=' * 80}")
    print("保存修正后的评估结果")
    print(f"{'=' * 80}")

    for r in range(4):
        path = os.path.join(EVAL_DIR, f"eval_result_r{r}.json")
        # Backup original
        backup_path = os.path.join(EVAL_DIR, f"eval_result_r{r}.json.bak")
        if not os.path.exists(backup_path):
            with open(path, "r", encoding="utf-8") as f:
                backup = f.read()
            with open(backup_path, "w", encoding="utf-8") as f:
                f.write(backup)
            print(f"  备份: eval_result_r{r}.json -> eval_result_r{r}.json.bak")

        with open(path, "w", encoding="utf-8") as f:
            json.dump(eval_results[r], f, indent=2, ensure_ascii=False)
        print(f"  已保存: eval_result_r{r}.json")

    # Print summary
    print(f"\n{'=' * 80}")
    print("修正总结")
    print(f"{'=' * 80}")
    changed_count = sum(1 for c in changes if c[3] != c[4])
    unchanged_count = len(changes) - changed_count
    print(f"  总修正指令数: {len(changes)}")
    print(f"  passed 发生变更: {changed_count}")
    print(f"  passed 未变更: {unchanged_count}")
    print()

    for r, s, i, old_p, new_p, old_r, new_r in changes:
        if old_p != new_p:
            print(f"  R{r} 样本{s} 指令{i}: {old_p} -> {new_p}")
            print(f"    旧reason: {old_r[:60]}")
            print(f"    新reason: {new_r[:60]}")

    return changes, eval_results


if __name__ == "__main__":
    main()
