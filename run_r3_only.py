"""
单独运行 R3 反思 + 评估（R0-R2 已完成，结果从 checkpoint 加载）

用法:
  python run_r3_only.py \
    --benchmark_path ../ProductWebGen-main/ProductWebGen_benchmark_15_v7.json \
    --inference_dir outputs/pwg_15_v7 \
    --output_dir outputs/pwg_15_v7/reflection_eval \
    --max_workers 4
"""
import json
import os
import sys
import argparse
import shutil
from datetime import datetime

# 复用原脚本的核心函数
from run_v1_reflection import (
    batch_reflect,
    batch_evaluate,
    composite_score,
    save_checkpoint,
    restore_checkpoint,
    checkpoint_dir,
    get_frozen_images,
)

def main():
    parser = argparse.ArgumentParser(description="R3 Only: reflect + evaluate + best round selection")
    parser.add_argument("--benchmark_path", type=str, required=True)
    parser.add_argument("--inference_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_workers", type=int, default=4)
    parser.add_argument("--start_index", type=int, default=None)
    parser.add_argument("--end_index", type=int, default=None)
    parser.add_argument("--skip_reflect", action="store_true",
                        help="跳过 R3 反思，只跑 R3 评估（用于 R3 反思已完成的情况）")
    args = parser.parse_args()

    # ── 1. 加载数据集 ──
    with open(args.benchmark_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    if args.start_index is not None or args.end_index is not None:
        s = args.start_index or 0
        e = args.end_index or len(dataset)
        dataset = dataset[s:e]
        print(f"Slicing dataset: [{s}:{e}] -> {len(dataset)} samples")

    os.makedirs(args.output_dir, exist_ok=True)

    samples = []
    for item in dataset:
        index = item["index"]
        project_dir = os.path.join(args.inference_dir, str(index).zfill(3))
        if os.path.exists(os.path.join(project_dir, "main.html")):
            samples.append((item, project_dir))
        else:
            print(f"[SKIP] {index}: main.html not found")

    print(f"\n{'='*60}")
    print(f"=== R3 Only: Reflection + Evaluation ===")
    print(f"{'='*60}")
    print(f"Samples: {len(samples)}")
    print(f"Workers: {args.max_workers}")
    print(f"Skip reflect: {args.skip_reflect}")
    print(f"Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"{'='*60}")

    # ── 2. 加载 R0-R2 评估结果 ──
    all_rounds_eval = {}
    for rid in range(3):  # R0, R1, R2
        path = os.path.join(args.output_dir, f"eval_result_r{rid}.json")
        if not os.path.exists(path):
            print(f"[ERROR] Missing {path}, cannot proceed without R{rid} results")
            sys.exit(1)
        with open(path, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        all_rounds_eval[rid] = {int(k): v for k, v in loaded.items()}
        print(f"  [LOAD] R{rid}: {len(all_rounds_eval[rid])} eval results from {path}")

    # ── 3. R3 反思 ──
    round_id = 3
    if args.skip_reflect:
        print(f"\n{'='*60}")
        print(f"[SKIP] R3 Reflection (--skip_reflect)")
        print(f"{'='*60}")
        reflect_results = {}
        # 加载 reflect checkpoint 如果存在
        ckpt_path = os.path.join(args.output_dir, f"reflect_checkpoint_r{round_id}.json")
        if os.path.exists(ckpt_path):
            with open(ckpt_path, "r", encoding="utf-8") as f:
                reflect_results = {int(k): v for k, v in json.load(f).items()}
            print(f"  Loaded {len(reflect_results)} reflect results from checkpoint")
    else:
        print(f"\n{'='*60}")
        print(f"Round 3: Reflection (self-check driven, {args.max_workers} workers)")
        print(f"{'='*60}")
        reflect_results = batch_reflect(samples, args.max_workers, args.output_dir, round_id)

    # ── 4. 保存 R3 文件 checkpoint（用于 Best Round Selection 恢复）──
    print(f"\n  Saving R3 file checkpoints...")
    for item, project_dir in samples:
        save_checkpoint(project_dir, round_id)
    print(f"  R3 file checkpoints saved for {len(samples)} samples")

    # ── 5. R3 评估 ──
    print(f"\n{'='*60}")
    print(f"Round 3: Evaluation ({args.max_workers} workers, incremental save)")
    print(f"{'='*60}")
    eval_r3 = batch_evaluate(samples, args.max_workers, args.output_dir, round_id)
    all_rounds_eval[round_id] = eval_r3

    # ── 6. 构建 reflection_log ──
    reflection_log = []
    # 先从已有日志加载 R0-R2 条目
    log_path = os.path.join(args.output_dir, "reflection_log.json")
    if os.path.exists(log_path):
        with open(log_path, "r", encoding="utf-8") as f:
            old_log = json.load(f)
        reflection_log.extend(old_log)
        print(f"  Loaded {len(old_log)} existing reflection_log entries")

    # 添加 R3 条目
    for item, project_dir in samples:
        index = item["index"]
        cs = composite_score(eval_r3.get(index, {}))
        rr = reflect_results.get(index, {})
        reflection_log.append({
            "index": index, "round": round_id, "composite_score": cs,
            "wca": eval_r3.get(index, {}).get("wca"),
            "wdq": eval_r3.get(index, {}).get("wdq", {}).get("average_score"),
            "wif_score": eval_r3.get(index, {}).get("wif", {}).get("score"),
            "wif_passed": eval_r3.get(index, {}).get("wif", {}).get("passed"),
            "wif_total": eval_r3.get(index, {}).get("wif", {}).get("total"),
            "vcif": eval_r3.get(index, {}).get("vcif", {}).get("score"),
            "ipq": eval_r3.get(index, {}).get("ipq", {}).get("average_score"),
            "html_issues_count": len(rr.get("html_issues", [])),
            "img_issues_count": len(rr.get("img_issues", [])),
            "html_changed": rr.get("html_changed", False),
            "img_changed": rr.get("img_changed", False),
            "frozen_images": sorted(get_frozen_images(project_dir)),
        })
        print(f"  [{index}] Round 3 composite_score = {cs:.4f}")

    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(reflection_log, f, indent=2, ensure_ascii=False)

    # ── 7. Best Round Selection ──
    print(f"\n{'='*60}")
    print(f"Best Round Selection (R0-R3)")
    print(f"{'='*60}")

    best_rounds = {}
    for item, project_dir in samples:
        index = item["index"]
        best_round, best_score = 0, -1
        scores_str = []
        for rid in range(4):  # R0, R1, R2, R3
            eval_r = all_rounds_eval.get(rid, {}).get(index, {})
            cs = composite_score(eval_r)
            scores_str.append(f"R{rid}={cs:.4f}")
            if cs > best_score:
                best_score, best_round = cs, rid
        best_rounds[index] = best_round
        marker = " <-- BEST" if best_round == 3 else ""
        print(f"  [{index}] {' | '.join(scores_str)} => Best: R{best_round} ({best_score:.4f}){marker}")

        # 恢复最佳轮次 checkpoint
        if best_round > 0:
            ckpt = checkpoint_dir(project_dir, best_round)
            if os.path.exists(ckpt):
                restore_checkpoint(project_dir, best_round)
                print(f"    -> Restored R{best_round} checkpoint")
            else:
                print(f"    -> [WARN] R{best_round} checkpoint not found, keeping current files")

    # ── 8. 保存最终结果 ──
    final_result = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "max_rounds": 3,
            "max_workers": args.max_workers,
            "n_samples": len(samples),
        },
        "best_rounds": best_rounds,
        "rounds_eval": {str(k): v for k, v in all_rounds_eval.items()},
    }
    result_path = os.path.join(args.output_dir, "reflection_result.json")
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(final_result, f, indent=2, ensure_ascii=False)

    # ── 9. 汇总 ──
    print(f"\n{'='*60}")
    print(f"=== SUMMARY ===")
    print(f"{'='*60}")
    for rid in range(4):
        scores = []
        for item, _ in samples:
            index = item["index"]
            cs = composite_score(all_rounds_eval.get(rid, {}).get(index, {}))
            scores.append(cs)
        if scores:
            avg = sum(scores) / len(scores)
            print(f"  Round {rid}: avg composite = {avg:.4f} (n={len(scores)})")

    # R0 vs R3 提升
    print(f"\n  R0→R3 improvement per sample:")
    for item, _ in samples:
        index = item["index"]
        r0 = composite_score(all_rounds_eval[0].get(index, {}))
        r3 = composite_score(all_rounds_eval[3].get(index, {}))
        delta = r3 - r0
        best = best_rounds[index]
        print(f"    [{index:>3}] R0={r0:.4f} R3={r3:.4f} Δ={delta:+.4f} best=R{best}")

    best_dist = {}
    for index, br in best_rounds.items():
        best_dist[br] = best_dist.get(br, 0) + 1
    print(f"\n  Best round distribution: {best_dist}")
    print(f"\n  Results: {result_path}")
    print(f"  Log: {log_path}")
    print(f"  Done at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
