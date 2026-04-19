from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from clip_pattern_lab import ClipPatternLab, save_confusion_matrix


def compute_confusion_metrics(confusion_matrix: list[list[int]], labels: list[str]) -> dict:
    matrix = np.array(confusion_matrix, dtype=float)
    true_positive = np.diag(matrix)
    support = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)

    precision = np.divide(
        true_positive,
        np.maximum(predicted, 1.0),
        out=np.zeros_like(true_positive, dtype=float),
        where=predicted > 0,
    )
    recall = np.divide(
        true_positive,
        np.maximum(support, 1.0),
        out=np.zeros_like(true_positive, dtype=float),
        where=support > 0,
    )
    f1 = np.divide(
        2.0 * precision * recall,
        np.maximum(precision + recall, 1e-12),
        out=np.zeros_like(precision, dtype=float),
        where=(precision + recall) > 0,
    )

    per_class = []
    for index, label in enumerate(labels):
        per_class.append(
            {
                "name": label,
                "support": int(support[index]),
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
            }
        )

    observed_mask = support > 0
    if np.any(observed_mask):
        macro_precision = float(np.mean(precision[observed_mask]))
        macro_recall = float(np.mean(recall[observed_mask]))
        macro_f1 = float(np.mean(f1[observed_mask]))
    else:
        macro_precision = float(np.mean(precision)) if len(precision) else 0.0
        macro_recall = float(np.mean(recall)) if len(recall) else 0.0
        macro_f1 = float(np.mean(f1)) if len(f1) else 0.0
    balanced_accuracy = macro_recall

    return {
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_accuracy,
        "per_class": per_class,
    }


def compute_top_k_accuracy(samples: list[dict], k: int) -> float:
    if not samples:
        return 0.0
    hit_count = 0
    for sample in samples:
        top_k_labels = sample.get("top_k_labels", [])[:k]
        if sample.get("true_label") in top_k_labels:
            hit_count += 1
    return float(hit_count / len(samples))


def compute_calibration_metrics(samples: list[dict], bins: int = 15) -> dict:
    if not samples:
        return {"ece": 0.0, "brier_score": 0.0, "nll": 0.0}

    confidences = np.array([float(sample.get("confidence", 0.0)) for sample in samples], dtype=float)
    correctness = np.array(
        [1.0 if sample.get("predicted_label") == sample.get("true_label") else 0.0 for sample in samples],
        dtype=float,
    )
    true_class_probability = np.array(
        [float(sample.get("true_class_probability", 0.0)) for sample in samples],
        dtype=float,
    )
    probability_square_sum = np.array(
        [float(sample.get("probability_square_sum", 0.0)) for sample in samples],
        dtype=float,
    )

    bin_edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for index in range(bins):
        left = bin_edges[index]
        right = bin_edges[index + 1]
        if index == 0:
            mask = (confidences >= left) & (confidences <= right)
        else:
            mask = (confidences > left) & (confidences <= right)
        if not np.any(mask):
            continue
        bin_accuracy = float(np.mean(correctness[mask]))
        bin_confidence = float(np.mean(confidences[mask]))
        bin_weight = float(np.sum(mask) / len(samples))
        ece += abs(bin_accuracy - bin_confidence) * bin_weight

    brier_score = float(
        np.mean(1.0 - 2.0 * true_class_probability + probability_square_sum)
    )
    nll = float(np.mean(-np.log(np.maximum(true_class_probability, 1e-12))))

    return {"ece": ece, "brier_score": brier_score, "nll": nll}


def evaluate_domain_gap(
    lab: ClipPatternLab,
    domain_root: str | Path,
    top_k: int,
) -> dict:
    domain_root_path = Path(domain_root)
    if not domain_root_path.exists():
        raise FileNotFoundError(f"找不到 domain_root: {domain_root_path}")

    domain_items = []
    for domain_dir in sorted(domain_root_path.iterdir()):
        if not domain_dir.is_dir():
            continue
        domain_metrics = lab.evaluate_directory(domain_dir, top_k=top_k)
        if domain_metrics["total_samples"] == 0:
            continue
        domain_items.append(
            {
                "domain": domain_dir.name,
                "samples": int(domain_metrics["total_samples"]),
                "top1_accuracy": float(domain_metrics["accuracy"]),
                "top5_accuracy": compute_top_k_accuracy(domain_metrics["samples"], 5),
            }
        )

    if not domain_items:
        return {
            "domain_metrics": [],
            "domain_gap_top1": 0.0,
            "worst_domain_top1": None,
            "best_domain_top1": None,
        }

    sorted_by_top1 = sorted(domain_items, key=lambda item: item["top1_accuracy"])
    worst_domain = sorted_by_top1[0]
    best_domain = sorted_by_top1[-1]

    return {
        "domain_metrics": domain_items,
        "domain_gap_top1": float(best_domain["top1_accuracy"] - worst_domain["top1_accuracy"]),
        "worst_domain_top1": worst_domain,
        "best_domain_top1": best_domain,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate zero-shot CLIP pattern recognition on a labeled folder."
    )
    parser.add_argument(
        "--input_dir",
        required=True,
        help="带标签的数据目录。每个子目录名应与 pattern_config.json 中的类别名一致。",
    )
    parser.add_argument(
        "--output_dir",
        default="outputs",
        help="结果输出目录。",
    )
    parser.add_argument(
        "--config",
        default="pattern_config.json",
        help="类别与语义轴配置文件。",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=5,
        help="单样本分析时保留的 top-k 结果。",
    )
    parser.add_argument(
        "--ece_bins",
        type=int,
        default=15,
        help="ECE 计算的分桶数量。",
    )
    parser.add_argument(
        "--domain_root",
        default=None,
        help="可选。若给定 Office-Home 根目录（含多个域子目录），会额外计算 Domain Gap。",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    eval_top_k = max(args.top_k, 5)
    lab = ClipPatternLab(config_path=args.config)
    metrics = lab.evaluate_directory(args.input_dir, top_k=eval_top_k)

    confusion_metrics = compute_confusion_metrics(metrics["confusion_matrix"], metrics["labels"])
    top5_accuracy = compute_top_k_accuracy(metrics["samples"], 5)
    topk_accuracy = compute_top_k_accuracy(metrics["samples"], eval_top_k)
    calibration_metrics = compute_calibration_metrics(metrics["samples"], bins=max(2, args.ece_bins))

    advanced_metrics = {
        "top1_accuracy": float(metrics["accuracy"]),
        "top5_accuracy": top5_accuracy,
        f"top{eval_top_k}_accuracy": topk_accuracy,
        "macro_f1": confusion_metrics["macro_f1"],
        "balanced_accuracy": confusion_metrics["balanced_accuracy"],
        "macro_precision": confusion_metrics["macro_precision"],
        "macro_recall": confusion_metrics["macro_recall"],
        "ece": calibration_metrics["ece"],
        "brier_score": calibration_metrics["brier_score"],
        "nll": calibration_metrics["nll"],
    }
    metrics["advanced_metrics"] = advanced_metrics
    metrics["per_class_metrics"] = confusion_metrics["per_class"]

    if args.domain_root:
        metrics["domain_generalization"] = evaluate_domain_gap(
            lab=lab,
            domain_root=args.domain_root,
            top_k=eval_top_k,
        )

    metrics_path = output_dir / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    confusion_path = save_confusion_matrix(
        metrics["confusion_matrix"],
        metrics["labels"],
        output_dir / "confusion_matrix.png",
    )

    print(f"总样本数: {metrics['total_samples']}")
    print(f"Top-1 准确率: {advanced_metrics['top1_accuracy'] * 100:.2f}%")
    print(f"Top-5 准确率: {advanced_metrics['top5_accuracy'] * 100:.2f}%")
    print(f"Macro-F1: {advanced_metrics['macro_f1'] * 100:.2f}%")
    print(f"Balanced Acc: {advanced_metrics['balanced_accuracy'] * 100:.2f}%")
    print(f"ECE: {advanced_metrics['ece']:.4f}")
    print(f"Brier Score: {advanced_metrics['brier_score']:.4f}")
    print(f"NLL: {advanced_metrics['nll']:.4f}")
    performance = metrics.get("performance", {})
    latency = performance.get("latency", {})
    if latency:
        print(
            "延迟(ms): "
            f"mean={latency.get('mean_ms', 0.0):.2f}, "
            f"p95={latency.get('p95_ms', 0.0):.2f}, "
            f"throughput={latency.get('throughput_img_per_sec', 0.0):.2f} img/s"
        )
    gpu_peak_memory_mb = performance.get("gpu_peak_memory_mb")
    if gpu_peak_memory_mb is not None:
        print(f"GPU 峰值显存: {gpu_peak_memory_mb:.2f} MB")
    if args.domain_root and "domain_generalization" in metrics:
        domain_gap = metrics["domain_generalization"]["domain_gap_top1"]
        print(f"Domain Gap (Top-1): {domain_gap * 100:.2f}%")
    print(f"指标文件: {metrics_path}")
    print(f"混淆矩阵: {confusion_path}")


if __name__ == "__main__":
    main()
