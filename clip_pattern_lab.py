from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


plt.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class PatternClass:
    name: str
    prompt: str
    folder_name: str | None = None
    coco_name: str | None = None
    aliases: tuple[str, ...] = ()

    def dataset_names(self) -> tuple[str, ...]:
        names: list[str] = [self.name]
        for candidate in [self.folder_name, self.coco_name, *self.aliases]:
            if candidate and candidate not in names:
                names.append(candidate)
        return tuple(names)


@dataclass(frozen=True)
class SemanticAxis:
    name: str
    positive_prompt: str
    negative_prompt: str
    high_text: str
    low_text: str


def load_config(config_path: str | Path) -> tuple[list[PatternClass], list[SemanticAxis]]:
    config_data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    classes = []
    for item in config_data["classes"]:
        class_item = dict(item)
        class_item["aliases"] = tuple(class_item.get("aliases", ()))
        classes.append(PatternClass(**class_item))
    axes = [SemanticAxis(**item) for item in config_data["axes"]]
    return classes, axes


def choose_device(device: str | None = None) -> str:
    if device:
        return device
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps and mps.is_available():
        return "mps"
    return "cpu"


class ClipPatternLab:
    def __init__(
        self,
        config_path: str | Path = "pattern_config.json",
        model_name: str = "openai/clip-vit-base-patch32",
        device: str | None = None,
    ) -> None:
        self.config_path = str(config_path)
        self.model_name = model_name
        self.device = choose_device(device)
        self.classes, self.axes = load_config(config_path)

        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

        self.class_features = self._encode_text([item.prompt for item in self.classes])
        self.axis_positive_features = self._encode_text(
            [item.positive_prompt for item in self.axes]
        )
        self.axis_negative_features = self._encode_text(
            [item.negative_prompt for item in self.axes]
        )

    @staticmethod
    def _unwrap_feature_output(features: Any) -> torch.Tensor:
        if isinstance(features, torch.Tensor):
            return features
        pooler_output = getattr(features, "pooler_output", None)
        if isinstance(pooler_output, torch.Tensor):
            return pooler_output
        if isinstance(features, tuple):
            for item in reversed(features):
                if isinstance(item, torch.Tensor):
                    return item
        raise TypeError(
            "Unsupported CLIP feature output type: "
            f"{type(features).__name__}. Expected a tensor-like output."
        )

    def _encode_text(self, prompts: list[str]) -> torch.Tensor:
        inputs = self.processor(
            text=prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            features = self.model.get_text_features(**inputs)
            features = self._unwrap_feature_output(features)
        return torch.nn.functional.normalize(features, dim=-1)

    def _encode_image(self, image: Image.Image) -> torch.Tensor:
        image = image.convert("RGB")
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {key: value.to(self.device) for key, value in inputs.items()}
        with torch.inference_mode():
            features = self.model.get_image_features(**inputs)
            features = self._unwrap_feature_output(features)
        return torch.nn.functional.normalize(features, dim=-1)

    def analyze_image(self, image: Image.Image, top_k: int = 5) -> dict[str, Any]:
        top_k = max(1, min(top_k, len(self.classes)))
        image_features = self._encode_image(image)

        class_logits = 100.0 * image_features @ self.class_features.T
        probabilities = torch.softmax(class_logits.squeeze(0), dim=-1).cpu().numpy()
        ranked_indices = np.argsort(-probabilities)

        class_scores: list[dict[str, Any]] = []
        for index in ranked_indices:
            pattern_class = self.classes[int(index)]
            class_scores.append(
                {
                    "name": pattern_class.name,
                    "folder_name": pattern_class.folder_name or pattern_class.name,
                    "coco_name": pattern_class.coco_name,
                    "prompt": pattern_class.prompt,
                    "probability": float(probabilities[int(index)]),
                    "logit": float(class_logits[0, int(index)].item()),
                }
            )

        positive_scores = (
            image_features @ self.axis_positive_features.T
        ).squeeze(0).cpu().numpy()
        negative_scores = (
            image_features @ self.axis_negative_features.T
        ).squeeze(0).cpu().numpy()
        raw_axis_scores = positive_scores - negative_scores

        axis_scores: list[dict[str, Any]] = []
        for index, axis in enumerate(self.axes):
            normalized = 50.0 + 50.0 * math.tanh(float(raw_axis_scores[index]) * 3.0)
            axis_scores.append(
                {
                    "name": axis.name,
                    "positive_prompt": axis.positive_prompt,
                    "negative_prompt": axis.negative_prompt,
                    "positive_similarity": float(positive_scores[index]),
                    "negative_similarity": float(negative_scores[index]),
                    "raw_score": float(raw_axis_scores[index]),
                    "normalized_score": float(np.clip(normalized, 0.0, 100.0)),
                    "interpretation": axis.high_text if normalized >= 50 else axis.low_text,
                }
            )

        dominant_axis = max(
            axis_scores,
            key=lambda item: abs(item["normalized_score"] - 50.0),
        )
        best_match = class_scores[0]

        return {
            "best_match": best_match,
            "top_k": class_scores[:top_k],
            "all_class_scores": class_scores,
            "axis_scores": axis_scores,
            "dominant_axis": dominant_axis,
            "device": self.device,
            "model_name": self.model_name,
        }

    def evaluate_directory(self, input_dir: str | Path, top_k: int = 5) -> dict[str, Any]:
        input_path = Path(input_dir)
        if not input_path.exists():
            raise FileNotFoundError(f"找不到输入目录: {input_path}")

        class_to_index = {item.name: index for index, item in enumerate(self.classes)}
        dataset_name_to_index: dict[str, int] = {}
        for index, item in enumerate(self.classes):
            for dataset_name in item.dataset_names():
                dataset_name_to_index[dataset_name.casefold()] = index

        confusion = np.zeros((len(self.classes), len(self.classes)), dtype=int)
        samples: list[dict[str, Any]] = []
        inference_times_ms: list[float] = []

        using_cuda = self.device == "cuda" and torch.cuda.is_available()
        if using_cuda:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        for class_dir in sorted(input_path.iterdir()):
            dataset_key = class_dir.name.casefold()
            if not class_dir.is_dir() or dataset_key not in dataset_name_to_index:
                continue

            true_index = dataset_name_to_index[dataset_key]
            true_label = self.classes[true_index].name
            for image_path in sorted(class_dir.iterdir()):
                if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                    continue

                image = Image.open(image_path).convert("RGB")
                if using_cuda:
                    torch.cuda.synchronize()
                start_time = time.perf_counter()
                result = self.analyze_image(image, top_k=top_k)
                if using_cuda:
                    torch.cuda.synchronize()
                inference_ms = (time.perf_counter() - start_time) * 1000.0
                inference_times_ms.append(inference_ms)

                predicted_name = result["best_match"]["name"]
                predicted_index = class_to_index[predicted_name]
                confusion[true_index, predicted_index] += 1
                probability_by_class = {
                    item["name"]: float(item["probability"]) for item in result["all_class_scores"]
                }
                true_probability = probability_by_class.get(true_label, 0.0)
                probability_square_sum = float(
                    sum(item["probability"] ** 2 for item in result["all_class_scores"])
                )
                samples.append(
                    {
                        "path": str(image_path),
                        "true_label": true_label,
                        "source_folder": class_dir.name,
                        "predicted_label": predicted_name,
                        "confidence": result["best_match"]["probability"],
                        "correct": predicted_name == true_label,
                        "top_k_labels": [item["name"] for item in result["top_k"]],
                        "true_class_probability": true_probability,
                        "probability_square_sum": probability_square_sum,
                        "inference_ms": inference_ms,
                    }
                )

        total_samples = int(confusion.sum())
        correct_samples = int(np.trace(confusion))
        accuracy = float(correct_samples / total_samples) if total_samples else 0.0

        per_class = []
        for class_name, class_index in class_to_index.items():
            class_total = int(confusion[class_index].sum())
            class_correct = int(confusion[class_index, class_index])
            per_class.append(
                {
                    "name": class_name,
                    "total": class_total,
                    "correct": class_correct,
                    "accuracy": float(class_correct / class_total) if class_total else 0.0,
                }
            )

        if inference_times_ms:
            inference_array = np.array(inference_times_ms, dtype=float)
            inference_total_seconds = float(inference_array.sum() / 1000.0)
            throughput = (
                float(total_samples / inference_total_seconds)
                if inference_total_seconds > 0
                else 0.0
            )
            latency_summary = {
                "mean_ms": float(inference_array.mean()),
                "median_ms": float(np.median(inference_array)),
                "p95_ms": float(np.percentile(inference_array, 95)),
                "p99_ms": float(np.percentile(inference_array, 99)),
                "min_ms": float(inference_array.min()),
                "max_ms": float(inference_array.max()),
                "throughput_img_per_sec": throughput,
            }
        else:
            latency_summary = {
                "mean_ms": 0.0,
                "median_ms": 0.0,
                "p95_ms": 0.0,
                "p99_ms": 0.0,
                "min_ms": 0.0,
                "max_ms": 0.0,
                "throughput_img_per_sec": 0.0,
            }

        gpu_memory_peak_mb = None
        if using_cuda:
            gpu_memory_peak_mb = float(torch.cuda.max_memory_allocated() / (1024 * 1024))

        return {
            "labels": [item.name for item in self.classes],
            "confusion_matrix": confusion.tolist(),
            "accuracy": accuracy,
            "total_samples": total_samples,
            "samples": samples,
            "per_class": per_class,
            "performance": {
                "device": self.device,
                "latency": latency_summary,
                "gpu_peak_memory_mb": gpu_memory_peak_mb,
            },
        }


def format_result_markdown(result: dict[str, Any]) -> str:
    top_lines = []
    for index, item in enumerate(result["top_k"], start=1):
        top_lines.append(
            f"{index}. {item['name']} | 概率 {item['probability'] * 100:.2f}%"
        )

    dominant_axis = result["dominant_axis"]
    summary = (
        f"## 预测结果\n"
        f"- 最可能类别: **{result['best_match']['name']}**\n"
        f"- 最高概率: **{result['best_match']['probability'] * 100:.2f}%**\n"
        f"- 主导语义轴: **{dominant_axis['name']}**\n"
        f"- 主导语义轴分数: **{dominant_axis['normalized_score']:.1f}/100**\n"
        f"- 主导解释: **{dominant_axis['interpretation']}**\n\n"
        f"## Top-K 类别\n"
        + "\n".join(top_lines)
        + f"\n\n> 模型: `{result['model_name']}` | 设备: `{result['device']}`"
    )
    return summary


def save_class_bar_chart(
    class_scores: list[dict[str, Any]],
    output_path: str | Path,
    top_k: int = 5,
) -> str:
    top_items = class_scores[:top_k]
    labels = [item["name"] for item in top_items][::-1]
    values = [item["probability"] * 100 for item in top_items][::-1]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.barh(labels, values, color="#2563eb")
    ax.set_xlabel("概率 / %")
    ax.set_title("Top-K 零样本日常物品分类")
    ax.set_xlim(0, max(values + [100]) * 1.05)
    for index, value in enumerate(values):
        ax.text(value + 1, index, f"{value:.1f}%", va="center")
    fig.tight_layout()
    output_path = str(output_path)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_dominant_axis_chart(axis_scores: list[dict[str, Any]], output_path: str | Path) -> str:
    dominant_axis = max(
        axis_scores,
        key=lambda item: abs(item["normalized_score"] - 50.0),
    )
    score = float(dominant_axis["normalized_score"])

    fig, ax = plt.subplots(figsize=(7.4, 2.8))
    ax.barh(
        [dominant_axis["name"]],
        [score],
        color="#dc2626" if score >= 50 else "#2563eb",
        height=0.45,
    )
    ax.axvline(50, color="#666666", linestyle="--", linewidth=1)
    ax.set_xlim(0, 100)
    ax.set_xlabel("语义轴分数 / 100")
    ax.set_title("主导语义轴")
    ax.text(
        min(score + 2, 96),
        0,
        f"{score:.1f}",
        va="center",
        fontsize=10,
    )
    ax.text(
        1,
        -0.38,
        dominant_axis["interpretation"],
        fontsize=10,
        color="#333333",
    )
    fig.tight_layout()
    output_path = str(output_path)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_confusion_matrix(
    confusion_matrix: list[list[int]] | np.ndarray,
    labels: list[str],
    output_path: str | Path,
) -> str:
    def wrap_label(label: str, max_width: int = 12) -> str:
        if len(label) <= max_width:
            return label
        chunks = [label[index : index + max_width] for index in range(0, len(label), max_width)]
        return "\n".join(chunks)

    matrix = np.array(confusion_matrix, dtype=float)
    normalized = np.divide(
        matrix,
        np.maximum(matrix.sum(axis=1, keepdims=True), 1.0),
        out=np.zeros_like(matrix, dtype=float),
        where=matrix.sum(axis=1, keepdims=True) > 0,
    )

    class_count = len(labels)
    if class_count <= 20:
        fig, ax = plt.subplots(figsize=(max(8.0, class_count * 0.7), max(7.0, class_count * 0.62)))
        heatmap = ax.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
        ax.set_xticks(np.arange(class_count))
        ax.set_yticks(np.arange(class_count))
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticklabels(labels)
        ax.set_xlabel("预测标签")
        ax.set_ylabel("真实标签")
        ax.set_title("零样本分类混淆矩阵（按真实类别归一化）")

        for row in range(class_count):
            for col in range(class_count):
                ratio = normalized[row, col]
                count = int(matrix[row, col])
                if count == 0:
                    continue
                text_color = "white" if ratio >= 0.55 else "black"
                ax.text(
                    col,
                    row,
                    f"{ratio * 100:.0f}%\n{count}",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=8,
                )

        fig.colorbar(heatmap, ax=ax, fraction=0.046, pad=0.04, label="行归一化比例")
        fig.tight_layout()
    else:
        row_totals = matrix.sum(axis=1)
        diagonal = np.diag(matrix)
        error_counts = row_totals - diagonal
        error_rates = np.divide(
            error_counts,
            np.maximum(row_totals, 1.0),
            out=np.zeros_like(row_totals, dtype=float),
            where=row_totals > 0,
        )
        ranked_indices = sorted(
            range(class_count),
            key=lambda index: (error_rates[index], error_counts[index], row_totals[index]),
            reverse=True,
        )
        focus_count = min(18, class_count)
        focus_indices = ranked_indices[:focus_count]
        focus_labels = [labels[index] for index in focus_indices]
        focus_matrix = normalized[np.ix_(focus_indices, focus_indices)]

        fig = plt.figure(figsize=(17.2, 9.6))
        grid = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.15], wspace=0.22)

        overview_ax = fig.add_subplot(grid[0, 0])
        overview_heatmap = overview_ax.imshow(normalized, cmap="Blues", vmin=0.0, vmax=1.0)
        tick_step = max(1, math.ceil(class_count / 15))
        sparse_ticks = np.arange(0, class_count, tick_step)
        focus_count = min(12, class_count)
        focus_indices = ranked_indices[:focus_count]
        focus_labels = [labels[index] for index in focus_indices]
        focus_matrix = normalized[np.ix_(focus_indices, focus_indices)]
        wrapped_focus_labels = [wrap_label(label, max_width=10) for label in focus_labels]
        wrapped_sparse_labels = [wrap_label(labels[index], max_width=10) for index in sparse_ticks]
        overview_ax.set_xticks(sparse_ticks)
        overview_ax.set_yticks(sparse_ticks)
        overview_ax.set_xticklabels(wrapped_sparse_labels, rotation=0, ha="center", fontsize=8)
        overview_ax.set_yticklabels(wrapped_sparse_labels, fontsize=8)
        overview_ax.set_xlabel("预测标签")
        overview_ax.set_ylabel("真实标签")
        overview_ax.set_title(f"全量概览（{class_count} 类）")

        focus_ax = fig.add_subplot(grid[0, 1])
        focus_heatmap = focus_ax.imshow(focus_matrix, cmap="Blues", vmin=0.0, vmax=1.0)
        focus_ax.set_xticks(np.arange(len(focus_labels)))
        focus_ax.set_yticks(np.arange(len(focus_labels)))
        focus_ax.set_xticklabels(wrapped_focus_labels, rotation=0, ha="center", fontsize=9)
        focus_ax.set_yticklabels(wrapped_focus_labels, fontsize=9)
        focus_ax.set_xlabel("预测标签")
        focus_ax.set_ylabel("真实标签")
        focus_ax.set_title("重点混淆类别热力图（Top-12）")

        for row in range(len(focus_indices)):
            for col in range(len(focus_indices)):
                ratio = focus_matrix[row, col]
                count = int(matrix[focus_indices[row], focus_indices[col]])
                if count == 0 or ratio < 0.08:
                    continue
                text_color = "white" if ratio >= 0.5 else "black"
                focus_ax.text(
                    col,
                    row,
                    f"{ratio * 100:.0f}%",
                    ha="center",
                    va="center",
                    color=text_color,
                    fontsize=7,
                )

        colorbar = fig.colorbar(
            focus_heatmap,
            ax=[overview_ax, focus_ax],
            cax=fig.add_axes([0.945, 0.2, 0.014, 0.62]),
        )
        colorbar.set_label("行归一化比例")
        fig.suptitle(
            "零样本分类混淆热力图：左侧全量概览，右侧为错误率最高的重点类别",
            fontsize=13,
            y=0.98,
        )
        fig.subplots_adjust(left=0.08, right=0.9, bottom=0.2, top=0.9, wspace=0.26)

    output_path = str(output_path)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path
