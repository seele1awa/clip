from __future__ import annotations

import colorsys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import Owlv2ForObjectDetection, Owlv2Processor, SamModel, SamProcessor

from clip_pattern_lab import ClipPatternLab, PatternClass, choose_device, load_config


@dataclass(frozen=True)
class SegmentationInstance:
    label: str
    prompt: str
    score: float
    box: tuple[float, float, float, float]
    mask: np.ndarray
    area_ratio: float
    semantic_summary: str
    top_class: str


def _move_model_inputs(batch: dict[str, Any], device: str) -> dict[str, Any]:
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def _compute_iou(box_a: np.ndarray, box_b: np.ndarray) -> float:
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    intersection = inter_w * inter_h

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def _class_aware_nms(
    detections: list[dict[str, Any]],
    iou_threshold: float,
    max_objects: int,
) -> list[dict[str, Any]]:
    kept: list[dict[str, Any]] = []
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in detections:
        grouped.setdefault(item["label"], []).append(item)

    for label, group in grouped.items():
        del label
        ordered = sorted(group, key=lambda item: item["score"], reverse=True)
        while ordered:
            current = ordered.pop(0)
            kept.append(current)
            current_box = np.array(current["box"], dtype=float)
            survivors = []
            for candidate in ordered:
                candidate_box = np.array(candidate["box"], dtype=float)
                if _compute_iou(current_box, candidate_box) <= iou_threshold:
                    survivors.append(candidate)
            ordered = survivors

    kept.sort(key=lambda item: item["score"], reverse=True)
    return kept[:max_objects]


def _generate_color(index: int, total: int) -> tuple[int, int, int]:
    total = max(total, 1)
    hue = (index / total) % 1.0
    red, green, blue = colorsys.hsv_to_rgb(hue, 0.75, 0.95)
    return int(red * 255), int(green * 255), int(blue * 255)


def _normalize_mask(mask: np.ndarray) -> np.ndarray:
    normalized = np.asarray(mask)
    normalized = np.squeeze(normalized)
    if normalized.ndim > 2:
        reduce_axes = tuple(range(normalized.ndim - 2))
        normalized = np.any(normalized, axis=reduce_axes)
    if normalized.ndim != 2:
        raise ValueError(f"Unexpected mask shape after normalization: {normalized.shape}")
    return normalized.astype(bool)


def _mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    mask = _normalize_mask(mask)
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _extract_masked_crop(image: Image.Image, mask: np.ndarray) -> Image.Image | None:
    mask = _normalize_mask(mask)
    bbox = _mask_bbox(mask)
    if bbox is None:
        return None

    image_array = np.array(image.convert("RGB"))
    crop_mask = mask[bbox[1] : bbox[3], bbox[0] : bbox[2]]
    crop_pixels = image_array[bbox[1] : bbox[3], bbox[0] : bbox[2]].copy()
    crop_pixels[~crop_mask] = 255
    return Image.fromarray(crop_pixels)


def draw_segmentation_overlay(
    image: Image.Image,
    instances: list[SegmentationInstance],
) -> Image.Image:
    base = np.array(image.convert("RGB")).astype(np.float32)
    overlay = base.copy()

    for index, instance in enumerate(instances):
        color = np.array(_generate_color(index, len(instances)), dtype=np.float32)
        overlay[instance.mask] = overlay[instance.mask] * 0.45 + color * 0.55

    blended = np.clip(overlay, 0, 255).astype(np.uint8)
    canvas = Image.fromarray(blended)
    draw = ImageDraw.Draw(canvas)

    for index, instance in enumerate(instances):
        color = _generate_color(index, len(instances))
        x1, y1, x2, y2 = instance.box
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        draw.text(
            (x1 + 4, max(4, y1 - 18)),
            f"{instance.label} {instance.score:.2f}",
            fill=color,
        )

    return canvas


def draw_mask_map(
    image_size: tuple[int, int],
    instances: list[SegmentationInstance],
) -> Image.Image:
    width, height = image_size
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    for index, instance in enumerate(instances):
        color = np.array(_generate_color(index, len(instances)), dtype=np.uint8)
        canvas[instance.mask] = color
    return Image.fromarray(canvas)


def format_segmentation_markdown(
    instances: list[SegmentationInstance],
    device: str,
    detector_model_name: str,
    segmenter_model_name: str,
) -> str:
    if not instances:
        return (
            "## 分割结果\n"
            "- 没有检测到配置中的目标类别。\n"
            "- 可以尝试降低阈值、换一张主体更清晰的图片，或检查类别配置。\n\n"
            f"> 检测模型: `{detector_model_name}` | 分割模型: `{segmenter_model_name}` | 设备: `{device}`"
        )

    lines = ["## 分割结果", f"- 检测到 **{len(instances)}** 个目标实例"]
    lines.append("")
    lines.append("## 实例列表")

    for index, item in enumerate(instances, start=1):
        x1, y1, x2, y2 = item.box
        lines.append(
            f"{index}. **{item.label}** | 检测分数 {item.score:.3f} | "
            f"面积占比 {item.area_ratio * 100:.2f}% | "
            f"框 [{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]"
        )
        lines.append(f"   语义解释: {item.semantic_summary}")

    lines.append("")
    lines.append(
        f"> 检测模型: `{detector_model_name}` | 分割模型: `{segmenter_model_name}` | 设备: `{device}`"
    )
    return "\n".join(lines)


class OpenVocabSegmenter:
    def __init__(
        self,
        config_path: str | Path = "pattern_config.json",
        detector_model_name: str = "google/owlv2-base-patch16-ensemble",
        segmenter_model_name: str = "facebook/sam-vit-base",
        device: str | None = None,
    ) -> None:
        self.config_path = str(config_path)
        self.detector_model_name = detector_model_name
        self.segmenter_model_name = segmenter_model_name
        self.device = choose_device(device)

        self.classes, _ = load_config(config_path)
        self.class_prompts = [item.prompt for item in self.classes]
        self.class_labels = [item.name for item in self.classes]
        self.class_by_label = {item.name: item for item in self.classes}

        self.detector_processor = Owlv2Processor.from_pretrained(detector_model_name)
        self.detector = Owlv2ForObjectDetection.from_pretrained(detector_model_name).to(
            self.device
        )
        self.detector.eval()

        self.sam_processor = SamProcessor.from_pretrained(segmenter_model_name)
        self.sam_model = SamModel.from_pretrained(segmenter_model_name).to(self.device)
        self.sam_model.eval()

        self.clip_lab = ClipPatternLab(config_path=config_path, device=self.device)

    def _run_detection(
        self,
        image: Image.Image,
        box_threshold: float,
        nms_threshold: float,
        max_objects: int,
    ) -> list[dict[str, Any]]:
        text_queries = [self.class_prompts]
        inputs = self.detector_processor(
            text=text_queries,
            images=image,
            return_tensors="pt",
        )
        model_inputs = _move_model_inputs(inputs, self.device)

        with torch.inference_mode():
            outputs = self.detector(**model_inputs)

        target_sizes = torch.tensor([(image.height, image.width)], device=self.device)
        processed = self.detector_processor.post_process_grounded_object_detection(
            outputs=outputs,
            target_sizes=target_sizes,
            threshold=box_threshold,
            text_labels=[self.class_labels],
        )[0]

        detections: list[dict[str, Any]] = []
        boxes = processed["boxes"].detach().cpu().numpy()
        scores = processed["scores"].detach().cpu().numpy()
        text_labels = processed["text_labels"]

        for box, score, label in zip(boxes, scores, text_labels):
            detections.append(
                {
                    "label": str(label),
                    "score": float(score),
                    "box": tuple(float(value) for value in box.tolist()),
                }
            )

        return _class_aware_nms(detections, iou_threshold=nms_threshold, max_objects=max_objects)

    def _run_segmentation(
        self,
        image: Image.Image,
        detections: list[dict[str, Any]],
        mask_threshold: float,
    ) -> list[np.ndarray]:
        if not detections:
            return []

        boxes = [list(item["box"]) for item in detections]
        inputs = self.sam_processor(
            images=image,
            input_boxes=[boxes],
            return_tensors="pt",
        )
        model_inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
            if isinstance(value, torch.Tensor) and key not in {"original_sizes", "reshaped_input_sizes"}
        }

        with torch.inference_mode():
            outputs = self.sam_model(**model_inputs, multimask_output=False)

        post_masks = self.sam_processor.post_process_masks(
            outputs.pred_masks.cpu(),
            inputs["original_sizes"],
            inputs["reshaped_input_sizes"],
            mask_threshold=mask_threshold,
            binarize=True,
        )

        batch_masks = post_masks[0].detach().cpu().numpy()
        return [_normalize_mask(mask) for mask in batch_masks]

    def _summarize_instance(
        self,
        image: Image.Image,
        class_item: PatternClass,
        mask: np.ndarray,
    ) -> tuple[str, str]:
        crop = _extract_masked_crop(image, mask)
        if crop is None:
            return class_item.name, "无法生成该实例的局部语义解释"

        crop_result = self.clip_lab.analyze_image(crop, top_k=3)
        top_class = crop_result["best_match"]["name"]
        dominant_axis = crop_result["dominant_axis"]
        summary = (
            f"Top-1 为 {top_class}；主导语义轴为 {dominant_axis['name']} "
            f"({dominant_axis['normalized_score']:.1f}/100)，"
            f"{dominant_axis['interpretation']}"
        )
        return top_class, summary

    def analyze_image(
        self,
        image: Image.Image,
        box_threshold: float = 0.16,
        nms_threshold: float = 0.45,
        mask_threshold: float = 0.0,
        max_objects: int = 12,
        min_area_ratio: float = 0.002,
    ) -> dict[str, Any]:
        image = image.convert("RGB")
        detections = self._run_detection(
            image=image,
            box_threshold=box_threshold,
            nms_threshold=nms_threshold,
            max_objects=max_objects,
        )
        masks = self._run_segmentation(image=image, detections=detections, mask_threshold=mask_threshold)

        image_area = image.width * image.height
        instances: list[SegmentationInstance] = []
        for detection, mask in zip(detections, masks):
            area_ratio = float(mask.sum() / max(image_area, 1))
            if area_ratio < min_area_ratio:
                continue

            class_item = self.class_by_label[detection["label"]]
            top_class, semantic_summary = self._summarize_instance(
                image=image,
                class_item=class_item,
                mask=mask,
            )
            instances.append(
                SegmentationInstance(
                    label=detection["label"],
                    prompt=class_item.prompt,
                    score=detection["score"],
                    box=detection["box"],
                    mask=mask,
                    area_ratio=area_ratio,
                    semantic_summary=semantic_summary,
                    top_class=top_class,
                )
            )

        overlay_image = draw_segmentation_overlay(image, instances)
        mask_map = draw_mask_map(image.size, instances)
        markdown = format_segmentation_markdown(
            instances=instances,
            device=self.device,
            detector_model_name=self.detector_model_name,
            segmenter_model_name=self.segmenter_model_name,
        )

        temp_dir = Path(tempfile.mkdtemp(prefix="clip_segmentation_"))
        overlay_path = temp_dir / "segmentation_overlay.png"
        mask_map_path = temp_dir / "segmentation_mask_map.png"
        overlay_image.save(overlay_path)
        mask_map.save(mask_map_path)

        return {
            "instances": instances,
            "overlay_path": str(overlay_path),
            "mask_map_path": str(mask_map_path),
            "markdown": markdown,
        }
