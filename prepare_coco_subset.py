from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from PIL import Image

from clip_pattern_lab import PatternClass, load_config


def crop_with_padding(
    image: Image.Image,
    bbox: list[float],
    padding_ratio: float,
) -> Image.Image:
    x, y, width, height = bbox
    pad_w = width * padding_ratio
    pad_h = height * padding_ratio

    left = max(0, int(round(x - pad_w)))
    top = max(0, int(round(y - pad_h)))
    right = min(image.width, int(round(x + width + pad_w)))
    bottom = min(image.height, int(round(y + height + pad_h)))
    return image.crop((left, top, right, bottom))


def select_target_classes(classes: list[PatternClass]) -> list[tuple[PatternClass, str]]:
    targets = []
    for class_item in classes:
        coco_name = class_item.coco_name or class_item.folder_name or class_item.name.lower()
        targets.append((class_item, coco_name))
    return targets


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Crop a small COCO subset aligned with the classes in pattern_config.json."
    )
    parser.add_argument(
        "--images_dir",
        required=True,
        help="COCO 图片目录，例如 val2017 或 train2017。",
    )
    parser.add_argument(
        "--annotations",
        required=True,
        help="COCO 实例标注文件，例如 instances_val2017.json。",
    )
    parser.add_argument(
        "--output_dir",
        default="coco_subset",
        help="裁剪后的小子集输出目录。",
    )
    parser.add_argument(
        "--config",
        default="pattern_config.json",
        help="类别配置文件。",
    )
    parser.add_argument(
        "--max_per_class",
        type=int,
        default=60,
        help="每个类别最多导出多少个裁剪样本。",
    )
    parser.add_argument(
        "--min_short_edge",
        type=int,
        default=48,
        help="裁剪框短边小于该值时跳过，避免目标太小。",
    )
    parser.add_argument(
        "--padding_ratio",
        type=float,
        default=0.08,
        help="在标注框四周额外保留的比例，避免裁得过紧。",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    classes, _ = load_config(args.config)
    target_classes = select_target_classes(classes)
    coco_data = json.loads(Path(args.annotations).read_text(encoding="utf-8"))

    category_name_to_id = {item["name"]: item["id"] for item in coco_data["categories"]}
    image_id_to_info = {item["id"]: item for item in coco_data["images"]}
    annotations_by_category: dict[int, list[dict]] = defaultdict(list)

    target_category_ids: set[int] = set()
    for _, coco_name in target_classes:
        category_id = category_name_to_id.get(coco_name)
        if category_id is not None:
            target_category_ids.add(category_id)

    for annotation in coco_data["annotations"]:
        if annotation.get("iscrowd", 0) == 1:
            continue
        if annotation["category_id"] not in target_category_ids:
            continue
        annotations_by_category[annotation["category_id"]].append(annotation)

    summary: dict[str, object] = {
        "images_dir": str(Path(args.images_dir).resolve()),
        "annotations": str(Path(args.annotations).resolve()),
        "classes": [],
    }

    for class_item, coco_name in target_classes:
        category_id = category_name_to_id.get(coco_name)
        class_output_dir = output_dir / (class_item.folder_name or class_item.name)
        class_output_dir.mkdir(parents=True, exist_ok=True)

        exported = 0
        skipped_missing = 0
        skipped_small = 0

        if category_id is None:
            summary["classes"].append(
                {
                    "display_name": class_item.name,
                    "folder_name": class_item.folder_name or class_item.name,
                    "coco_name": coco_name,
                    "exported": 0,
                    "reason": "COCO category not found",
                }
            )
            continue

        annotations = sorted(
            annotations_by_category[category_id],
            key=lambda item: float(item.get("area", 0.0)),
            reverse=True,
        )

        for annotation in annotations:
            if exported >= args.max_per_class:
                break

            image_info = image_id_to_info.get(annotation["image_id"])
            if not image_info:
                skipped_missing += 1
                continue

            image_path = Path(args.images_dir) / image_info["file_name"]
            if not image_path.exists():
                skipped_missing += 1
                continue

            _, _, width, height = annotation["bbox"]
            if min(width, height) < args.min_short_edge:
                skipped_small += 1
                continue

            with Image.open(image_path) as source_image:
                crop = crop_with_padding(
                    source_image.convert("RGB"),
                    annotation["bbox"],
                    padding_ratio=args.padding_ratio,
                )

            output_path = class_output_dir / (
                f"{Path(image_info['file_name']).stem}_ann{annotation['id']}.jpg"
            )
            crop.save(output_path, quality=95)
            exported += 1

        class_summary = {
            "display_name": class_item.name,
            "folder_name": class_item.folder_name or class_item.name,
            "coco_name": coco_name,
            "exported": exported,
            "skipped_missing": skipped_missing,
            "skipped_small": skipped_small,
        }
        summary["classes"].append(class_summary)
        print(
            f"{class_item.name}: 导出 {exported} 张，"
            f"小目标跳过 {skipped_small} 张，缺失文件跳过 {skipped_missing} 张"
        )

    summary_path = output_dir / "subset_summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"完成，统计写入: {summary_path}")


if __name__ == "__main__":
    main()
