from __future__ import annotations

import argparse
import json
from pathlib import Path


GENERIC_AXES = [
    {
        "name": "生物属性",
        "positive_prompt": "a living human or animal",
        "negative_prompt": "a man-made object or infrastructure",
        "high_text": "更接近生物体，如人或动物",
        "low_text": "更接近人工物体或设施",
    },
    {
        "name": "场景倾向",
        "positive_prompt": "an indoor household or office object",
        "negative_prompt": "an outdoor traffic or street object",
        "high_text": "更接近室内家居或办公场景",
        "low_text": "更接近室外街景或交通场景",
    },
    {
        "name": "尺度倾向",
        "positive_prompt": "a small handheld object",
        "negative_prompt": "a large object or scene-scale object",
        "high_text": "更接近小型、可手持物体",
        "low_text": "更接近大型或场景级物体",
    },
    {
        "name": "功能倾向",
        "positive_prompt": "a tool, container, or usable object",
        "negative_prompt": "a decorative, natural, or background object",
        "high_text": "更接近工具、容器或可操作物体",
        "low_text": "更接近装饰性、自然物或背景设施",
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a full 80-class COCO config from a local annotations file."
    )
    parser.add_argument(
        "--annotations",
        default="datasets/coco/annotations/instances_val2017.json",
        help="COCO annotations json path.",
    )
    parser.add_argument(
        "--output",
        default="configs/coco_full_config.json",
        help="Output config path.",
    )
    args = parser.parse_args()

    annotation_path = Path(args.annotations)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    coco_data = json.loads(annotation_path.read_text(encoding="utf-8"))
    categories = sorted(coco_data["categories"], key=lambda item: item["id"])

    config = {
        "dataset_name": "COCO-full",
        "dataset_root_hint": "datasets/coco_full_subset",
        "description": "Full 80-class COCO config aligned to official category names.",
        "classes": [
            {
                "name": category["name"],
                "folder_name": category["name"],
                "coco_name": category["name"],
                "aliases": [category["name"].title()],
                "prompt": f"a photo of a {category['name']}",
            }
            for category in categories
        ],
        "axes": GENERIC_AXES,
    }

    output_path.write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"wrote {output_path.resolve()}")
    print(f"class_count={len(config['classes'])}")


if __name__ == "__main__":
    main()
