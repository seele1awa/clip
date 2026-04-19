from __future__ import annotations

import tempfile
from functools import lru_cache
from pathlib import Path

import gradio as gr
from PIL import Image

from clip_pattern_lab import (
    ClipPatternLab,
    format_result_markdown,
    save_class_bar_chart,
    save_dominant_axis_chart,
)
from open_vocab_segmenter import OpenVocabSegmenter


@lru_cache(maxsize=2)
def get_lab(config_path: str) -> ClipPatternLab:
    return ClipPatternLab(config_path=config_path)


@lru_cache(maxsize=2)
def get_segmenter(config_path: str) -> OpenVocabSegmenter:
    return OpenVocabSegmenter(config_path=config_path)


def analyze_uploaded_image(image: Image.Image, config_path: str, top_k: int):
    if image is None:
        raise gr.Error("请先上传一张日常物品图片。")

    config_file = Path(config_path)
    if not config_file.exists():
        raise gr.Error(f"配置文件不存在: {config_file}")

    try:
        lab = get_lab(str(config_file.resolve()))
    except OSError as exc:
        raise gr.Error(
            "CLIP 模型文件加载失败。请检查网络是否能访问 Hugging Face，"
            "然后重新运行；如果之前下载过模型，也可以重试一次。"
        ) from exc
    except Exception as exc:
        raise gr.Error(f"初始化模型失败: {exc}") from exc

    result = lab.analyze_image(image, top_k=int(top_k))
    temp_dir = Path(tempfile.mkdtemp(prefix="clip_pattern_"))
    class_chart_path = save_class_bar_chart(
        result["all_class_scores"], temp_dir / "class_scores.png", top_k=int(top_k)
    )
    dominant_axis_chart_path = save_dominant_axis_chart(
        result["axis_scores"], temp_dir / "dominant_axis.png"
    )
    markdown = format_result_markdown(result)
    return markdown, class_chart_path, dominant_axis_chart_path


def segment_uploaded_image(
    image: Image.Image,
    config_path: str,
    box_threshold: float,
    nms_threshold: float,
    min_area_ratio: float,
    max_objects: int,
):
    if image is None:
        raise gr.Error("请先上传一张包含多个物体的图片。")

    config_file = Path(config_path)
    if not config_file.exists():
        raise gr.Error(f"配置文件不存在: {config_file}")

    try:
        segmenter = get_segmenter(str(config_file.resolve()))
    except OSError as exc:
        raise gr.Error(
            "检测或分割模型加载失败。请检查网络是否能访问 Hugging Face，"
            "并确认第一次运行时模型下载完成。"
        ) from exc
    except ImportError as exc:
        raise gr.Error(
            "分割依赖缺失。请先在当前虚拟环境执行 `pip install -r requirements.txt`，"
            "然后重启应用。"
        ) from exc
    except Exception as exc:
        raise gr.Error(f"初始化分割模型失败: {exc}") from exc

    try:
        result = segmenter.analyze_image(
            image=image,
            box_threshold=float(box_threshold),
            nms_threshold=float(nms_threshold),
            min_area_ratio=float(min_area_ratio),
            max_objects=int(max_objects),
        )
    except ImportError as exc:
        raise gr.Error(
            "分割运行失败，缺少必要依赖。请确认已经执行 `pip install -r requirements.txt` "
            "并重启应用。"
        ) from exc
    except Exception as exc:
        raise gr.Error(f"分割运行失败: {exc}") from exc
    return result["markdown"], result["overlay_path"], result["mask_map_path"]


with gr.Blocks(title="DailyObjectCLIP Demo") as demo:
    gr.Markdown(
        """
        # DailyObjectCLIP: 零样本日常物品识别与多目标分割

        这个演示现在包含两部分：
        - **单图分类基线**：对一张图做零样本类别识别和语义属性解释
        - **多目标分割升级版**：识别图中多个目标，并输出每个目标的分割掩码
        """
    )

    with gr.Tabs():
        with gr.Tab("单图分类"):
            with gr.Row():
                cls_input_image = gr.Image(
                    type="pil",
                    label="上传待分析的物品图像",
                    sources=["upload", "clipboard"],
                )
                cls_result_markdown = gr.Markdown(label="分析结果")

            with gr.Row():
                cls_class_chart = gr.Image(type="filepath", label="类别相似度")
                cls_radar_chart = gr.Image(type="filepath", label="主导语义轴")

            with gr.Accordion("分类高级选项", open=False):
                cls_config_path = gr.Textbox(
                    value="pattern_config.json",
                    label="配置文件路径",
                    info="可替换为你自己定义的物品类别和语义属性配置。",
                )
                cls_top_k = gr.Slider(
                    minimum=3,
                    maximum=8,
                    value=5,
                    step=1,
                    label="展示前 K 个类别",
                )

            cls_run_button = gr.Button("开始分类分析", variant="primary")
            cls_run_button.click(
                fn=analyze_uploaded_image,
                inputs=[cls_input_image, cls_config_path, cls_top_k],
                outputs=[cls_result_markdown, cls_class_chart, cls_radar_chart],
                show_progress="minimal",
            )

        with gr.Tab("多目标分割"):
            gr.Markdown(
                """
                上传一张包含多个目标的图片后，系统会：
                - 检测配置中的所有候选物体
                - 生成每个物体的分割掩码
                - 给出每个实例的中文标签、检测分数和局部语义解释
                """
            )

            with gr.Row():
                seg_input_image = gr.Image(
                    type="pil",
                    label="上传待分割的场景图像",
                    sources=["upload", "clipboard"],
                )
                seg_result_markdown = gr.Markdown(label="分割结果")

            with gr.Row():
                seg_overlay = gr.Image(type="filepath", label="分割叠加图")
                seg_mask_map = gr.Image(type="filepath", label="掩码分布图")

            with gr.Accordion("分割高级选项", open=False):
                seg_config_path = gr.Textbox(
                    value="pattern_config.json",
                    label="配置文件路径",
                    info="当前默认只会找配置文件中定义的类别。",
                )
                seg_box_threshold = gr.Slider(
                    minimum=0.05,
                    maximum=0.5,
                    value=0.16,
                    step=0.01,
                    label="检测阈值",
                )
                seg_nms_threshold = gr.Slider(
                    minimum=0.1,
                    maximum=0.9,
                    value=0.45,
                    step=0.05,
                    label="NMS 阈值",
                )
                seg_min_area_ratio = gr.Slider(
                    minimum=0.0005,
                    maximum=0.05,
                    value=0.002,
                    step=0.0005,
                    label="最小目标面积占比",
                )
                seg_max_objects = gr.Slider(
                    minimum=3,
                    maximum=20,
                    value=12,
                    step=1,
                    label="最多保留目标数",
                )

            seg_run_button = gr.Button("开始多目标分割", variant="primary")
            seg_run_button.click(
                fn=segment_uploaded_image,
                inputs=[
                    seg_input_image,
                    seg_config_path,
                    seg_box_threshold,
                    seg_nms_threshold,
                    seg_min_area_ratio,
                    seg_max_objects,
                ],
                outputs=[seg_result_markdown, seg_overlay, seg_mask_map],
                show_progress="minimal",
            )


if __name__ == "__main__":
    demo.launch()
