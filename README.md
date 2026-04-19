# DailyObjectCLIP

基于 CLIP 的无训练日常物体识别课程项目，包含两条主线：

- 零样本分类（CLIP）
- 开放词汇检测与分割演示（OWLv2 + SAM + CLIP）

当前实验方案为：

- 主实验：Office-Home
- 补充实验：COCO Full（80 类裁剪子集）

---

## 1. 仓库结构

```text
.
├── app.py                         # Gradio 演示（分类 + 分割）
├── clip_pattern_lab.py            # CLIP 分类与评估核心逻辑
├── open_vocab_segmenter.py        # OWLv2 + SAM + CLIP 分割与实例语义分析
├── evaluate.py                    # 批量评估脚本（含 Top-k/ECE/Brier/NLL/Domain Gap）
├── prepare_coco_subset.py         # 按配置从 COCO 裁剪分类子集
├── build_coco_full_config.py      # 从 COCO 标注生成 80 类配置
├── pattern_config.json            # 默认配置（UI 默认使用）
├── configs/
│   ├── officehome_config.json
│   ├── coco_subset_config.json
│   └── coco_full_config.json
└── course_project_report.tex      # 课程报告 LaTeX 源文件
```

---

## 2. 环境安装

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements.txt` 已包含 `scipy`，可避免 OWLv2 在预处理时报缺依赖。

---

## 3. 数据准备

### 3.1 Office-Home（主实验）

将数据集放到：

```text
datasets/OfficeHomeDataset/
  Art/
  Clipart/
  Product/
  Real World/
```

`officehome_config.json` 中定义了本项目使用的类别映射与提示词。

### 3.2 COCO Full（补充实验）

1) 下载 COCO `val2017` 图像与 `instances_val2017.json` 标注到：

```text
datasets/coco/
  val2017/
  annotations/instances_val2017.json
```

2) 如需重建 80 类配置：

```powershell
python build_coco_full_config.py `
  --annotations datasets/coco/annotations/instances_val2017.json `
  --output configs/coco_full_config.json
```

3) 依据配置裁剪单目标分类子集（80 类全量）：

```powershell
python prepare_coco_subset.py `
  --images_dir datasets/coco/val2017 `
  --annotations datasets/coco/annotations/instances_val2017.json `
  --output_dir datasets/coco_full_subset `
  --config configs/coco_full_config.json `
  --max_per_class 80
```

---

## 4. 运行 Web 演示

```powershell
python app.py
```

启动后包含两个标签页：

- 单图分类
- 多目标分割

默认配置路径是 `pattern_config.json`，可以在 UI 中改为 `configs/officehome_config.json` 或 `configs/coco_full_config.json`。

---

## 5. 批量评估（推荐命令）

### 5.1 COCO Full（80 类裁剪子集）

```powershell
python evaluate.py `
  --config configs/coco_full_config.json `
  --input_dir datasets/coco_full_subset `
  --output_dir outputs/coco_full `
  --top_k 5 `
  --ece_bins 15
```

### 5.2 Office-Home（Real World 主结果 + 四域 Domain Gap）

```powershell
python evaluate.py `
  --config configs/officehome_config.json `
  --input_dir "datasets/OfficeHomeDataset/Real World" `
  --output_dir outputs/officehome_real_world `
  --domain_root "datasets/OfficeHomeDataset"
```

---

## 6. 输出内容说明

每次评估会输出：

- `metrics.json`
  - `advanced_metrics`: Top-1/Top-5/Macro-F1/Balanced/ECE/Brier/NLL
  - `per_class_metrics`: 每类 precision/recall/f1/support
  - `domain_generalization`: 各域准确率与 Domain Gap（提供 `--domain_root` 时）
  - `performance`: 延迟统计、吞吐、GPU 峰值显存
- `confusion_matrix.png`
  - 混淆矩阵热力图（已优化大类数显示）

---

## 7. 当前实验结果（本地已跑）

| 数据集 | 样本数 | Top-1 | Top-5 | Macro-F1 | Balanced Acc | ECE | Brier | NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| COCO Full | 3673 | 74.35% | 92.76% | 72.99% | 74.31% | 0.0301 | 0.3647 | 0.9933 |
| Office-Home (Real World) | 595 | 97.98% | 100.00% | 97.78% | 97.74% | 0.0234 | 0.0305 | 0.0597 |

Office-Home 四域 Domain Gap（Top-1）：**13.76%**。

---

## 8. 常见问题

1. 出现 `Owlv2ImageProcessorPil requires the scipy library`  
   重新安装依赖：`pip install -r requirements.txt`

2. 出现 Hugging Face 未登录警告  
   可选设置 `HF_TOKEN`，不影响基本运行，但会影响下载限速。

3. Windows 路径含空格导致命令失败  
   对 `--input_dir`、`--domain_root` 使用双引号。

---

## 9. 课程报告

报告源码在：

- `course_project_report.tex`

可用 XeLaTeX 编译（本机需安装 TeX Live 或 MiKTeX）。
