# LEAD-YOLO (scaffold)

这是基于 `LEAD-YOLO` 与 SAR-CDR-Net 文档的工程骨架，包含：
- 数据集转换脚本：支持 COCO / VOC / YOLO -> YOLO 格式，并生成 `data/*.yaml`。
- 模型模块：`FasterNet`、`RFCBAMConv`、`C3_CA` 的简化实现（位于 `models/modules.py`）。
- 模型配置：若干 `.yaml`（`models/*.yaml`），可用于训练/测试命令示例。
- `train.py`：训练入口脚本（会优先尝试调用环境中已有的 YOLOv5/Ultralytics 训练脚本；若不可用，则运行一个模型构建与单次前向检查作为回退）。

快速开始

1. 安装依赖（建议在虚拟环境或 conda 环境中）：

```powershell
python -m pip install -r requirements.txt
```

2. 将数据集放到 `data/` 下并运行转换脚本（示例把 COCO 转为 YOLO）：

```powershell
python tools/convert_datasets.py --src /path/to/SSDD --format coco --dst data/SSDD --yaml data/SSDD.yaml
```

3. 训练示例（如果你已安装并配置了 YOLOv5/ultralytics）：

```powershell
python train.py --data data/SSDD.yaml --cfg models/yolov5s.yaml --weights yolov5s.pt --img 640 --epochs 300 --name exp1_baseline
```

消融实验命令示例（与说明一致）

```powershell
python train.py --data data/SSDD.yaml --cfg models/yolov5s.yaml --weights yolov5s.pt --img 640 --epochs 300 --name exp1_baseline
python train.py --data data/SSDD.yaml --cfg models/yolov5s-FasterNet.yaml --weights yolov5s.pt --img 640 --epochs 300 --name exp2_fasternet
python train.py --data data/SSDD.yaml --cfg models/yolov5s-FasterNet+RFCBAMConv.yaml --weights yolov5s.pt --img 640 --epochs 300 --name exp3_fasternet_rfcbam
python train.py --data data/SSDD.yaml --cfg models/LEAD-YOLO.yaml --weights yolov5s.pt --img 640 --epochs 300 --name exp4_lead_yolo
```

测试模型与配置（回退/原型模式）

如果系统没有安装 Ultralytics/YOLOv5，或你想快速验证 `*.yaml` 与模块能否正常构建并前向，请运行：

```powershell
python run_forward.py --cfg models/SAR-CDR-NET.yaml --img 640 --batch 2
```

该脚本使用 `models.build_model`（即 `models/modules.py` 中的原型实现）构建模型，做一次前向检查并打印输出形状，便于做模块化消融调试。

新增模块与扩展指南

- 要添加新的模块（例如 `MRFFI`），在 `models/modules.py` 中实现对应的类并在 `models/__init__.py` 的 `build_model` 中加入构建逻辑；同时可在 YAML 中通过模块名引用。


说明

- 本仓库提供一个可运行的起点与工具。完整训练（高性能）依赖：合适的训练脚本（Ultralytics YOLOv5/YOLOv8 或 LEAD-YOLO 完整实现）、GPU 环境、以及数据预处理细节。README 中包含的脚本与 YAML 可直接用于那些训练框架。

上传到 GitHub

- 本地确认无误后，运行 `git init`、`git add .`、`git commit -m "initial"` 并把仓库关联到你的 GitHub 仓库，然后 `git push`。README 中包含示例步骤。