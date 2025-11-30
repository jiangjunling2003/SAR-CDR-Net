SAR-CDR-Net

轻量化可插拔的SAR目标检测框架脚手架（原型）。

主要目标：
- 提供模块化、可插拔的模型组件目录（`models/modules`），便于替换 MRFFI、FasterNet、SEAA、CDR 等模块。
- 提供训练入口 `train.py`，使用同一命令格式：
  `python train.py --data data/my_dataset.yaml --cfg models/SAR-CDR-NET.yaml --weights myweight.pt`
- 提供用于消融实验的配置文件：`models/yolov8n.yaml`、`models/yolov8n+MobileNetv3.yaml`、`models/yolov8n+MobileNetv3+CDR.yaml`。

快速开始：

1. 安装依赖（推荐创建虚拟环境）：
```
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

2. 准备数据：将数据放到 `datasets/` 下，或使用 `datasets/convert_to_yolo.py` 转换到 YOLO 风格。

3. 运行训练（示例）：
```
python train.py --data data/my_dataset.yaml --cfg models/SAR-CDR-NET.yaml --weights ''
```

更多说明见下面各目录及 `models/modules/`。

---

本仓库仅提供可运行的框架与占位实现，真实训练逻辑和模型实现需要替换 `models/modules` 中的模块或接入成熟检测库（如 Ultralytics YOLOv8）。
