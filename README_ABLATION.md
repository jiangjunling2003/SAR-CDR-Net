**消融实验配置说明**

本仓库在 `models/` 下提供了几组用于消融对照的 yaml 配置：

- `yolov8n.yaml`：基线 YOLOv8n（占位配置）。
- `yolov8n+MobileNetv3.yaml`：将 backbone 换为 MobileNetV3。
- `yolov8n+MobileNetv3+CDR.yaml`：在前一基础上加入 CDR 模块。

运行示例（替换为实际训练脚本/实现）：
```
python train.py --data data/my_dataset.yaml --cfg models/yolov8n.yaml --weights ''
python train.py --data data/my_dataset.yaml --cfg models/yolov8n+MobileNetv3.yaml --weights ''
python train.py --data data/my_dataset.yaml --cfg models/yolov8n+MobileNetv3+CDR.yaml --weights ''
```

说明：消融实验请保证所有配置对比变量单一变更（例如只替换 backbone 或只加模块），以确保对比有效。
