#!/usr/bin/env python3
"""
训练入口脚本：
- 首选方式：如果系统安装了 Ultralytics / YOLOv5（可通过 `python -m ultralytics` 或 `python -m yolov5.train` 调用），则代理至该训练器以获得完整训练功能。
- 回退方式：使用本仓库内的简化模型构建并进行一次前向检查，确保模型/配置可用（便于调试和消融实验验证）。

用法示例与用户提供的一致：
python train.py --data data/SSDD.yaml --cfg models/yolov5s-FasterNet.yaml --weights yolov5s.pt --img 640 --epochs 300 --name exp1
"""
import argparse
import subprocess
import sys
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--data', required=True)
parser.add_argument('--cfg', required=True)
parser.add_argument('--weights', default='')
parser.add_argument('--img', type=int, default=640)
parser.add_argument('--epochs', type=int, default=100)
parser.add_argument('--name', default='exp')
args = parser.parse_args()

# Try calling common trainers
def try_call_ultralytics():
    # ultralytics supports: python -m ultralytics train --data ... --cfg ... --weights ...
    try:
        cmd = [sys.executable, '-m', 'ultralytics', 'train', '--data', args.data, '--cfg', args.cfg]
        if args.weights:
            cmd += ['--weights', args.weights]
        cmd += ['--img', str(args.img), '--epochs', str(args.epochs), '--name', args.name]
        print('调用 Ultralytics 训练器:', ' '.join(cmd))
        subprocess.run(cmd, check=True)
        return True
    except Exception as e:
        print('Ultralytics 调用失败：', e)
        return False


def try_call_yolov5():
    try:
        # If yolov5 package is available as module
        cmd = [sys.executable, '-m', 'yolov5.train', '--data', args.data, '--cfg', args.cfg]
        if args.weights:
            cmd += ['--weights', args.weights]
        cmd += ['--img', str(args.img), '--epochs', str(args.epochs), '--name', args.name]
        print('调用 YOLOv5 训练器:', ' '.join(cmd))
        subprocess.run(cmd, check=True)
        return True
    except Exception as e:
        print('YOLOv5 调用失败：', e)
        return False


# fallback: minimal build + single forward check
if try_call_ultralytics() or try_call_yolov5():
    sys.exit(0)

print('未检测到 Ultralytics / YOLOv5 环境，进入回退模式：构建模型并进行一次前向检查（用于消融/调试）。')

try:
    import yaml
    from models.modules import build_model_from_cfg
    from PIL import Image
    import torch
except Exception as e:
    print('导入依赖失败：', e)
    print('请先安装 requirements.txt 中的依赖，或安装 ultralytics/yolov5 以完成训练。')
    sys.exit(1)

cfg_path = Path(args.cfg)
if not cfg_path.exists():
    print('配置文件不存在：', cfg_path)
    sys.exit(1)

with open(cfg_path, 'r', encoding='utf-8') as f:
    cfg = yaml.safe_load(f)

nc = cfg.get('nc', 1)
print('构建模型（回退模式）...')
model = build_model_from_cfg(str(cfg_path), nc=nc)

# run a dummy forward pass
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)
model.eval()
bs = 2
img = torch.randn(bs, 3, args.img, args.img, device=device)
try:
    with torch.no_grad():
        out = model.backbone(img)
        # model.head expect single feature, take last
        if isinstance(out, (list, tuple)):
            feat = out[-1]
        else:
            feat = out
        logits = model.head(feat)
    print('前向检查通过，head output shape =', logits.shape)
    print('注意：回退模式仅验证模型构建与前向逻辑，可用于消融实验的快速检测。要执行完整训练，请安装 Ultralytics 或 YOLOv5 并重新运行。')
except Exception as e:
    print('前向检查失败：', e)
    sys.exit(2)
