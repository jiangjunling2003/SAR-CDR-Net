"""Evaluate model on YOLO-style val set and compute mAP (single-class).

Usage:
  python evaluate.py --data data/my_dataset.yaml --cfg models/SAR-CDR-NET.yaml --weights runs/model_epoch1.pt

This script builds the model from config, loads weights, runs inference on
the val set and computes AP@IoU (default 0.5). The implementation is simple
and tailored to the project's head/decoder format.
"""
import argparse
import os
import torch
from utils.config import load_yaml
from utils.model_factory import build_module
from datasets.yolo_dataset import YOLODataset, collate_fn
from utils.metrics import compute_map, xywhn_to_xyxy
import sys


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--cfg', required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--conf-thres', type=float, default=0.25)
    p.add_argument('--iou-thres', type=float, default=0.5)
    p.add_argument('--img-size', type=int, default=640)
    default_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    p.add_argument('--device', default=default_device)
    return p.parse_args()


def decode_outputs(outputs, img_size, conf_thres=0.25):
    # outputs: {'cls':[B,1,H,W] x3, 'box':[B,4,H,W] x3}
    B = outputs['cls'][0].shape[0]
    preds_all = []  # list per image
    for b in range(B):
        preds_img = []
        for s in range(len(outputs['cls'])):
            cls_map = outputs['cls'][s][b]  # (1,H,W)
            box_map = outputs['box'][s][b]  # (4,H,W)
            Hf = cls_map.shape[1]
            Wf = cls_map.shape[2]
            scores = torch.sigmoid(cls_map[0])
            # iterate over cells above threshold
            ys, xs = torch.where(scores > conf_thres)
            for yi, xi in zip(ys.tolist(), xs.tolist()):
                score = scores[yi, xi].item()
                # decode box: we assume encoding used in train.py
                off_x = box_map[0, yi, xi].item()
                off_y = box_map[1, yi, xi].item()
                bw = box_map[2, yi, xi].item()
                bh = box_map[3, yi, xi].item()
                cx = (xi + off_x) / float(Wf)
                cy = (yi + off_y) / float(Hf)
                # bw,bh already normalized in our encoder
                box_xyxy = xywhn_to_xyxy([cx, cy, bw, bh], (img_size, img_size))
                preds_img.append({'score': score, 'bbox': box_xyxy})
        preds_all.append(preds_img)
    return preds_all


def main():
    args = parse_args()
    data_cfg = load_yaml(args.data)
    model_cfg = load_yaml(args.cfg)

    # Build model components (similar to train.py)
    mcfg = model_cfg.get('model', {})
    bcfg = mcfg.get('backbone', {})
    try:
        backbone = build_module(bcfg.get('name'), **{k:v for k,v in bcfg.items() if k!='name'})
    except Exception as e:
        raise RuntimeError(f'Error building backbone: {e}')
    ncfg = mcfg.get('neck', {})
    try:
        neck = build_module(ncfg.get('name'), **{k:v for k,v in ncfg.items() if k!='name'})
    except Exception as e:
        raise RuntimeError(f'Error building neck: {e}')
    hcfg = mcfg.get('head', {})
    try:
        head = build_module(hcfg.get('name'), **{k:v for k,v in hcfg.items() if k!='name'})
    except Exception as e:
        raise RuntimeError(f'Error building head: {e}')
    extra = {}
    for m in mcfg.get('modules', []):
        if isinstance(m, str):
            try:
                extra[m] = build_module(m)
            except Exception as e:
                raise RuntimeError(f'Error building module {m}: {e}')
        else:
            try:
                extra[m.get('name')] = build_module(m.get('name'), **m.get('params', {}))
            except Exception as e:
                raise RuntimeError(f'Error building module {m.get("name")}: {e}')

    from train import SimpleDetector
    detector = SimpleDetector(backbone, neck, head, extra_modules=extra)

    device = torch.device(args.device)
    detector.to(device)
    # load weights
    if not os.path.exists(args.weights):
        print(f"Weights file '{args.weights}' not found", file=sys.stderr)
        sys.exit(2)
    sd = torch.load(args.weights, map_location=device)
    try:
        detector.load_state_dict(sd)
    except Exception:
        detector.load_state_dict(sd, strict=False)

    # dataset
    data_yaml = load_yaml(args.data)
    val_images = data_yaml.get('val')
    if not val_images or not os.path.exists(val_images):
        raise FileNotFoundError(f"Val images path '{val_images}' not found. Please check '{args.data}' and run datasets/convert_to_yolo.py if needed.")
    val_labels = val_images.replace(os.path.sep + 'images' + os.path.sep, os.path.sep + 'labels' + os.path.sep)
    val_ds = YOLODataset(val_images, val_labels, img_size=args.img_size)
    from torch.utils.data import DataLoader
    val_loader = DataLoader(val_ds, batch_size=1, collate_fn=collate_fn)

    detector.eval()
    all_preds = []  # list of dicts {image_id, score, bbox}
    all_gts = []
    img_id = 0
    with torch.no_grad():
        for images, boxes in val_loader:
            images = images.to(device)
            out = detector(images)
            preds_batch = decode_outputs(out, args.img_size, conf_thres=args.conf_thres)
            # append preds
            for p in preds_batch[0]:
                all_preds.append({'image_id': img_id, 'score': p['score'], 'bbox': p['bbox']})
            # append gts
            for b in boxes:
                for row in b.tolist():
                    if len(row) == 0:
                        continue
                # boxes are (N,5) normalized [cls,cx,cy,w,h]
            # convert gt boxes
            for g in boxes[0]:
                if g.numel() == 0:
                    continue
                cx, cy, w, h = float(g[1]), float(g[2]), float(g[3]), float(g[4])
                xyxy = xywhn_to_xyxy([cx, cy, w, h], (args.img_size, args.img_size))
                all_gts.append({'image_id': img_id, 'bbox': xyxy})
            img_id += 1

    metrics = compute_map(all_preds, all_gts, iou_thresh=args.iou_thres)
    print('Evaluation results:')
    print(f"AP@{args.iou_thres}: {metrics['AP']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")


if __name__ == '__main__':
    main()
