"""Training entrypoint (lightweight scaffold).

Usage example:
  python train.py --data data/my_dataset.yaml --cfg models/SAR-CDR-NET.yaml --weights ''

This script is a scaffold that demonstrates config parsing, dynamic module loading
and a minimal training loop placeholder. Replace internals with real training logic
or call into your preferred detection library (e.g., Ultralytics YOLOv8).
"""
import argparse
import os
import random
import torch
import yaml
from utils.config import load_yaml, dict_to_ns
from utils.model_factory import build_module
import torch.nn as nn
import numpy as np


class SimpleDetector(nn.Module):
    """Assemble backbone, neck, modules and head into a simple detector.

    This is a minimal assembler for experimentation and interface testing.
    """
    def __init__(self, backbone, neck, head, extra_modules=None):
        super().__init__()
        self.backbone = backbone
        self.neck = neck
        self.head = head
        self.extra_modules = nn.ModuleDict(extra_modules) if extra_modules else None

    def forward(self, x):
        feats = self.backbone(x)  # [C3, C4, C5]
        neck_feats = self.neck(feats) if self.neck is not None else feats
        # apply extra modules (if any) to each neck feature map if module supports it
        if self.extra_modules:
            processed = []
            for f in neck_feats:
                tmp = f
                for name, m in self.extra_modules.items():
                    try:
                        tmp = m(tmp)
                    except Exception:
                        # if module expects multi-scale, skip per-feature apply
                        pass
                processed.append(tmp)
            neck_feats = processed
        out = self.head(neck_feats)
        return out

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True, help='path to dataset yaml')
    p.add_argument('--cfg', required=True, help='model config yaml')
    p.add_argument('--weights', default='', help='initial weights (.pt)')
    default_device = 'cuda' if torch.cuda.is_available() else 'cpu'
    p.add_argument('--device', default=default_device, help='device to run on, e.g. cpu or cuda:0')
    p.add_argument('--amp', action='store_true', help='use automatic mixed precision')
    p.add_argument('--seed', type=int, default=42, help='random seed')
    p.add_argument('--deterministic', action='store_true', help='set deterministic cudnn behavior')
    p.add_argument('--save-dir', default='runs', help='where to save checkpoints')
    p.add_argument('--epochs', type=int, default=None, help='override epochs in config')
    return p.parse_args()

def build_model_from_cfg(cfg):
    # cfg is a dict loaded from YAML
    modules = cfg.get('model', {}).get('modules', [])
    # As an example, assemble a torch.nn.ModuleDict with module instances
    import torch.nn as nn
    md = nn.ModuleDict()
    for m in modules:
        print(f'Loading module: {m}')
        try:
            md[m] = build_module(m)
        except Exception as e:
            raise RuntimeError(f"Failed to build module '{m}': {e}")
    # Return placeholder network (module dict) — real code should build full detector
    return md

def main():
    args = parse_args()
    # set seeds
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if args.deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    data_cfg = load_yaml(args.data)
    model_cfg = load_yaml(args.cfg)
    print('Data cfg:', args.data)
    print('Model cfg:', args.cfg)

    # instantiate components
    # Build components from structured config
    mcfg = model_cfg.get('model', {})
    # Backbone
    backbone_cfg = mcfg.get('backbone', {})
    bname = backbone_cfg.get('name')
    bparams = {k: v for k, v in backbone_cfg.items() if k != 'name'}
    try:
        backbone = build_module(bname, **bparams)
    except Exception as e:
        raise RuntimeError(f'Error building backbone {bname}: {e}')

    # Neck
    neck_cfg = mcfg.get('neck', {})
    nname = neck_cfg.get('name')
    nparams = {k: v for k, v in neck_cfg.items() if k != 'name'}
    # If neck expects specific in_channels, try to infer from backbone via a dry run
    try:
        # perform a quick dry-run to infer backbone feature channels
        dummy_in_ch = backbone_cfg.get('in_ch', 1)
        dry_size = model_cfg.get('train', {}).get('img_size', 256)
        with torch.no_grad():
            dummy = torch.zeros((1, dummy_in_ch, dry_size, dry_size))
            feats = backbone(dummy)
        inferred_in_channels = tuple([int(f.shape[1]) for f in feats])
        # if user-provided in_channels doesn't match, override
        user_in_ch = nparams.get('in_channels')
        if user_in_ch is None or tuple(user_in_ch) != inferred_in_channels:
            nparams['in_channels'] = inferred_in_channels
    except Exception:
        # if dry run fails, proceed and let the neck builder raise a clear error
        pass
    try:
        neck = build_module(nname, **nparams)
    except Exception as e:
        raise RuntimeError(f'Error building neck {nname}: {e}')

    # Head
    head_cfg = mcfg.get('head', {})
    hname = head_cfg.get('name')
    hparams = {k: v for k, v in head_cfg.items() if k != 'name'}
    # ensure num_classes mapped
    if 'num_classes' in hparams:
        hparams['num_classes'] = data_cfg.get('nc', hparams['num_classes'])
    try:
        head = build_module(hname, **hparams)
    except Exception as e:
        raise RuntimeError(f'Error building head {hname}: {e}')

    # extra modules
    extra = {}
    for m in mcfg.get('modules', []):
        if isinstance(m, str):
            try:
                extra[m] = build_module(m)
            except Exception as e:
                raise RuntimeError(f'Error building module {m}: {e}')
        elif isinstance(m, dict):
            name = m.get('name')
            params = m.get('params', {})
            try:
                extra[name] = build_module(name, **params)
            except Exception as e:
                raise RuntimeError(f'Error building module {name}: {e}')

    detector = SimpleDetector(backbone, neck, head, extra_modules=extra)

    # If weights provided and file exists, attempt to load state_dict
    if args.weights:
        if not os.path.exists(args.weights):
            print(f"Warning: weights file '{args.weights}' not found, continuing from scratch.")
        else:
            try:
                sd = torch.load(args.weights, map_location='cpu')
                detector.load_state_dict(sd, strict=False)
                print('Loaded weights file:', args.weights)
            except Exception as e:
                print('Warning: could not load weights (attempted strict=False):', e)

    device = torch.device(args.device)
    detector.to(device)

    # --- DataLoader ---
    from datasets.yolo_dataset import YOLODataset, collate_fn
    data_yaml = load_yaml(args.data)
    train_images = data_yaml.get('train')
    val_images = data_yaml.get('val')
    # assume structure data/my_dataset.yaml paths point to images folder; labels in sibling labels/
    def images_to_labels(img_path):
        # convert images/.../train to labels/.../train by replacing 'images' with 'labels'
        return img_path.replace(os.path.sep + 'images' + os.path.sep, os.path.sep + 'labels' + os.path.sep)

    train_labels = None
    val_labels = None
    if train_images and os.path.exists(train_images):
        train_labels = train_images.replace(os.path.sep + 'images' + os.path.sep, os.path.sep + 'labels' + os.path.sep)
    if val_images and os.path.exists(val_images):
        val_labels = val_images.replace(os.path.sep + 'images' + os.path.sep, os.path.sep + 'labels' + os.path.sep)
    if not train_images or not os.path.exists(train_images):
        raise FileNotFoundError(f"Train images path '{train_images}' not found. Please run datasets/convert_to_yolo.py or fix '{args.data}'.")
    if not val_images or not os.path.exists(val_images):
        raise FileNotFoundError(f"Val images path '{val_images}' not found. Please run datasets/convert_to_yolo.py or fix '{args.data}'.")

    train_dataset = YOLODataset(train_images, train_labels, img_size=model_cfg.get('train', {}).get('img_size', 640))
    val_dataset = YOLODataset(val_images, val_labels, img_size=model_cfg.get('train', {}).get('img_size', 640))

    from torch.utils.data import DataLoader
    batch_size = model_cfg.get('train', {}).get('batch_size', 8)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    # --- optimizer / loss ---
    optimizer = torch.optim.Adam(detector.parameters(), lr=model_cfg.get('train', {}).get('lr', 1e-3))
    bce_loss = torch.nn.BCEWithLogitsLoss()
    l1_loss = torch.nn.L1Loss()

    epochs = model_cfg.get('train', {}).get('epochs', 1)
    save_dir = getattr(args, 'save_dir', 'runs')
    os.makedirs(save_dir, exist_ok=True)
    if args.epochs is not None:
        epochs = args.epochs

    # helper: encode targets per-scale
    def encode_targets_per_scale(boxes_list, feature_shapes):
        # boxes_list: list of (N,5) per image, normalized cx,cy,w,h
        # feature_shapes: list of (Hf,Wf) for each scale
        batch_cls = []
        batch_box = []
        for boxes in boxes_list:
            per_img_cls = []
            per_img_box = []
            for (Hf, Wf) in feature_shapes:
                cls_map = torch.zeros((1, 1, Hf, Wf), dtype=torch.float32)
                box_map = torch.zeros((1, 4, Hf, Wf), dtype=torch.float32)
                if boxes.numel() == 0:
                    per_img_cls.append(cls_map)
                    per_img_box.append(box_map)
                    continue
                for b in boxes:
                    cls_id = int(b[0].item())
                    cx, cy, bw, bh = b[1].item(), b[2].item(), b[3].item(), b[4].item()
                    x_cell = min(Wf-1, int(cx * Wf))
                    y_cell = min(Hf-1, int(cy * Hf))
                    cls_map[0, 0, y_cell, x_cell] = 1.0
                    # encode box as normalized offsets relative to cell (use simple representation)
                    box_map[0, 0, y_cell, x_cell] = cx * Wf - x_cell
                    box_map[0, 1, y_cell, x_cell] = cy * Hf - y_cell
                    box_map[0, 2, y_cell, x_cell] = bw
                    box_map[0, 3, y_cell, x_cell] = bh
                per_img_cls.append(cls_map)
                per_img_box.append(box_map)
            batch_cls.append(per_img_cls)
            batch_box.append(per_img_box)
        # stack per batch and per scale
        # result: list of tensors per scale: cls (B,1,Hf,Wf), box (B,4,Hf,Wf)
        scales = len(feature_shapes)
        cls_outs = []
        box_outs = []
        for s in range(scales):
            cls_s = torch.cat([batch_cls[i][s] for i in range(len(batch_cls))], dim=0)
            box_s = torch.cat([batch_box[i][s] for i in range(len(batch_box))], dim=0)
            cls_outs.append(cls_s)
            box_outs.append(box_s)
        return cls_outs, box_outs

    # training loop
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)
    for epoch in range(epochs):
        detector.train()
        running_loss = 0.0
        for i, (images, boxes_list) in enumerate(train_loader):
            images = images.to(device)
            # boxes_list: list of (Ni,5)
            with torch.cuda.amp.autocast(enabled=args.amp):
                outputs = detector(images)
                # outputs: {'cls':[B,1,Hf,Wf] x3, 'box':[B,4,Hf,Wf] x3}
                feature_shapes = [(t.shape[2], t.shape[3]) for t in outputs['cls']]
                cls_targets, box_targets = encode_targets_per_scale(boxes_list, feature_shapes)
                cls_targets = [ct.to(device) for ct in cls_targets]
                box_targets = [bt.to(device) for bt in box_targets]

                loss = torch.tensor(0.0, device=device)
                for s in range(len(outputs['cls'])):
                    pred_cls = outputs['cls'][s]
                    pred_box = outputs['box'][s]
                    tgt_cls = cls_targets[s]
                    tgt_box = box_targets[s]
                    loss_cls = bce_loss(pred_cls, tgt_cls)
                    # mask for positive locations
                    mask = tgt_cls > 0.5
                    if mask.sum() > 0:
                        try:
                            loss_box = l1_loss(pred_box[mask.expand_as(pred_box)], tgt_box[mask.expand_as(tgt_box)])
                        except Exception:
                            # fallback if shapes unexpected
                            loss_box = torch.tensor(0.0, device=device)
                    else:
                        loss_box = torch.tensor(0.0, device=device)
                    loss = loss + loss_cls + loss_box

            optimizer.zero_grad()
            if args.amp:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            running_loss += float(loss.item())
            if i % 10 == 0:
                print(f'Epoch {epoch+1}/{epochs} Batch {i}/{len(train_loader)} Loss {running_loss/(i+1):.4f}')

        # save checkpoint
        ckpt = os.path.join(save_dir, f'model_epoch{epoch+1}.pt')
        try:
            torch.save(detector.state_dict(), ckpt)
            print('Saved checkpoint', ckpt)
        except Exception as e:
            print('Warning: failed to save checkpoint:', e)

    print('Training complete')

if __name__ == '__main__':
    main()
