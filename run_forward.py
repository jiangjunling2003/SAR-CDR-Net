"""Run a forward pass for a given model config to validate module wiring.
Usage:
python run_forward.py --cfg models/SAR-CDR-NET.yaml --img 640 --batch 2
"""
import argparse
import torch
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--cfg', required=True)
parser.add_argument('--img', type=int, default=640)
parser.add_argument('--batch', type=int, default=2)
parser.add_argument('--nc', type=int, default=1)
args = parser.parse_args()

cfg = Path(args.cfg)
if not cfg.exists():
    print('cfg not found:', cfg)
    raise SystemExit(1)

try:
    from models import build_model
except Exception as e:
    print('Failed to import models.build_model:', e)
    raise

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print('Building model from', cfg)
model = build_model(str(cfg), nc=args.nc, in_channels=3)
model.to(device)
model.eval()

bs = args.batch
img = torch.randn(bs, 3, args.img, args.img, device=device)
with torch.no_grad():
    out = None
    # use flexible forward: some prototype models return list of feats
    if hasattr(model, 'backbone') and hasattr(model, 'head'):
        feats = model.backbone(img)
        if hasattr(model, 'neck'):
            feats2 = model.neck(feats)
            # pick last
            feat = feats2[-1] if isinstance(feats2, (list, tuple)) else feats2
        else:
            feat = feats[-1] if isinstance(feats, (list, tuple)) else feats
        if hasattr(model, 'pca'):
            feat = model.pca(feat)
        out = model.head(feat)
    else:
        try:
            out = model(img)
        except Exception as e:
            print('Model forward failed:', e)
            raise

print('Forward OK. Output type:', type(out))
try:
    if hasattr(out, 'shape'):
        print('Output shape:', out.shape)
except Exception:
    pass

print('Done')
