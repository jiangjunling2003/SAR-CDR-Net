import numpy as np
import math

def xywhn_to_xyxy(box, img_size):
    # box: [cx, cy, w, h] normalized (0-1)
    cx, cy, w, h = box
    W, H = img_size
    x1 = (cx - w/2.0) * W
    y1 = (cy - h/2.0) * H
    x2 = (cx + w/2.0) * W
    y2 = (cy + h/2.0) * H
    return [x1, y1, x2, y2]

def iou_xyxy(box1, box2):
    # boxes: [x1,y1,x2,y2]
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    area1 = max(0.0, box1[2]-box1[0]) * max(0.0, box1[3]-box1[1])
    area2 = max(0.0, box2[2]-box2[0]) * max(0.0, box2[3]-box2[1])
    union = area1 + area2 - inter
    if union <= 0:
        return 0.0
    return inter / union

def ap_from_pr(recall, precision):
    # Compute AP as area under P-R curve using trapezoidal rule
    # Ensure monotonic precision
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for i in range(mpre.size-2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i+1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = 0.0
    for i in idx:
        ap += (mrec[i+1] - mrec[i]) * mpre[i+1]
    return ap

def compute_map(preds, gts, iou_thresh=0.5):
    """
    preds: list of dict {image_id:int, score:float, bbox:[x1,y1,x2,y2]}
    gts: list of dict {image_id:int, bbox:[x1,y1,x2,y2]}
    returns: dict with AP, precision, recall
    This implementation assumes single-class detection.
    """
    # group gts by image
    gt_by_image = {}
    for g in gts:
        gt_by_image.setdefault(g['image_id'], []).append({'bbox':g['bbox'], 'matched':False})

    # sort preds by score desc
    preds = sorted(preds, key=lambda x: x['score'], reverse=True)
    tp = np.zeros(len(preds))
    fp = np.zeros(len(preds))

    for i, p in enumerate(preds):
        img_id = p['image_id']
        pred_box = p['bbox']
        best_iou = 0.0
        best_gt = None
        if img_id in gt_by_image:
            for gt in gt_by_image[img_id]:
                if gt['matched']:
                    continue
                iou = iou_xyxy(pred_box, gt['bbox'])
                if iou > best_iou:
                    best_iou = iou
                    best_gt = gt
        if best_iou >= iou_thresh and best_gt is not None:
            tp[i] = 1
            best_gt['matched'] = True
        else:
            fp[i] = 1

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / (len(gts) + 1e-8)
    precisions = cum_tp / (cum_tp + cum_fp + 1e-8)

    if len(recalls) == 0:
        return {'AP':0.0, 'precision':0.0, 'recall':0.0}

    ap = ap_from_pr(recalls, precisions)
    return {'AP': float(ap), 'precision': float(precisions[-1]) if precisions.size>0 else 0.0, 'recall': float(recalls[-1]) if recalls.size>0 else 0.0}
