#!/usr/bin/env python3
"""
数据集格式转换工具：COCO / VOC / YOLO -> YOLO（images + labels txt）
生成训练/验证/测试目录结构并输出 data/*.yaml 文件

示例：
python tools/convert_datasets.py --src /path/to/SSDD --format coco --dst data/SSDD --yaml data/SSDD.yaml
"""
import argparse
import os
import shutil
import json
from pathlib import Path
from xml.etree import ElementTree as ET


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def coco_to_yolo(src, dst_images, dst_labels, yaml_out, images_dir_name='images'):
    # src: path containing annotations/instances*.json and JPEGImages/ or images/
    src = Path(src)
    ann_dir = src / 'annotations'
    if not ann_dir.exists():
        raise FileNotFoundError(f'annotations dir not found in {src}')
    # use train/val/test splits if available
    for split in ['train', 'val', 'test']:
        ann_file = ann_dir / f'{split}.json'
        if not ann_file.exists():
            # try other names
            candidates = list(ann_dir.glob(f'*{split}*.json'))
            if candidates:
                ann_file = candidates[0]
        if not ann_file.exists():
            continue
        with open(ann_file, 'r', encoding='utf-8') as f:
            coco = json.load(f)
        images_map = {img['id']: img for img in coco['images']}
        categories = {cat['id']: i for i, cat in enumerate(coco['categories'])}
        # prepare dst folders
        imgs_out = Path(dst_images) / split
        lbls_out = Path(dst_labels) / split
        ensure_dir(imgs_out)
        ensure_dir(lbls_out)
        # copy images and write labels
        for ann in coco['annotations']:
            img = images_map[ann['image_id']]
            file_name = img['file_name']
            src_img = src / images_dir_name / file_name
            dst_img = imgs_out / file_name
            if src_img.exists():
                if not dst_img.exists():
                    shutil.copyfile(src_img, dst_img)
            # write label
            x, y, w, h = ann['bbox']
            img_w, img_h = img.get('width'), img.get('height')
            if not img_w or not img_h:
                # skip
                continue
            cx = (x + w / 2) / img_w
            cy = (y + h / 2) / img_h
            nw = w / img_w
            nh = h / img_h
            cls = categories.get(ann['category_id'], 0)
            txt_name = Path(file_name).with_suffix('.txt')
            with open(lbls_out / txt_name, 'a', encoding='utf-8') as fo:
                fo.write(f"{cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")
        print(f'Converted {ann_file} -> {imgs_out} + {lbls_out}')
    # write yaml
    yaml_content = {
        'path': str(Path(dst_images).parent),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/val',
        'nc': len(coco['categories']),
        'names': [c['name'] for c in coco['categories']],
    }
    with open(yaml_out, 'w', encoding='utf-8') as f:
        import yaml
        yaml.safe_dump(yaml_content, f)
    print(f'Wrote {yaml_out}')


def voc_to_yolo(src, dst_images, dst_labels, yaml_out):
    src = Path(src)
    annotations = list((src / 'Annotations').glob('*.xml')) if (src / 'Annotations').exists() else list(src.glob('*.xml'))
    categories = {}
    ensure_dir(dst_images)
    ensure_dir(dst_labels)
    for ann in annotations:
        tree = ET.parse(ann)
        root = tree.getroot()
        filename = root.find('filename').text
        size = root.find('size')
        w = int(size.find('width').text)
        h = int(size.find('height').text)
        objects = root.findall('object')
        # copy image
        possible_img = src / 'JPEGImages' / filename
        if not possible_img.exists():
            possible_img = src / filename
        if possible_img.exists():
            shutil.copyfile(possible_img, Path(dst_images) / filename)
        txt_lines = []
        for obj in objects:
            name = obj.find('name').text
            if name not in categories:
                categories[name] = len(categories)
            cls = categories[name]
            bb = obj.find('bndbox')
            xmin = int(bb.find('xmin').text)
            ymin = int(bb.find('ymin').text)
            xmax = int(bb.find('xmax').text)
            ymax = int(bb.find('ymax').text)
            cx = (xmin + xmax) / 2 / w
            cy = (ymin + ymax) / 2 / h
            nw = (xmax - xmin) / w
            nh = (ymax - ymin) / h
            txt_lines.append(f"{cls} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}\n")
        with open(Path(dst_labels) / Path(filename).with_suffix('.txt'), 'w', encoding='utf-8') as fo:
            fo.writelines(txt_lines)
    yaml_content = {
        'path': str(Path(dst_images).parent),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/val',
        'nc': len(categories),
        'names': [k for k, v in sorted(categories.items(), key=lambda x: x[1])]
    }
    with open(yaml_out, 'w', encoding='utf-8') as f:
        import yaml
        yaml.safe_dump(yaml_content, f)
    print(f'Wrote {yaml_out}')


def yolo_copy(src, dst_images, dst_labels, yaml_out):
    # assume src has images/ and labels/
    src = Path(src)
    # simply copy entire structure
    if (src / 'images').exists():
        shutil.copytree(src / 'images', Path(dst_images), dirs_exist_ok=True)
    if (src / 'labels').exists():
        shutil.copytree(src / 'labels', Path(dst_labels), dirs_exist_ok=True)
    # attempt to detect classes from labels
    classes = set()
    for p in Path(dst_labels).rglob('*.txt'):
        with open(p, 'r', encoding='utf-8') as f:
            for l in f:
                cls = int(l.split()[0])
                classes.add(cls)
    nc = max(classes) + 1 if classes else 1
    names = [f'class{i}' for i in range(nc)]
    yaml_content = {
        'path': str(Path(dst_images).parent),
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/val',
        'nc': nc,
        'names': names
    }
    with open(yaml_out, 'w', encoding='utf-8') as f:
        import yaml
        yaml.safe_dump(yaml_content, f)
    print(f'Wrote {yaml_out}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', required=True, help='source dataset root')
    parser.add_argument('--format', required=True, choices=['coco', 'voc', 'yolo'], help='source format')
    parser.add_argument('--dst', required=True, help='destination dataset folder under project (will create images/labels structure)')
    parser.add_argument('--yaml', required=True, help='output data yaml path')
    parser.add_argument('--images_dir', default='JPEGImages', help='source images dir name for COCO/VOC')
    args = parser.parse_args()

    dst = Path(args.dst)
    images_out = dst / 'images'
    labels_out = dst / 'labels'
    ensure_dir(images_out / 'train')
    ensure_dir(images_out / 'val')
    ensure_dir(images_out / 'test')
    ensure_dir(labels_out / 'train')
    ensure_dir(labels_out / 'val')
    ensure_dir(labels_out / 'test')

    if args.format == 'coco':
        coco_to_yolo(args.src, images_out, labels_out, args.yaml, images_dir_name=args.images_dir)
    elif args.format == 'voc':
        voc_to_yolo(args.src, images_out, labels_out, args.yaml)
    else:
        yolo_copy(args.src, images_out, labels_out, args.yaml)


if __name__ == '__main__':
    main()
