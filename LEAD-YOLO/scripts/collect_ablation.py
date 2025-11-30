"""简单的消融结果收集器：
扫描 `runs/ablation` 下的日志文件并搜索关键指标（例如 mAP, precision, recall），把摘要写入 `runs/ablation_summary.csv`。
这是一个轻量的解析脚本：针对不同训练器输出格式可能需要调整正则。
"""
import re
from pathlib import Path
import csv

LOG_DIR = Path('runs/ablation')
OUT_CSV = LOG_DIR / 'ablation_summary.csv'

metrics_patterns = {
    'mAP': re.compile(r"mAP@[0-9.]+\s*=\s*([0-9.]+)", re.IGNORECASE),
    'mAP50': re.compile(r"mAP\s*50\s*:\s*([0-9.]+)", re.IGNORECASE),
    'Precision': re.compile(r"Precision\s*:\s*([0-9.]+)", re.IGNORECASE),
    'Recall': re.compile(r"Recall\s*:\s*([0-9.]+)", re.IGNORECASE),
}

rows = []
for p in sorted(LOG_DIR.glob('*.log')):
    text = p.read_text(encoding='utf-8', errors='ignore')
    row = {'exp': p.stem}
    for k, pat in metrics_patterns.items():
        m = pat.search(text)
        row[k] = float(m.group(1)) if m else ''
    rows.append(row)

if not rows:
    print('No logs found in', LOG_DIR)
else:
    with OUT_CSV.open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        header = ['exp'] + list(metrics_patterns.keys())
        writer.writerow(header)
        for r in rows:
            writer.writerow([r.get(h, '') for h in header])
    print('Wrote summary to', OUT_CSV)
