"""从验证集里挑出"低覆盖率"的图：有效标注比例在 (0, 10%) 之间（有效 = 标签不是 255）。
结果写到 low_cov_valid.txt（格式和 valid_list.txt 一样），可直接给 train.py --val-list 用。

用法：python make_low_cov_list.py --data-root /root/autodl-tmp
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

p = argparse.ArgumentParser()
p.add_argument("--data-root", required=True)
p.add_argument("--val-list", default="valid_list.txt")
p.add_argument("--low", type=float, default=0.0)
p.add_argument("--high", type=float, default=0.10)
p.add_argument("--out", default="low_cov_valid.txt")
a = p.parse_args()

root = Path(a.data_root)
lst = Path(a.val_list) if Path(a.val_list).exists() else root / a.val_list
lines = [l for l in lst.read_text(encoding="utf-8").splitlines() if len(l.split()) >= 2]

keep, n_zero, n_full = [], 0, 0
for line in lines:
    lab = np.asarray(Image.open(root / line.split()[1]))
    r = float((lab != 255).mean())
    if r == 0:
        n_zero += 1
    if a.low < r < a.high:
        keep.append(line)
    if r >= a.high:
        n_full += 1

Path(a.out).write_text("\n".join(keep) + "\n", encoding="utf-8")
print(f"验证集共 {len(lines)} 张：完全没标注 {n_zero} 张，"
      f"有效比例在 ({a.low:.0%}, {a.high:.0%}) 的 {len(keep)} 张，≥{a.high:.0%} 的 {n_full} 张")
print(f"已写入 {a.out}")
