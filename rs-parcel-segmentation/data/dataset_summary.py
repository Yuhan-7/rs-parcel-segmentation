"""
数据集结构统计脚本
用法：python dataset_summary.py 数据集文件夹路径
例如：python dataset_summary.py D:/data/PALM
运行后在当前目录生成 dataset_summary.txt，把它发给 Claude 即可。
需要：pip install pillow numpy  （pandas 可选，用于读 csv/xlsx）
"""
import os
import sys
import random
from collections import Counter, defaultdict

try:
    from PIL import Image
    import numpy as np
except ImportError:
    print("请先安装：pip install pillow numpy")
    sys.exit(1)

try:
    import pandas as pd
except ImportError:
    pd = None

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
TABLE_EXT = {".csv", ".xlsx", ".xls", ".txt"}
SAMPLE_PER_DIR = 20  # 每个文件夹抽样多少张图看尺寸和像素值

root = sys.argv[1] if len(sys.argv) > 1 else "."
out_lines = []


def log(s=""):
    print(s)
    out_lines.append(str(s))


log(f"数据集根目录：{os.path.abspath(root)}")
log("=" * 60)

# 1. 目录结构 + 每个文件夹的文件数量和类型
log("\n【1. 目录结构与文件数量】")
dir_images = defaultdict(list)
tables = []
for dirpath, dirnames, filenames in os.walk(root):
    dirnames.sort()
    depth = os.path.relpath(dirpath, root).count(os.sep)
    rel = os.path.relpath(dirpath, root)
    ext_count = Counter(os.path.splitext(f)[1].lower() for f in filenames)
    if depth <= 4:
        exts = ", ".join(f"{e or '无后缀'}:{n}" for e, n in ext_count.most_common())
        log(f"{'  ' * depth}{rel}/  共 {len(filenames)} 个文件  [{exts}]")
        # 列出前 3 个文件名，帮助看命名规律
        for f in sorted(filenames)[:3]:
            log(f"{'  ' * depth}    例：{f}")
    for f in filenames:
        ext = os.path.splitext(f)[1].lower()
        full = os.path.join(dirpath, f)
        if ext in IMG_EXT:
            dir_images[dirpath].append(full)
        elif ext in TABLE_EXT:
            tables.append(full)

# 2. 每个图片文件夹：尺寸、模式、像素取值（判断是不是标注图）
log("\n【2. 图片抽样统计（每个文件夹抽样）】")
for d, files in sorted(dir_images.items()):
    rel = os.path.relpath(d, root)
    sample = random.sample(files, min(SAMPLE_PER_DIR, len(files)))
    sizes, modes = Counter(), Counter()
    uniq_vals = Counter()
    for f in sample:
        try:
            im = Image.open(f)
            sizes[im.size] += 1
            modes[im.mode] += 1
            if im.mode in ("L", "P", "1", "I", "I;16"):
                arr = np.array(im)
                vals = np.unique(arr)
                if len(vals) <= 50:  # 取值少 → 很可能是标注掩码
                    for v in vals:
                        uniq_vals[int(v)] += 1
        except Exception as e:
            log(f"  读取失败 {f}: {e}")
    log(f"\n{rel}/  共 {len(files)} 张")
    log(f"  尺寸(宽x高)：{dict(sizes.most_common(5))}")
    log(f"  颜色模式：{dict(modes)}")
    if uniq_vals:
        log(f"  像素取值（疑似标注图，值:出现在几张样本里）：{dict(sorted(uniq_vals.items()))}")

# 3. 标注图的类别像素占比（对取值少的文件夹多抽一些算比例）
log("\n【3. 疑似标注图的类别像素占比（抽样 200 张）】")
for d, files in sorted(dir_images.items()):
    probe = Image.open(files[0])
    if probe.mode not in ("L", "P", "1", "I", "I;16"):
        continue
    if len(np.unique(np.array(probe))) > 50:
        continue
    total = Counter()
    for f in random.sample(files, min(200, len(files))):
        try:
            arr = np.array(Image.open(f))
            v, c = np.unique(arr, return_counts=True)
            for vi, ci in zip(v, c):
                total[int(vi)] += int(ci)
        except Exception:
            pass
    s = sum(total.values())
    if s:
        ratio = {k: f"{v / s * 100:.2f}%" for k, v in sorted(total.items())}
        log(f"{os.path.relpath(d, root)}/  {ratio}")

# 4. 表格类标签文件
log("\n【4. 标签表格文件】")
for t in tables[:20]:
    rel = os.path.relpath(t, root)
    log(f"\n{rel}")
    try:
        if pd is not None and t.lower().endswith((".csv", ".xlsx", ".xls")):
            df = pd.read_csv(t) if t.lower().endswith(".csv") else pd.read_excel(t)
            log(f"  行数：{len(df)}，列：{list(df.columns)}")
            log(df.head(5).to_string())
            for col in df.columns:
                if df[col].nunique() <= 20:
                    log(f"  列 {col} 取值分布：{df[col].value_counts().to_dict()}")
        else:
            with open(t, encoding="utf-8", errors="ignore") as fh:
                lines = fh.readlines()
            log(f"  行数：{len(lines)}，前 5 行：")
            for line in lines[:5]:
                log("    " + line.rstrip())
    except Exception as e:
        log(f"  读取失败：{e}")

with open("dataset_summary.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(out_lines))
print("\n已生成 dataset_summary.txt，把它发给 Claude 即可。")
