#!/usr/bin/env python3
"""
从验证集里挑出基线错得最典型的图，导出「原图 | 真值 | 预测 | 错误位置」四联图，做 PPT 用。

用法（和 train.py 放在同一个文件夹）：
  python show_errors.py --data-root /root/autodl-tmp --run runs/baseline_v2 --out runs/baseline_v2/errors

输出：
  errors/class3_XX_<图名>.png   类别 3 被分错最多的图
  errors/boundary_XX_<图名>.png 边界附近错得最多的图
  errors/summary.txt            每张图的统计，方便挑
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from train import IGNORE, SegDataset, boundary_mask, build_model, read_list

# 与之前 255 抽查图一致的配色；255 用灰色
PALETTE = {0: (225, 90, 48), 1: (227, 199, 77), 2: (59, 143, 77), 3: (54, 127, 202), IGNORE: (160, 160, 160)}


def colorize(mask):
    out = np.zeros(mask.shape + (3,), dtype=np.uint8)
    for k, c in PALETTE.items():
        out[mask == k] = c
    return out


def error_map(gt, pred):
    out = np.full(gt.shape + (3,), 255, dtype=np.uint8)  # 分对 = 白
    out[gt == IGNORE] = (160, 160, 160)  # 未标注 = 灰
    out[(gt != IGNORE) & (pred != gt)] = (220, 30, 30)  # 分错 = 红
    return out


def panel(img, gt, pred, title):
    tiles = [np.asarray(img.resize((256, 256))), colorize(gt), colorize(pred), error_map(gt, pred)]
    names = ["Image", "Ground truth", "Prediction", "Errors (red)"]
    W, pad, top = 256, 8, 26
    canvas = Image.new("RGB", (4 * W + 5 * pad, W + top + 22), "white")
    d = ImageDraw.Draw(canvas)
    for i, (t, n) in enumerate(zip(tiles, names)):
        x = pad + i * (W + pad)
        canvas.paste(Image.fromarray(t), (x, top))
        d.text((x, 6), n, fill="black")
    lx = pad
    for k, lab in [(0, "class 0"), (1, "class 1"), (2, "class 2"), (3, "class 3"), (IGNORE, "255 unlabeled")]:
        d.rectangle([lx, top + W + 6, lx + 12, top + W + 18], fill=PALETTE[k])
        d.text((lx + 16, top + W + 6), lab, fill="black")
        lx += 110
    d.text((4 * W + 5 * pad - 260, top + W + 6), title, fill="black")
    return canvas


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", required=True)
    p.add_argument("--run", required=True, help="训练输出目录，里面要有 config.json 和 best.pth")
    p.add_argument("--out", required=True)
    p.add_argument("--top", type=int, default=6, help="每类挑几张")
    p.add_argument("--min-valid", type=float, default=0.3, help="有效标注至少占这么多才参与挑选")
    p.add_argument("--workers", type=int, default=0, help="无卡模式内存小，保持 0")
    p.add_argument("--batch", type=int, default=4)
    a = p.parse_args()

    run = Path(a.run)
    cfg = json.loads((run / "config.json").read_text())
    margs = SimpleNamespace(arch=cfg["arch"], encoder=cfg["encoder"], encoder_weights=None,
                            output_stride=cfg["output_stride"], atrous_rates=tuple(cfg["atrous_rates"]),
                            num_classes=cfg["num_classes"])
    C, bw = cfg["num_classes"], cfg["boundary_width"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(margs)
    sd = torch.load(run / "best.pth", map_location="cpu")
    model.load_state_dict(sd.get("model", sd))
    model.to(device).eval()

    items = read_list(a.data_root, cfg["val_list"])
    loader = DataLoader(SegDataset(a.data_root, items, False), batch_size=a.batch, shuffle=False, num_workers=a.workers)
    torch.set_grad_enabled(False)

    stats, idx = [], 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            pred = model(x).argmax(1)
            valid = y != IGNORE
            bmask = boundary_mask(y, C, bw)
            wrong = valid & (pred != y)
            if idx % 400 == 0:
                print(f"  已处理 {idx}/{len(items)} 张", flush=True)
            for i in range(x.shape[0]):
                v = valid[i].sum().item()
                stats.append({
                    "i": idx, "name": Path(items[idx][0]).stem,
                    "valid_ratio": v / valid[i].numel(),
                    "acc": 1 - wrong[i].sum().item() / max(v, 1),
                    "c3_pixels": (y[i] == 3).sum().item(),
                    "c3_wrong": ((y[i] == 3) & wrong[i]).sum().item(),
                    "boundary_wrong": (bmask[i] & wrong[i]).sum().item(),
                })
                idx += 1

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pool = [s for s in stats if s["valid_ratio"] >= a.min_valid]
    picks = {
        "class3": sorted(pool, key=lambda s: -s["c3_wrong"])[:a.top],
        "boundary": sorted(pool, key=lambda s: -s["boundary_wrong"])[:a.top],
    }
    lines = []
    for kind, lst in picks.items():
        lines.append(f"== {kind} ==")
        for r, s in enumerate(lst, 1):
            x, y = loader.dataset[s["i"]]  # 只对挑中的图重新预测一次，不在内存里存全部结果
            s["pred"] = model(x.unsqueeze(0).to(device)).argmax(1)[0].cpu().numpy().astype(np.uint8)
            s["gt"] = y.numpy().astype(np.uint8)
            img = Image.open(Path(a.data_root) / items[s["i"]][0]).convert("RGB")
            title = f"{s['name']}  acc {s['acc'] * 100:.1f}%"
            panel(img, s["gt"], s["pred"], title).save(out / f"{kind}_{r:02d}_{s['name']}.png")
            c3 = f"{s['c3_wrong']}/{s['c3_pixels']}" if s["c3_pixels"] else "0/0"
            lines.append(f"{kind}_{r:02d}  {s['name']}  有效标注 {s['valid_ratio'] * 100:.0f}%  "
                         f"准确率 {s['acc'] * 100:.1f}%  类别3分错 {c3}  边界分错 {s['boundary_wrong']}")
    (out / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n已导出到 {out}")


if __name__ == "__main__":
    main()
