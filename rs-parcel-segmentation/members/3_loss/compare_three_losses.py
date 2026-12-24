import csv
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image, ImageDraw

from train import SegDataset, build_model, read_list
from show_errors import PALETTE, colorize, error_map

root = Path("/root/autodl-tmp")
runs = {
    "CE": Path("runs/ce_same_script_seed5"),
    "CE+Lovasz": Path("runs/ce_lovasz_w1"),
    "Weighted CE": Path("runs/weighted_ce_sqrt"),
}
out = Path("runs/final_loss_comparison/visuals")
out.mkdir(parents=True, exist_ok=True)

configs = {
    name: json.loads(
        (folder / "config.json").read_text(encoding="utf-8")
    )
    for name, folder in runs.items()
}
lists = {
    name: read_list(str(root), cfg["val_list"])
    for name, cfg in configs.items()
}
items = lists["CE"]
if any(value != items for value in lists.values()):
    raise RuntimeError("验证名单不一致，停止比较。")

dataset = SegDataset(str(root), items, False)
indices = {
    Path(image_path).stem: i
    for i, (image_path, _) in enumerate(items)
}

# 包含既有案例和 CE 筛选的困难案例，选图依据写入说明。
names = {"T100245", "T092853", "T133879", "T141018", "T133721"}
for path in (runs["CE"] / "errors").glob("*.png"):
    match = re.search(r"T\d+", path.stem)
    if match:
        names.add(match.group())

names = sorted(name for name in names if name in indices)
if not names:
    raise RuntimeError("验证名单中找不到选定样例。")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
models = {}

for name, folder in runs.items():
    cfg = configs[name]
    args = SimpleNamespace(
        arch=cfg["arch"],
        encoder=cfg["encoder"],
        encoder_weights=None,
        output_stride=cfg["output_stride"],
        atrous_rates=tuple(cfg["atrous_rates"]),
        num_classes=cfg["num_classes"],
    )
    model = build_model(args)
    checkpoint = torch.load(folder / "best.pth", map_location="cpu")
    model.load_state_dict(checkpoint.get("model", checkpoint))
    models[name] = model.to(device).eval()

rows = []
model_names = list(runs)

for number, name in enumerate(names, 1):
    index = indices[name]
    x, y = dataset[index]
    gt = y.numpy().astype(np.uint8)
    valid = gt != 255

    with torch.no_grad():
        batch = x.unsqueeze(0).to(device)
        preds = {
            key: model(batch).argmax(1)[0].cpu().numpy().astype(np.uint8)
            for key, model in models.items()
        }

    with Image.open(root / items[index][0]) as image:
        original = np.asarray(image.convert("RGB").resize((256, 256)))

    tiles = [
        [original, colorize(gt)] + [
            colorize(preds[key]) for key in model_names
        ],
        [original, colorize(gt)] + [
            error_map(gt, preds[key]) for key in model_names
        ],
    ]
    titles = [
        ["Image", "Ground truth"] + model_names,
        ["Image", "Ground truth"] + [
            key + " errors" for key in model_names
        ],
    ]

    tile_size, gap, row_height = 256, 10, 286
    canvas = Image.new("RGB", (1340, 620), "white")
    draw = ImageDraw.Draw(canvas)

    for row_index in range(2):
        top = row_index * row_height
        for column in range(5):
            left = gap + column * (tile_size + gap)
            draw.text(
                (left, top + 7), titles[row_index][column], fill="black"
            )
            canvas.paste(
                Image.fromarray(tiles[row_index][column]),
                (left, top + 26),
            )

    left = gap
    for label, title in [
        (0, "class 0"), (1, "class 1"), (2, "class 2"),
        (3, "class 3"), (255, "unlabeled"),
    ]:
        draw.rectangle(
            (left, 580, left + 12, 593), fill=PALETTE[label]
        )
        draw.text((left + 18, 580), title, fill="black")
        left += 130

    draw.text(
        (gap, 602),
        f"{name} | Errors: red=wrong, white=correct, gray=unlabeled",
        fill="black",
    )
    canvas.save(out / f"{number:02d}_{name}_three_losses.png")

    np.savez_compressed(
        out / f"{name}_masks.npz",
        gt=gt,
        ce=preds["CE"],
        ce_lovasz=preds["CE+Lovasz"],
        weighted_ce=preds["Weighted CE"],
    )

    for model_name, pred in preds.items():
        row = {"image": name, "model": model_name}
        for c in [0, 2, 3]:
            actual = gt == c
            count = int(actual.sum())
            intersection = int((actual & (pred == c)).sum())
            union = int(((actual | (pred == c)) & valid).sum())
            to_zero = int((actual & (pred == 0)).sum())

            row[f"c{c}_pixels"] = count
            row[f"c{c}_iou"] = intersection / union if union else ""
            row[f"c{c}_to0_rate"] = to_zero / count if count else ""

        # 固定 CE 原先错分到 0 的像素，追踪实验组改判结果。
        for c in [2, 3]:
            source = (gt == c) & (preds["CE"] == 0)
            row[f"ce_c{c}_to0_pixels"] = int(source.sum())
            row[f"c{c}_recovered_pixels"] = int(
                (source & (pred == c)).sum()
            )
            row[f"c{c}_still0_pixels"] = int(
                (source & (pred == 0)).sum()
            )
            row[f"c{c}_other_wrong_pixels"] = int(
                (source & (pred != c) & (pred != 0)).sum()
            )

        rows.append(row)

    print(f"已完成 {number}/{len(names)}：{name}", flush=True)

with (out / "sample_metrics.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

(out / "说明.txt").write_text(
    "样例由 CE 筛选的困难图块与此前选定图块合并得到。"
    "三组使用完全相同图块和有效标注。"
    "局部指标只用于解释这些样例，整体表现采用完整验证集结果。"
    "像素追踪固定 CE 将真实类别 2、3 错分到 0 的位置，"
    "统计各组恢复正确、仍为 0、转为其他错误类别的数量。",
    encoding="utf-8",
)

print("\n导出完成：", out.resolve())
