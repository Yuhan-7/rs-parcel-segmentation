import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from train import SegDataset, build_model, read_list

root = Path("/root/autodl-tmp")
runs = {
    "CE": Path("runs/ce_same_script_seed5"),
    "CE+Lovasz": Path("runs/ce_lovasz_w1"),
    "Weighted_CE": Path("runs/weighted_ce_sqrt"),
}
out = Path("runs/final_loss_comparison/full_validation")
out.mkdir(parents=True, exist_ok=True)

if not torch.cuda.is_available():
    raise RuntimeError("请在 GPU 模式下运行。")

device = torch.device("cuda")
configs = {
    name: json.loads((run / "config.json").read_text(encoding="utf-8"))
    for name, run in runs.items()
}
items = read_list(str(root), configs["CE"]["val_list"])

for name, cfg in configs.items():
    if read_list(str(root), cfg["val_list"]) != items:
        raise RuntimeError(f"{name} 的验证名单不同。")
    if cfg["num_classes"] != 4:
        raise RuntimeError("本脚本按四类任务编写。")
    if cfg.get("no_amp", False) != configs["CE"].get("no_amp", False):
        raise RuntimeError("三组 AMP 配置不同，需要先核对。")

loader = DataLoader(
    SegDataset(str(root), items, False),
    batch_size=configs["CE"]["batch_size"] * 2,
    shuffle=False,
    num_workers=4,
    pin_memory=True,
)
amp = not configs["CE"].get("no_amp", False)
models = {}

for name, run in runs.items():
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
    checkpoint = torch.load(run / "best.pth", map_location="cpu")
    model.load_state_dict(checkpoint.get("model", checkpoint))
    models[name] = model.to(device).eval()

matrices = {
    name: torch.zeros(16, dtype=torch.int64, device=device)
    for name in runs
}

fields = [
    "ce_to0_total", "recovered", "still0", "other_wrong",
    "ce_correct_total", "new_missed",
    "ce_false_positive_total", "removed_false_positive",
    "new_false_positive",
]
tracking = {
    (name, c): {key: 0 for key in fields}
    for name in runs if name != "CE"
    for c in [2, 3]
}

processed = 0
with torch.inference_mode():
    for batch_index, (x, y) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        valid = y != 255
        preds = {}

        for name, model in models.items():
            with torch.autocast(
                "cuda", dtype=torch.float16, enabled=amp
            ):
                logits = model(x)
            pred = logits.float().softmax(1).argmax(1)
            preds[name] = pred
            matrices[name] += torch.bincount(
                y[valid] * 4 + pred[valid], minlength=16
            )

        ce = preds["CE"]
        for name, pred in preds.items():
            if name == "CE":
                continue
            for c in [2, 3]:
                record = tracking[(name, c)]
                source = (y == c) & (ce == 0)
                ce_correct = (y == c) & (ce == c)
                ce_fp = valid & (y != c) & (ce == c)

                masks = {
                    "ce_to0_total": source,
                    "recovered": source & (pred == c),
                    "still0": source & (pred == 0),
                    "other_wrong": source & (pred != c) & (pred != 0),
                    "ce_correct_total": ce_correct,
                    "new_missed": ce_correct & (pred != c),
                    "ce_false_positive_total": ce_fp,
                    "removed_false_positive": ce_fp & (pred != c),
                    "new_false_positive": (
                        valid & (y != c) & (ce != c) & (pred == c)
                    ),
                }
                for key, mask in masks.items():
                    record[key] += int(mask.sum().item())

        processed += y.shape[0]
        if batch_index % 25 == 0 or processed == len(items):
            print(f"已分析 {processed}/{len(items)} 张", flush=True)

metrics = []
checks = []

for name, matrix in matrices.items():
    cm = matrix.reshape(4, 4).cpu().numpy()
    tp = np.diag(cm).astype(float)
    actual = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    union = actual + predicted - tp

    iou = np.divide(
        tp, union, out=np.zeros(4), where=union > 0
    )
    recall = np.divide(
        tp, actual, out=np.zeros(4), where=actual > 0
    )
    precision = np.divide(
        tp, predicted, out=np.zeros(4), where=predicted > 0
    )
    norm = np.divide(
        cm, actual[:, None],
        out=np.zeros((4, 4), dtype=float),
        where=actual[:, None] > 0,
    )

    row = {
        "model": name,
        "miou": float(iou.mean()),
        "2_to_0": float(norm[2, 0]),
        "3_to_0": float(norm[3, 0]),
    }
    for c in range(4):
        row[f"iou_{c}"] = float(iou[c])
        row[f"recall_{c}"] = float(recall[c])
        row[f"precision_{c}"] = float(precision[c])
    metrics.append(row)

    np.savetxt(
        out / f"{name}_confusion_counts.csv",
        cm, fmt="%d", delimiter=",",
    )
    np.savetxt(
        out / f"{name}_confusion_row_norm.csv",
        norm, fmt="%.10f", delimiter=",",
    )

    saved = json.loads(
        (runs[name] / "best_eval.json").read_text(encoding="utf-8")
    )
    saved_norm = np.asarray(saved["confusion_row_norm"])
    delta = max(
        abs(row["miou"] - saved["miou"]),
        max(abs(iou[c] - saved[f"iou_{c}"]) for c in range(4)),
        float(np.max(np.abs(norm - saved_norm))),
    )
    checks.append({
        "model": name,
        "max_metric_difference": float(delta),
        "matches_within_1e_minus_6": bool(delta <= 1e-6),
    })

    print(
        f"{name}: mIoU={row['miou']:.4%}, "
        f"2→0={row['2_to_0']:.4%}, "
        f"3→0={row['3_to_0']:.4%}"
    )

track_rows = []
for (name, c), record in tracking.items():
    total = record["ce_to0_total"]
    assert (
        record["recovered"]
        + record["still0"]
        + record["other_wrong"]
        == total
    )
    row = {"model": name, "true_class": c, **record}
    for key in ["recovered", "still0", "other_wrong"]:
        row[key + "_rate"] = record[key] / total if total else ""
    track_rows.append(row)

for filename, rows in [
    ("full_metrics.csv", metrics),
    ("pixel_transitions.csv", track_rows),
]:
    with (out / filename).open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

(out / "evaluation_consistency.json").write_text(
    json.dumps(checks, ensure_ascii=False, indent=2),
    encoding="utf-8",
)

print("\n固定 CE 原先错分到 0 的像素")
for row in track_rows:
    print(
        f"{row['model']}，真实类别 {row['true_class']}："
        f"原错分 {row['ce_to0_total']} 个；"
        f"修正 {row['recovered_rate']:.2%}；"
        f"仍为0 {row['still0_rate']:.2%}；"
        f"转成其他错分 {row['other_wrong_rate']:.2%}"
    )

print("\n与已保存评估结果的核对")
for check in checks:
    print(check)

print("\n保存位置：", out.resolve())
