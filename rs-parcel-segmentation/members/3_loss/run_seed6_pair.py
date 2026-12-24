import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch

project = Path(__file__).resolve().parent
config = json.loads(
    (project / "runs/ce_lovasz_w1/config.json").read_text(
        encoding="utf-8"
    )
)

experiments = [
    ("ce_seed6", "ce"),
    ("ce_lovasz_w1_seed6", "ce_lovasz"),
]

if not torch.cuda.is_available():
    raise RuntimeError("未检测到 GPU，请使用 GPU 实例。")

for name, _ in experiments:
    folder = project / "runs" / name
    if folder.exists():
        raise RuntimeError(
            f"{folder} 已存在。请先检查已有结果，避免重复运行。"
        )

if config.get("ckpt"):
    raise RuntimeError("原配置包含 ckpt，需要先核对初始化方式。")

print("GPU：", torch.cuda.get_device_name(0), flush=True)
print("固定原训练/验证名单，训练随机种子改为 6。", flush=True)
print("顺序执行普通 CE，再执行 CE + Lovász。", flush=True)

for name, loss in experiments:
    out = project / "runs" / name
    out.mkdir(parents=True)

    for filename in [
        "train_lovasz.py", "lovasz_loss.py",
        "train_list.txt", "valid_list.txt",
    ]:
        shutil.copy2(project / filename, out / filename)

    command = [
        sys.executable, "-u", str(project / "train_lovasz.py"),
        "--data-root", config["data_root"],
        "--train-list", config["train_list"],
        "--val-list", config["val_list"],
        "--out", str(out),
        "--seed", "6",
        "--loss", loss,
        "--lovasz-weight", "1.0",
    ]

    for key in [
        "num_classes", "workers", "epochs", "batch_size",
        "lr", "weight_decay", "boundary_width",
    ]:
        command.extend([
            "--" + key.replace("_", "-"),
            str(config[key]),
        ])

    if config.get("no_amp", False):
        command.append("--no-amp")

    (out / "launch_args.json").write_text(
        json.dumps(command, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"\n开始：{name}", flush=True)

    with (out / "console.log").open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=project,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()

        code = process.wait()

    if code != 0:
        raise SystemExit(
            f"{name} 退出码为 {code}，请发送日志末尾。"
        )

    result = json.loads(
        (out / "best_eval.json").read_text(encoding="utf-8")
    )
    print(
        f"\n{name} 完成：最佳轮次 {result['epoch']}，"
        f"mIoU {result['miou']:.4%}",
        flush=True,
    )

print("\n种子 6 两组训练均已完成。", flush=True)
