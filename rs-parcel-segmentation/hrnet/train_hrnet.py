#!/usr/bin/env python3
"""
遥感影像地块分割 —— 基线训练脚本 + HRNet 对比实验（PyTorch + segmentation_models_pytorch）

在纯净版基线上只加了一处：可选的模型（--arch / --encoder）。默认参数下与纯净版基线完全一致。
  基线      : --arch deeplabv3plus --encoder resnet50（默认）
  对照组 FPN+R50:   --arch fpn --encoder resnet50
  实验组 FPN+HRNet: --arch fpn --encoder tu-hrnet_w18
  实验组 HRNetV2:   --arch hrnetv2           （HRNet-W18 + 论文的 HRNetV2 分割头，本文件自己实现）

基线：DeepLabV3+ / ResNet50（ImageNet 预训练），标准 ASPP（空洞率 6/12/18，输出步长 16），
交叉熵（忽略 255），SGD lr 0.002 poly，batch 8，10 轮，混合精度。验证集 mIoU 60.01%（RTX 4090）。
用法见同目录 README.md。
"""
import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import segmentation_models_pytorch as smp

IGNORE = 255
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # ImageNet 预训练权重对应的归一化
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ----------------------------------------------------------------------------- 参数
def get_args():
    p = argparse.ArgumentParser(description="遥感地块分割基线训练脚本")
    # 数据
    p.add_argument("--data-root", required=True, help="数据集根目录（list 里的相对路径以它为起点）")
    p.add_argument("--train-list", default="train_list.txt")
    p.add_argument("--val-list", default="valid_list.txt")
    p.add_argument("--num-classes", type=int, default=4)
    p.add_argument("--out", required=True, help="本次实验的输出目录，例如 runs/baseline")
    p.add_argument("--seed", type=int, default=5)
    p.add_argument("--workers", type=int, default=8)
    # 训练
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=0, help="试跑用：跑这么多步就停（0 = 不限）")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.002, help="已在本数据上对比过：0.002 明显好于 0.01")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--no-amp", action="store_true", help="关闭混合精度")
    p.add_argument("--boundary-width", type=int, default=2, help="评估时拆边界/内部用的边界带宽（像素）")
    # HRNet 对比实验（默认值 = 基线）
    p.add_argument("--arch", default="deeplabv3plus", choices=["deeplabv3plus", "fpn", "hrnetv2"],
                   help="deeplabv3plus=基线；fpn=FPN 分割头；hrnetv2=HRNet 论文的 V2 分割头（只配 HRNet-W18）")
    p.add_argument("--encoder", default="resnet50", choices=["resnet50", "tu-hrnet_w18"],
                   help="骨干；DeepLabV3+ 只能用 resnet50")
    p.add_argument("--hrnet-width", type=int, default=18, choices=[18, 48],
                   help="HRNetV2 的宽度：18 = 轻量版（默认）；48 = 论文分割主力模型")
    p.add_argument("--check", action="store_true", help="只建模型、用随机输入跑一次前向，打印输出尺寸和参数量后退出")
    # 评估 / 推理
    p.add_argument("--val-limit", type=int, default=0, help="只评前 N 个 batch（试跑用）")
    p.add_argument("--eval-only", action="store_true", help="只评估，配合 --ckpt")
    p.add_argument("--ckpt", default="", help="权重路径")
    a = p.parse_args()
    # 基线固定设置（写进 config.json 备查）
    if a.arch == "deeplabv3plus" and a.encoder != "resnet50":
        raise SystemExit("DeepLabV3+ 只能配 resnet50（HRNet 不支持输出步长 16），HRNet 请用 --arch fpn 或 hrnetv2")
    if a.arch == "hrnetv2":
        a.encoder = f"hrnet_w{a.hrnet_width}"
    a.encoder_weights = "imagenet"
    a.output_stride = 16 if a.arch == "deeplabv3plus" else None
    a.atrous_rates = (6, 12, 18) if a.arch == "deeplabv3plus" else None
    a.loss = "ce"
    return a


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def worker_init(_):
    s = torch.initial_seed() % 2 ** 32
    random.seed(s)
    np.random.seed(s)


def resolve(root, path):
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    return Path(root) / p


# ----------------------------------------------------------------------------- 数据
def read_list(root, list_file):
    items = []
    with open(resolve(root, list_file), encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) >= 2:
                items.append((parts[0], parts[1]))
    return items


def load_label(path):
    # 无论 PNG 是 L 还是 P 模式，取出的都是类别编号
    return Image.fromarray(np.asarray(Image.open(path)).astype(np.uint8), mode="L")


def augment(img, lab):
    """复刻原公开基线的增强：水平翻转、Resize(300)、随机裁 256、10% 模糊、±15° 旋转。"""
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
        lab = lab.transpose(Image.FLIP_LEFT_RIGHT)
    img = img.resize((300, 300), Image.BILINEAR)
    lab = lab.resize((300, 300), Image.NEAREST)
    x0, y0 = random.randint(0, 300 - 256), random.randint(0, 300 - 256)
    img = img.crop((x0, y0, x0 + 256, y0 + 256))
    lab = lab.crop((x0, y0, x0 + 256, y0 + 256))
    if random.random() < 0.1:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))
    ang = random.uniform(-15, 15)
    img = img.rotate(ang, resample=Image.BILINEAR, fillcolor=(127, 127, 127))
    lab = lab.rotate(ang, resample=Image.NEAREST, fillcolor=IGNORE)  # 转出来的空白算未标注
    return img, lab


def to_tensor(img):
    x = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


class SegDataset(Dataset):
    def __init__(self, root, items, train):
        self.root, self.items, self.train = Path(root), items, train

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        ip, lp = self.items[i]
        img = Image.open(self.root / ip).convert("RGB")
        lab = load_label(self.root / lp)
        if self.train:
            img, lab = augment(img, lab)
        elif img.size != (256, 256):
            img = img.resize((256, 256), Image.BILINEAR)
            lab = lab.resize((256, 256), Image.NEAREST)
        y = torch.from_numpy(np.asarray(lab, dtype=np.int64).copy())
        return to_tensor(img), y


# ----------------------------------------------------------------------------- 模型
def set_atrous_rates(model, rates):
    """把 ASPP 三个空洞卷积分支的空洞率设为 rates。
    注意：SMP 的 DeepLabV3+ 默认是 12/24/36，这里按 DeepLabV3+ 论文（输出步长 16）设为标准的 6/12/18。"""
    aspp = [m for m in model.modules() if type(m).__name__ == "ASPP"]
    if not aspp:
        raise RuntimeError("模型里找不到 ASPP 模块")
    branches = list(aspp[0].convs)[1:4]
    if len(rates) != len(branches):
        raise ValueError(f"ASPP 需要 {len(branches)} 个空洞率")
    for r, br in zip(rates, branches):
        for c in br.modules():
            if isinstance(c, nn.Conv2d) and c.kernel_size == (3, 3):
                c.dilation, c.padding = (r, r), (r, r)


class HRNetV2Seg(nn.Module):
    """HRNet-W18 + HRNetV2 分割头（论文 Fig. 4(b)）：
    四条分支（1/4、1/8、1/16、1/32）都双线性上采样到 1/4，拼接（18+36+72+144=270 通道），
    1×1 卷积 + BN + ReLU 混合，再 1×1 卷积输出类别，最后上采样 4 倍回到原图大小。"""

    def __init__(self, num_classes, pretrained=True, name="hrnet_w18"):
        super().__init__()
        import timm
        try:  # feature_location="" 取四条分支本身的输出（不经过分类用的 incre 层）
            self.backbone = timm.create_model(name, pretrained=pretrained, features_only=True,
                                              feature_location="")
        except TypeError:
            print("[warn] 当前 timm 不支持 feature_location，改用默认特征（通道数会与论文不同）")
            self.backbone = timm.create_model(name, pretrained=pretrained, features_only=True)
        red, ch = self.backbone.feature_info.reduction(), self.backbone.feature_info.channels()
        self.idx = [i for i, r in enumerate(red) if r in (4, 8, 16, 32)]
        self.branch_channels = [ch[i] for i in self.idx]
        c = sum(self.branch_channels)
        self.head = nn.Sequential(
            nn.Conv2d(c, c, 1, bias=False), nn.BatchNorm2d(c), nn.ReLU(inplace=True),
            nn.Conv2d(c, num_classes, 1))

    def forward(self, x):
        H, W = x.shape[-2:]
        feats = self.backbone(x)
        feats = [feats[i] for i in self.idx]
        size = feats[0].shape[-2:]
        y = torch.cat([feats[0]] + [F.interpolate(f, size=size, mode="bilinear", align_corners=False)
                                    for f in feats[1:]], dim=1)
        return F.interpolate(self.head(y), size=(H, W), mode="bilinear", align_corners=False)


def build_model(a):
    """基线：DeepLabV3+ / ResNet50，输出步长 16，标准 ASPP 6/12/18。其余为 HRNet 对比实验。"""
    arch = getattr(a, "arch", "deeplabv3plus")
    enc = getattr(a, "encoder", "resnet50")
    weights = getattr(a, "encoder_weights", "imagenet")
    if arch == "deeplabv3plus":
        model = smp.DeepLabV3Plus(encoder_name="resnet50", encoder_weights=weights,
                                  encoder_output_stride=16, classes=a.num_classes)
        set_atrous_rates(model, (6, 12, 18))
    elif arch == "fpn":
        model = smp.FPN(encoder_name=enc, encoder_weights=weights, classes=a.num_classes)
    else:
        model = HRNetV2Seg(a.num_classes, pretrained=weights is not None, name=f"hrnet_w{getattr(a, 'hrnet_width', 18)}")
    return model


# ----------------------------------------------------------------------------- 损失
def boundary_mask(y, C, width):
    """地物边界：附近 width 像素内出现了另一个【有效】类别。和 255 相接不算边界。"""
    valid = y != IGNORE
    oh = F.one_hot(torch.where(valid, y, torch.zeros_like(y)), C).permute(0, 3, 1, 2).float()
    oh = oh * valid.unsqueeze(1)
    present = F.max_pool2d(oh, 2 * width + 1, stride=1, padding=width)
    return valid & (present.sum(1) >= 2)


class Criterion:
    """交叉熵，忽略 255，按有效像素取平均。"""
    def __init__(self, a, device):
        self.C = a.num_classes

    def __call__(self, logits, y):
        logits = logits.float()
        valid = y != IGNORE
        pix = F.cross_entropy(logits, y, ignore_index=IGNORE, reduction="none")
        w = valid.float()
        return (pix * w).sum() / w.sum().clamp_min(1e-6)


# ----------------------------------------------------------------------------- 评估
def predict_prob(model, x, amp):
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        prob = model(x).float().softmax(1)
    return prob


@torch.no_grad()
def evaluate(model, loader, a, device, amp):
    model.eval()
    C = a.num_classes
    cm = torch.zeros(C * C, dtype=torch.long, device=device)
    agg = torch.zeros(6, dtype=torch.long, device=device)  # 边界对/总，内部对/总，高置信数/高置信对
    for bi, (x, y) in enumerate(loader):
        if a.val_limit and bi >= a.val_limit:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        prob = predict_prob(model, x, amp)
        conf, pred = prob.max(1)
        valid = y != IGNORE
        cm += torch.bincount(y[valid] * C + pred[valid], minlength=C * C)
        ok = (pred == y) & valid
        bmask = boundary_mask(y, C, a.boundary_width)
        inner = valid & ~bmask
        hi = valid & (conf >= 0.95)
        agg += torch.stack([(ok & bmask).sum(), bmask.sum(), (ok & inner).sum(), inner.sum(),
                            hi.sum(), (ok & hi).sum()])
    cm = cm.view(C, C).cpu().double()
    tp = cm.diag()
    iou = tp / (cm.sum(0) + cm.sum(1) - tp).clamp_min(1)
    g = agg.cpu().double()
    n_valid = cm.sum().clamp_min(1)
    res = {
        "miou": iou.mean().item(),
        **{f"iou_{c}": iou[c].item() for c in range(C)},
        "acc_boundary": (g[0] / g[1].clamp_min(1)).item(),
        "acc_interior": (g[2] / g[3].clamp_min(1)).item(),
        "conf95_coverage": (g[4] / n_valid).item(),
        "conf95_acc": (g[5] / g[4].clamp_min(1)).item(),
        # 行 = 真实类别，列 = 预测类别，按行归一化（例：[3][0] = 类别 3 被分成类别 0 的比例）
        "confusion_row_norm": (cm / cm.sum(1, keepdim=True).clamp_min(1)).tolist(),
    }
    model.train()
    return res


# ----------------------------------------------------------------------------- 主流程
def main():
    a = get_args()
    seed_all(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (not a.no_amp) and device.type == "cuda"
    C = a.num_classes

    model = build_model(a).to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"[model] {a.arch} + {a.encoder}，参数量 {n_params:.2f}M", flush=True)
    if a.check:
        model.eval()
        with torch.no_grad():
            out_ = model(torch.randn(2, 3, 256, 256, device=device))
        print(f"[check] 输入 (2,3,256,256) → 输出 {tuple(out_.shape)}（应为 (2,{C},256,256)）")
        if isinstance(model, HRNetV2Seg):
            print(f"[check] HRNet 四条分支通道 = {model.branch_channels}（W18 应为 [18, 36, 72, 144]，W48 应为 [48, 96, 192, 384]）")
        return
    if a.ckpt:
        sd = torch.load(a.ckpt, map_location="cpu")
        model.load_state_dict(sd.get("model", sd))
        print(f"[ckpt] 已加载 {a.ckpt}")

    val_items = read_list(a.data_root, a.val_list)
    val_loader = DataLoader(SegDataset(a.data_root, val_items, False), batch_size=a.batch_size * 2,
                            shuffle=False, num_workers=a.workers, pin_memory=True)

    if a.eval_only:
        res = evaluate(model, val_loader, a, device, amp)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        (out / "eval.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
        return

    # ---- 训练数据
    train_items = read_list(a.data_root, a.train_list)
    train_ds = SegDataset(a.data_root, train_items, True)
    g = torch.Generator().manual_seed(a.seed)
    train_loader = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, drop_last=True, generator=g,
                              num_workers=a.workers, pin_memory=True, worker_init_fn=worker_init,
                              persistent_workers=a.workers > 0)
    criterion = Criterion(a, device)

    opt = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=0.9, weight_decay=a.weight_decay)
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
    except (AttributeError, TypeError):
        scaler = torch.cuda.amp.GradScaler(enabled=amp)

    steps_per_epoch = len(train_loader)
    total = a.epochs * steps_per_epoch
    if a.max_steps:
        total = min(total, a.max_steps)
    print(f"[train] {len(train_items)} 张训练图，每轮 {steps_per_epoch} 步，共 {total} 步；AMP={amp}", flush=True)

    (out / "config.json").write_text(json.dumps({
        **{k: v for k, v in vars(a).items()},
        "params_M": round(n_params, 2), "torch": torch.__version__, "smp": smp.__version__,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }, ensure_ascii=False, indent=2, default=str))

    log_path = out / "log.csv"
    fields = (["epoch", "step", "lr", "train_loss", "miou"] + [f"iou_{c}" for c in range(C)] +
              ["acc_boundary", "acc_interior", "conf95_coverage", "conf95_acc"] +
              [f"seen_px_{c}" for c in range(C)] + ["seen_px_255", "minutes", "max_mem_gb"])
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(fields)

    best, step, model_t0 = -1.0, 0, time.time()
    model.train()
    for epoch in range(1, a.epochs + 1):
        t0, loss_sum, n = time.time(), 0.0, 0
        seen = torch.zeros(C + 1, dtype=torch.long, device=device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            lr = a.lr * (1 - step / total) ** 0.9
            for pg in opt.param_groups:
                pg["lr"] = lr
            with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
                logits = model(x)
            loss = criterion(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

            b = torch.bincount(y.view(-1), minlength=256)
            seen += torch.cat([b[:C], b[IGNORE:IGNORE + 1]])
            loss_sum += loss.item()
            n += 1
            step += 1
            if step % 100 == 0:
                mem = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0
                el = time.time() - model_t0
                print(f"  epoch {epoch} step {step}/{total} loss {loss_sum / n:.4f} lr {lr:.5f} "
                      f"| {el / step:.3f}s/步，预计全部 {el / step * total / 3600:.1f} 小时 | 显存 {mem:.1f}G",
                      flush=True)
            if step >= total:
                break

        res = evaluate(model, val_loader, a, device, amp)
        mem = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0
        row = ([epoch, step, f"{lr:.6f}", f"{loss_sum / max(n, 1):.4f}", f"{res['miou']:.4f}"] +
               [f"{res[f'iou_{c}']:.4f}" for c in range(C)] +
               [f"{res[k]:.4f}" for k in ("acc_boundary", "acc_interior", "conf95_coverage", "conf95_acc")] +
               [int(v) for v in seen.tolist()] + [f"{(time.time() - t0) / 60:.1f}", f"{mem:.2f}"])
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(f"[eval] epoch {epoch}: mIoU {res['miou']:.4f} | " +
              " ".join(f"c{c} {res[f'iou_{c}']:.4f}" for c in range(C)), flush=True)

        torch.save({"model": model.state_dict(), "epoch": epoch}, out / "last.pth")
        if res["miou"] > best:
            best = res["miou"]
            torch.save({"model": model.state_dict(), "epoch": epoch}, out / "best.pth")
            (out / "best_eval.json").write_text(json.dumps({"epoch": epoch, **res}, ensure_ascii=False, indent=2))
        if step >= total:
            break
    print(f"[done] best mIoU = {best:.4f}，结果在 {out}")


if __name__ == "__main__":
    main()
