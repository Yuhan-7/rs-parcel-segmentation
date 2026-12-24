#!/usr/bin/env python3
"""
遥感影像地块分割 —— 全组统一训练脚本（PyTorch + segmentation_models_pytorch）

原则：每个人只改命令行开关，不改代码主体；除了自己负责的那个开关，其余参数和基线保持一致。
用法见同目录 README.md。
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

import segmentation_models_pytorch as smp

IGNORE = 255
STRONG_AUG = False
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)  # ImageNet 预训练权重对应的归一化
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


# ----------------------------------------------------------------------------- 参数
def get_args():
    p = argparse.ArgumentParser(description="遥感地块分割统一训练脚本")
    # 数据
    p.add_argument("--data-root", required=True, help="数据集根目录（list 里的相对路径以它为起点）")
    p.add_argument("--train-list", default="train_list.txt")
    p.add_argument("--val-list", default="valid_list.txt")
    p.add_argument("--num-classes", type=int, default=4)
    p.add_argument("--out", required=True, help="本次实验的输出目录，例如 runs/baseline")
    p.add_argument("--seed", type=int, default=5)
    p.add_argument("--workers", type=int, default=8)
    # 模型
    p.add_argument("--arch", default="deeplabv3plus", choices=["deeplabv3plus", "fpn", "unet"],
                   help="分割模型；HRNet 接不进 DeepLabV3+ 时再改用 fpn/unet（汇报写成整套模型对照）")
    p.add_argument("--encoder", default="resnet50",
                   help="骨干：resnet50（默认）/ tu-xception65 / tu-hrnet_w18 / mobilenet_v2 ...")
    p.add_argument("--encoder-weights", default="imagenet", help="预训练权重；填 none 表示从头训")
    p.add_argument("--output-stride", type=int, default=16, choices=[8, 16])
    p.add_argument("--atrous-rates", default="6,12,18", help="【2 号】ASPP 三个空洞率，标准为 6,12,18")
    p.add_argument("--aspp", default="std", choices=["std", "cafa"], help="【2 号】std = 标准 ASPP；cafa = CAFA-ASPP（cafa_aspp.py）")
    # 训练
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--max-steps", type=int, default=0, help="试跑用：跑这么多步就停（0 = 不限）")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=0.002, help="已在本数据上对比过：0.002 明显好于 0.01")
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--head-only", action="store_true",
                   help="【拓展·Kang 解耦】冻结编码器和解码器（含 BN 统计量），只训练最后的分割头；配合 --ckpt 使用")
    p.add_argument("--ema", type=float, default=0.0,
                   help="【拓展】权重滑动平均（EMA）衰减率，如 0.9995；0 = 关。开启后每轮评估、保存的都是 EMA 权重")
    p.add_argument("--no-amp", action="store_true", help="关闭混合精度")
    # 1 号：采样 + CutMix
    p.add_argument("--sampler", default="random", choices=["random", "class", "coverage"],
                   help="【1 号】random=均匀；class=按类别稀缺度加权；coverage=按有效标注比例加权")
    p.add_argument("--sampler-power", type=float, default=0.5, help="【1 号】加权强度，0.5 为温和")
    p.add_argument("--strong-aug", action="store_true", help="加上下翻转、0.75~1.25 随机缩放、颜色扰动")
    p.add_argument("--cutmix", type=float, default=0.0, help="【1 号】每个 batch 做 CutMix 的概率，0 = 关")
    # 3 号：损失
    p.add_argument("--loss", default="ce", choices=["ce", "weighted_ce", "lovasz"],
                   help="【3 号】ce / weighted_ce（类别加权）/ lovasz（CE + Lovász）")
    p.add_argument("--lovasz-weight", type=float, default=1.0)
    # 4 号：边界
    p.add_argument("--boundary-weight", type=float, default=0.0,
                   help="【4 号】边界像素的额外损失权重，0 = 关；如 2.0 表示边界像素按 3 倍计")
    p.add_argument("--boundary-width", type=int, default=2, help="边界带宽（像素），评估时也用它拆边界/内部")
    p.add_argument("--eval-boundary-width", type=int, default=2, help="评估时固定使用的边界带宽")
    # 评估 / 推理
    p.add_argument("--val-limit", type=int, default=0, help="只评前 N 个 batch（试跑用）")
    p.add_argument("--eval-only", action="store_true", help="只评估，配合 --ckpt")
    p.add_argument("--ckpt", default="", help="权重路径")
    p.add_argument("--tta", action="store_true", help="评估/推理时做翻转 TTA")
    p.add_argument("--eval-os", type=int, default=0, choices=[0, 8, 16],
                   help="【拓展】评估时的输出步长；8 = 按 DeepLabV3+ 论文改成步长 8、空洞率翻倍（0 = 与训练相同）")
    p.add_argument("--scales", default="1.0", help="【拓展】多尺度测试的缩放比例，如 0.75,1.0,1.25")
    p.add_argument("--predict-dir", default="", help="对该目录下所有图片出预测 PNG（打榜提交用）")
    p.add_argument("--pred-out", default="", help="预测 PNG 输出目录")
    a = p.parse_args()
    a.atrous_rates = tuple(int(v) for v in a.atrous_rates.split(","))
    a.scales = tuple(float(v) for v in a.scales.split(","))
    if a.eval_os and a.eval_os != a.output_stride:  # 步长减半时空洞率翻倍，感受野保持一致（DeepLabV3+ 论文做法）
        k = a.output_stride // a.eval_os
        a.output_stride, a.atrous_rates = a.eval_os, tuple(r * k for r in a.atrous_rates)
    if a.encoder_weights.lower() == "none":
        a.encoder_weights = None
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
    if STRONG_AUG and random.random() < 0.5:
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
        lab = lab.transpose(Image.FLIP_TOP_BOTTOM)
    size = int(300 * random.uniform(0.75, 1.25)) if STRONG_AUG else 300
    img = img.resize((size, size), Image.BILINEAR)
    lab = lab.resize((size, size), Image.NEAREST)
    if size < 256:
        pi = Image.new("RGB", (256, 256), (127, 127, 127)); pi.paste(img, (0, 0)); img = pi
        pl = Image.new("L", (256, 256), IGNORE); pl.paste(lab, (0, 0)); lab = pl
        size = 256
    if STRONG_AUG and random.random() < 0.5:
        for E in (ImageEnhance.Brightness, ImageEnhance.Contrast, ImageEnhance.Color):
            img = E(img).enhance(random.uniform(0.8, 1.2))
    x0, y0 = random.randint(0, size - 256), random.randint(0, size - 256)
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


def _count(args):
    path, C = args
    b = np.bincount(np.asarray(Image.open(path)).ravel(), minlength=256)
    return np.append(b[:C], b[IGNORE]).astype(np.int64)


def label_stats(root, items, C, list_name, workers):
    """每张训练图各类像素数（最后一列是 255），算一次后缓存。"""
    cache = Path(root) / f"stats_{Path(list_name).stem}.npy"
    if cache.exists():
        st = np.load(cache)
        if st.shape == (len(items), C + 1):
            return st
    print(f"[stats] 第一次运行，统计 {len(items)} 张标签的类别像素数 ...", flush=True)
    with Pool(max(1, workers)) as pool:
        st = np.stack(pool.map(_count, [(Path(root) / lp, C) for _, lp in items], chunksize=256))
    np.save(cache, st)
    return st


def sampler_weights(stats, C, mode, power):
    counts = stats[:, :C].astype(np.float64)
    valid = counts.sum(1)
    if mode == "coverage":  # 标得多的图多抽一点（power 越大越偏）
        w = (valid / stats.sum(1) + 0.05) ** power
    else:  # class：含稀缺类别多的图多抽一点
        freq = np.maximum(counts.sum(0) / counts.sum(), 1e-6)
        frac = counts / np.maximum(valid, 1)[:, None]
        w = (frac * freq[None, :] ** (-power)).sum(1)
        w[valid == 0] = w[valid > 0].min()
    return w / w.mean()


# ----------------------------------------------------------------------------- 模型
def set_atrous_rates(model, rates):
    """把 ASPP 三个空洞卷积分支的空洞率改成 rates（不依赖 SMP 版本）。"""
    aspp = [m for m in model.modules() if type(m).__name__ == "ASPP"]
    if not aspp:
        raise RuntimeError("模型里找不到 ASPP 模块")
    branches = list(aspp[0].convs)[1:4]
    if len(rates) != len(branches):
        raise ValueError(f"--atrous-rates 需要 {len(branches)} 个数")
    for r, br in zip(rates, branches):
        for c in br.modules():
            if isinstance(c, nn.Conv2d) and c.kernel_size == (3, 3):
                c.dilation, c.padding = (r, r), (r, r)


def build_model(a):
    kw = dict(encoder_name=a.encoder, encoder_weights=a.encoder_weights, classes=a.num_classes)
    if a.arch == "deeplabv3plus":
        model = smp.DeepLabV3Plus(encoder_output_stride=a.output_stride, **kw)
        set_atrous_rates(model, a.atrous_rates)
        if getattr(a, "aspp", "std") == "cafa":
            from cafa_aspp import CAFAASPP
            model.decoder.aspp[0] = CAFAASPP(model.encoder.out_channels[-1], 256, a.atrous_rates, dropout=0.5)
    elif a.arch == "fpn":
        model = smp.FPN(**kw)
    else:
        model = smp.Unet(**kw)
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
    def __init__(self, a, class_weights, device):
        self.a = a
        self.C = a.num_classes
        self.cw = torch.tensor(class_weights, dtype=torch.float32, device=device) if class_weights is not None else None
        self.lovasz = smp.losses.LovaszLoss("multiclass", ignore_index=IGNORE) if a.loss == "lovasz" else None

    def __call__(self, logits, y):
        logits = logits.float()
        valid = y != IGNORE
        pix = F.cross_entropy(logits, y, ignore_index=IGNORE, reduction="none")
        w = valid.float()
        if self.cw is not None:
            w = w * self.cw[y.clamp(max=self.C - 1)]
        if self.a.boundary_weight > 0:
            w = w * (1 + self.a.boundary_weight * boundary_mask(y, self.C, self.a.boundary_width).float())
        loss = (pix * w).sum() / w.sum().clamp_min(1e-6)
        if self.lovasz is not None:
            loss = loss + self.a.lovasz_weight * self.lovasz(logits, y)
        return loss


def cutmix(x, y, prob):
    """把 batch 里另一张图的一块（影像 + 掩膜一起）贴过来；贴进来的 255 照样忽略。"""
    if prob <= 0 or random.random() >= prob:
        return x, y
    B, _, H, W = x.shape
    lam = np.random.beta(1.0, 1.0)
    ch, cw = int(H * math.sqrt(1 - lam)), int(W * math.sqrt(1 - lam))
    cy, cx = np.random.randint(H), np.random.randint(W)
    y1, y2 = max(cy - ch // 2, 0), min(cy + ch // 2, H)
    x1, x2 = max(cx - cw // 2, 0), min(cx + cw // 2, W)
    perm = torch.randperm(B, device=x.device)
    x[:, :, y1:y2, x1:x2] = x[perm, :, y1:y2, x1:x2]
    y[:, y1:y2, x1:x2] = y[perm, y1:y2, x1:x2]
    return x, y


# ----------------------------------------------------------------------------- 评估
def _prob_one_scale(model, x, tta, amp):
    with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
        prob = model(x).float().softmax(1)
        if tta:
            prob = prob + model(x.flip(-1)).float().softmax(1).flip(-1)
            prob = prob + model(x.flip(-2)).float().softmax(1).flip(-2)
            prob = prob / 3
    return prob


def predict_prob(model, x, tta, amp, scales=(1.0,)):
    """多尺度测试：每个尺度缩放输入、预测，再把概率缩回原尺寸取平均。尺寸取 16 的倍数，保证网络能整除。"""
    H, W = x.shape[-2:]
    total = 0
    for s in scales:
        if s == 1.0:
            p = _prob_one_scale(model, x, tta, amp)
        else:
            h, w = max(16, int(round(H * s / 16)) * 16), max(16, int(round(W * s / 16)) * 16)
            xs = F.interpolate(x, size=(h, w), mode="bilinear", align_corners=False)
            p = F.interpolate(_prob_one_scale(model, xs, tta, amp), size=(H, W), mode="bilinear", align_corners=False)
        total = total + p
    return total / len(scales)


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
        prob = predict_prob(model, x, a.tta, amp, a.scales)
        conf, pred = prob.max(1)
        valid = y != IGNORE
        cm += torch.bincount(y[valid] * C + pred[valid], minlength=C * C)
        ok = (pred == y) & valid
        bmask = boundary_mask(y, C, a.eval_boundary_width)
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


@torch.no_grad()
def predict_folder(model, a, device, amp):
    model.eval()
    out = Path(a.pred_out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in Path(a.predict_dir).iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif"))
    for i in range(0, len(files), a.batch_size):
        chunk = files[i:i + a.batch_size]
        x = torch.stack([to_tensor(Image.open(p).convert("RGB")) for p in chunk]).to(device)
        pred = predict_prob(model, x, a.tta, amp, a.scales).argmax(1).cpu().numpy().astype(np.uint8)
        for p, m in zip(chunk, pred):
            Image.fromarray(m).save(out / (p.stem + ".png"))
    print(f"[predict] 已写出 {len(files)} 张到 {out}")


# ----------------------------------------------------------------------------- 主流程
def main():
    global STRONG_AUG
    a = get_args()
    STRONG_AUG = a.strong_aug
    seed_all(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = (not a.no_amp) and device.type == "cuda"
    C = a.num_classes

    model = build_model(a).to(device)
    if a.ckpt:
        sd = torch.load(a.ckpt, map_location="cpu")
        model.load_state_dict(sd.get("model", sd))
        print(f"[ckpt] 已加载 {a.ckpt}")

    val_items = read_list(a.data_root, a.val_list)
    val_loader = DataLoader(SegDataset(a.data_root, val_items, False), batch_size=a.batch_size * 2,
                            shuffle=False, num_workers=a.workers, pin_memory=True)

    if a.predict_dir:
        predict_folder(model, a, device, amp)
        return
    if a.eval_only:
        res = evaluate(model, val_loader, a, device, amp)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        name = "eval" + ("_tta" if a.tta else "")
        if a.eval_os or a.scales != (1.0,):
            name += f"_os{a.output_stride}_s{'-'.join(str(v) for v in a.scales)}"
        (out / (name + ".json")).write_text(json.dumps(res, ensure_ascii=False, indent=2))
        print(f"[eval] 写入 {out / (name + '.json')}")
        return

    # ---- 训练数据与采样
    train_items = read_list(a.data_root, a.train_list)
    train_ds = SegDataset(a.data_root, train_items, True)
    need_stats = a.sampler != "random" or a.loss == "weighted_ce"
    stats = label_stats(a.data_root, train_items, C, a.train_list, a.workers) if need_stats else None
    g = torch.Generator().manual_seed(a.seed)
    if a.sampler == "random":
        train_loader = DataLoader(train_ds, batch_size=a.batch_size, shuffle=True, drop_last=True, generator=g,
                                  num_workers=a.workers, pin_memory=True, worker_init_fn=worker_init,
                                  persistent_workers=a.workers > 0)
    else:
        w = sampler_weights(stats, C, a.sampler, a.sampler_power)
        smp_ = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), num_samples=len(train_ds),
                                     replacement=True, generator=g)
        train_loader = DataLoader(train_ds, batch_size=a.batch_size, sampler=smp_, drop_last=True,
                                  num_workers=a.workers, pin_memory=True, worker_init_fn=worker_init,
                                  persistent_workers=a.workers > 0)

    class_weights = None
    if a.loss == "weighted_ce":
        freq = np.maximum(stats[:, :C].sum(0) / stats[:, :C].sum(), 1e-6)
        cw = freq ** -0.5
        class_weights = (cw / cw.mean()).tolist()
        print(f"[loss] 类别权重 = {[round(v, 3) for v in class_weights]}")
    criterion = Criterion(a, class_weights, device)

    def freeze_backbone_bn():
        if a.head_only:
            for name, m in model.named_modules():
                if isinstance(m, nn.modules.batchnorm._BatchNorm) and not name.startswith("segmentation_head"):
                    m.eval()
    if a.head_only:
        n_train = 0
        for name, prm in model.named_parameters():
            prm.requires_grad = name.startswith("segmentation_head")
            n_train += prm.numel() if prm.requires_grad else 0
        print(f"[head-only] 只训练分割头，可训练参数 {n_train}", flush=True)
    opt = torch.optim.SGD([q for q in model.parameters() if q.requires_grad], lr=a.lr, momentum=0.9, weight_decay=a.weight_decay)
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
        "torch": torch.__version__, "smp": smp.__version__,
        "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }, ensure_ascii=False, indent=2, default=str))

    log_path = out / "log.csv"
    fields = (["epoch", "step", "lr", "train_loss", "miou"] + [f"iou_{c}" for c in range(C)] +
              ["acc_boundary", "acc_interior", "conf95_coverage", "conf95_acc"] +
              [f"seen_px_{c}" for c in range(C)] + ["seen_px_255", "minutes", "max_mem_gb"])
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(fields)

    ema = None
    if a.ema > 0:
        from torch.optim.swa_utils import AveragedModel
        d = a.ema
        ema = AveragedModel(model, avg_fn=lambda avg, cur, n: d * avg + (1 - d) * cur, use_buffers=True)
        print(f"[ema] 开启，衰减率 {a.ema}", flush=True)

    best, step, model_t0 = -1.0, 0, time.time()
    model.train()
    freeze_backbone_bn()
    for epoch in range(1, a.epochs + 1):
        t0, loss_sum, n = time.time(), 0.0, 0
        seen = torch.zeros(C + 1, dtype=torch.long, device=device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            x, y = cutmix(x, y, a.cutmix)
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
            if ema is not None:
                ema.update_parameters(model)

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

        net = ema.module if ema is not None else model
        res = evaluate(net, val_loader, a, device, amp)
        model.train()
        freeze_backbone_bn()
        mem = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0
        row = ([epoch, step, f"{lr:.6f}", f"{loss_sum / max(n, 1):.4f}", f"{res['miou']:.4f}"] +
               [f"{res[f'iou_{c}']:.4f}" for c in range(C)] +
               [f"{res[k]:.4f}" for k in ("acc_boundary", "acc_interior", "conf95_coverage", "conf95_acc")] +
               [int(v) for v in seen.tolist()] + [f"{(time.time() - t0) / 60:.1f}", f"{mem:.2f}"])
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        print(f"[eval] epoch {epoch}: mIoU {res['miou']:.4f} | " +
              " ".join(f"c{c} {res[f'iou_{c}']:.4f}" for c in range(C)), flush=True)

        torch.save({"model": net.state_dict(), "epoch": epoch}, out / "last.pth")
        if res["miou"] > best:
            best = res["miou"]
            torch.save({"model": net.state_dict(), "epoch": epoch}, out / "best.pth")
            (out / "best_eval.json").write_text(json.dumps({"epoch": epoch, **res}, ensure_ascii=False, indent=2))
        if step >= total:
            break
    print(f"[done] best mIoU = {best:.4f}，结果在 {out}")


if __name__ == "__main__":
    main()
