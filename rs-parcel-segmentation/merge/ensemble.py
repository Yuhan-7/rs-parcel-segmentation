#!/usr/bin/env python3
"""
多模型集成：每个模型都做"翻转 + 多尺度"测试，得到概率后按组合取平均，再算 mIoU。
每个模型每个 batch 只预测一次，各种组合共用这些概率。
用法：python ensemble.py --data-root /root/autodl-tmp --out runs/ENS
"""
import argparse, itertools, json, sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_ext as T

p = argparse.ArgumentParser()
p.add_argument("--data-root", required=True)
p.add_argument("--out", default="runs/ENS")
p.add_argument("--scales", default="0.75,1.0,1.25,1.5")
p.add_argument("--final", action="store_true", help="只集成 40 轮的三个强模型")
p.add_argument("--final4", action="store_true", help="三个强模型再加 40 轮纯基线 F10")
p.add_argument("--clean", action="store_true", help="同一配方：纯基线 40 轮、+Lovász、+采样")
p.add_argument("--clean4", action="store_true", help="三个 40 轮模型再加边界加权模型")
p.add_argument("--clean5", action="store_true", help="四模型再加强增强模型")
p.add_argument("--use-last", action="store_true", help="用最后一轮权重 last.pth，而不是验证集上挑的 best.pth")
a = p.parse_args()
scales = tuple(float(v) for v in a.scales.split(","))

MODELS = {   # 名称: 权重路径（都是 DeepLabV3+ / ResNet50）
    "F6_B1_e40_ema": "runs/F6_B1_e40_ema/best.pth",
    "B1_lovasz": "runs/F3_B1_lovasz/best.pth",
    "sampling_1hao": "/root/autodl-tmp/ckpt/sampling_best.pth",
    "B1_e20": "runs/F4_B1_e20/best.pth",
    "baseline_e20": "/root/autodl-tmp/hrnet/runs/e20_baseline/best.pth",
}
if a.final:
    MODELS = {"F6_B1_e40_ema": "runs/F6_B1_e40_ema/best.pth",
              "F8_lovasz_e40": "runs/F8_B1_lovasz_e40_ema/best.pth",
              "F9_sampling_e40": "runs/F9_B1_sampling_e40_ema/best.pth"}
if a.final4:
    MODELS = {"F6_B1_e40_ema": "runs/F6_B1_e40_ema/best.pth",
              "F8_lovasz_e40": "runs/F8_B1_lovasz_e40_ema/best.pth",
              "F9_sampling_e40": "runs/F9_B1_sampling_e40_ema/best.pth",
              "F10_base_e40": "runs/F10_base_e40/best.pth"}
if a.clean:
    MODELS = {"F10_base_e40": "runs/F10_base_e40/best.pth",
              "F12_lovasz_e40": "runs/F12_lovasz_e40/best.pth",
              "F13_sampling_e40": "runs/F13_sampling_e40/best.pth"}
if a.use_last:
    MODELS = {k: v.replace("best.pth", "last.pth") for k, v in MODELS.items()}
if a.clean4 or a.clean5:
    MODELS = {"F10_base_e40": "runs/F10_base_e40/last.pth",
              "F12_lovasz_e40": "runs/F12_lovasz_e40/last.pth",
              "F13_sampling_e40": "runs/F13_sampling_e40/last.pth"}
    b = "runs/F6_B1_e40_ema/last.pth"
    MODELS["F6_B1_e40_ema"] = b if Path(b).exists() else b.replace("last", "best")
    if a.clean5:
        MODELS["F14_strongaug_e40"] = "runs/F14_strongaug_e40/last.pth"
MODELS = {k: v for k, v in MODELS.items() if Path(v).exists() or print(f"[跳过] 找不到 {v}")}
names = list(MODELS)
COMBOS = [("F6_B1_e40_ema",), ("F6_B1_e40_ema", "B1_lovasz"), ("F6_B1_e40_ema", "B1_lovasz", "sampling_1hao"),
          ("F6_B1_e40_ema", "B1_lovasz", "sampling_1hao", "B1_e20"), tuple(names)]
if a.final or a.final4 or a.clean or a.clean4 or a.clean5:
    COMBOS = [c for r in range(1, len(names) + 1) for c in itertools.combinations(names, r)]
COMBOS = [c for c in dict.fromkeys(COMBOS) if all(m in names for m in c)]

sys.argv = ["x", "--data-root", a.data_root, "--out", a.out]
cfg = T.get_args()
dev = torch.device("cuda")
nets = {}
for k, ck in MODELS.items():
    m = T.build_model(cfg).to(dev)
    sd = torch.load(ck, map_location="cpu"); m.load_state_dict(sd.get("model", sd)); m.eval(); nets[k] = m
    print(f"[ckpt] {k} ← {ck}", flush=True)

items = T.read_list(a.data_root, "valid_list.txt")
loader = DataLoader(T.SegDataset(a.data_root, items, False), batch_size=8, shuffle=False, num_workers=8)
C = 4
cm = {c: torch.zeros(C * C, dtype=torch.long, device=dev) for c in COMBOS}
bd = {c: torch.zeros(4, dtype=torch.long, device=dev) for c in COMBOS}
with torch.no_grad():
    for bi, (x, y) in enumerate(loader):
        x, y = x.to(dev), y.to(dev)
        probs = {k: T.predict_prob(m, x, True, True, scales) for k, m in nets.items()}
        valid = y != 255
        bmask = T.boundary_mask(y, C, 2); inner = valid & ~bmask
        for c in COMBOS:
            pred = sum(probs[k] for k in c).argmax(1)
            cm[c] += torch.bincount(y[valid] * C + pred[valid], minlength=C * C)
            ok = (pred == y) & valid
            bd[c] += torch.stack([(ok & bmask).sum(), bmask.sum(), (ok & inner).sum(), inner.sum()])
        if bi % 50 == 0:
            print(f"  {bi * 8}/{len(items)}", flush=True)

out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
res = []
for c in COMBOS:
    m = cm[c].view(C, C).double().cpu(); tp = m.diag(); iou = tp / (m.sum(0) + m.sum(1) - tp).clamp_min(1)
    g = bd[c].double().cpu()
    r = {"models": list(c), "miou": iou.mean().item(), **{f"iou_{i}": iou[i].item() for i in range(C)},
         "rate_3to0": (m[3, 0] / m[3].sum()).item(), "acc_boundary": (g[0] / g[1]).item(), "acc_interior": (g[2] / g[3]).item()}
    res.append(r)
    print(f"{' + '.join(c):70s} mIoU {r['miou']*100:.2f} | c3 {r['iou_3']*100:.2f} | 3→0 {r['rate_3to0']*100:.1f}% | 边界 {r['acc_boundary']*100:.1f}")
(out / "ensemble.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
print("[集成完成]")
