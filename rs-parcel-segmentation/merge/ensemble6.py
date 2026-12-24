#!/usr/bin/env python3
"""
六模型集成评估：四个 40 轮模型 + CAFA-ASPP 40 轮 + HRNet-W48（20 + 20 轮）。
每个模型做翻转 + 多尺度测试，概率相加后取最大类别；所有组合一次算完。
用法：cd /root/CAFA40 && python ensemble6.py
"""
import itertools, json, sys
from pathlib import Path
import torch
from torch.utils.data import DataLoader
sys.path.insert(0, "/root/CAFA40"); sys.path.insert(1, "/root/hrnet_w48")
import train_ext as T
import train_hrnet as H

W = "/root/ens/w"
MODELS = {   # 名称: (权重, 结构)
    "基线": (f"{W}/F10_base_e40.pth", "std"),
    "Lovász": (f"{W}/F12_lovasz_e40.pth", "std"),
    "采样": (f"{W}/F13_sampling_e40.pth", "std"),
    "边界加权": (f"{W}/F6_B1_e40_ema.pth", "std"),
    "CAFA": ("/root/CAFA40/runs/F15_cafa_e40/last.pth", "cafa"),
    "W48": ("/root/hrnet_w48/runs/hrnetv2_w48_e20p20/last.pth", "hrnet"),
}
for k, (p, _) in MODELS.items():
    if not Path(p).exists():
        sys.exit(f"找不到 {k} 的权重：{p}")

sys.argv = ["x", "--data-root", ".", "--out", "/tmp/ens6"]
cfg = T.get_args(); cfg.encoder_weights = None
sys.argv = ["x", "--data-root", ".", "--out", "/tmp/ens6", "--arch", "hrnetv2", "--hrnet-width", "48"]
hcfg = H.get_args(); hcfg.encoder_weights = None
dev = torch.device("cuda")
nets = {}
for k, (ck, kind) in MODELS.items():
    if kind == "hrnet":
        m = H.build_model(hcfg)
    else:
        cfg.aspp = kind; m = T.build_model(cfg)
    sd = torch.load(ck, map_location="cpu"); m.load_state_dict(sd.get("model", sd))
    nets[k] = m.to(dev).eval()
    print(f"[ckpt] {k} ← {ck}", flush=True)

names = list(MODELS)
COMBOS = [c for r in range(1, len(names) + 1) for c in itertools.combinations(names, r)]
items = T.read_list(".", "valid_list.txt")
loader = DataLoader(T.SegDataset(".", items, False), batch_size=8, shuffle=False, num_workers=8)
C, scales = 4, (0.75, 1.0, 1.25, 1.5)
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

res = []
for c in COMBOS:
    m = cm[c].view(C, C).double().cpu(); tp = m.diag(); iou = tp / (m.sum(0) + m.sum(1) - tp).clamp_min(1)
    g = bd[c].double().cpu()
    res.append({"models": list(c), "miou": iou.mean().item(), **{f"iou_{i}": iou[i].item() for i in range(C)},
                "rate_3to0": (m[3, 0] / m[3].sum()).item(), "acc_boundary": (g[0] / g[1]).item()})
Path("runs").mkdir(exist_ok=True)
Path("runs/ensemble6.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
def show(r): print(f"{' + '.join(r['models']):42s} mIoU {r['miou']*100:.2f} | c3 {r['iou_3']*100:.2f} | 3→0 {r['rate_3to0']*100:.1f}% | 边界 {r['acc_boundary']*100:.1f}")
four = ["基线", "Lovász", "采样", "边界加权"]
print("\n== 单模型"); [show(r) for r in res if len(r["models"]) == 1]
print("\n== 四模型及在其上加 CAFA / W48")
for extra in ([], ["CAFA"], ["W48"], ["CAFA", "W48"]):
    show([r for r in res if r["models"] == [n for n in names if n in four + extra]][0])
print("\n== 六模型里逐个拿掉一个")
for n in names:
    show([r for r in res if r["models"] == [x for x in names if x != n]][0])
print("\n== 所有组合 mIoU 前 8")
[show(r) for r in sorted(res, key=lambda r: -r["miou"])[:8]]
print("[集成完成]")
