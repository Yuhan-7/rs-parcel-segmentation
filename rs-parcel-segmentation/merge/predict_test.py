# 用四个 40 轮模型（基线、+Lovász、+采样、+边界加权，最后一轮权重）做翻转 + 多尺度，对测试集出预测并打包 zip
import sys, zipfile
from pathlib import Path
import numpy as np
import torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_ext as T

test_dir = Path("/root/autodl-tmp/img_test/img_testA")
out_dir = Path("/root/autodl-tmp/result_ens4")
zip_path = Path("/root/autodl-tmp/result_ens4.zip")
ckpts = ["runs/F10_base_e40/last.pth",
         "runs/F12_lovasz_e40/last.pth",
         "runs/F13_sampling_e40/last.pth",
         "runs/F6_B1_e40_ema/last.pth"]
scales = (0.75, 1.0, 1.25, 1.5)

sys.argv = ["x", "--data-root", "/root/autodl-tmp", "--out", "runs/ENS_test"]
cfg = T.get_args()
dev = torch.device("cuda")
nets = []
for ck in ckpts:
    m = T.build_model(cfg).to(dev)
    sd = torch.load(ck, map_location="cpu")
    m.load_state_dict(sd.get("model", sd))
    m.eval()
    nets.append(m)
    print("[ckpt]", ck, flush=True)

out_dir.mkdir(parents=True, exist_ok=True)
files = sorted(p for p in test_dir.iterdir() if p.suffix.lower() == ".jpg")
with torch.no_grad():
    for i in range(0, len(files), 8):
        chunk = files[i:i + 8]
        x = torch.stack([T.to_tensor(Image.open(p).convert("RGB")) for p in chunk]).to(dev)
        prob = sum(T.predict_prob(m, x, True, True, scales) for m in nets)
        pred = prob.argmax(1).cpu().numpy().astype(np.uint8)
        for p, mk in zip(chunk, pred):
            Image.fromarray(mk).save(out_dir / (p.stem + ".png"))
        if i % 800 == 0:
            print(f"  {i}/{len(files)}", flush=True)

pngs = sorted(out_dir.glob("*.png"))
vals = set()
for p in pngs[:300]:
    vals |= set(np.unique(np.array(Image.open(p))).tolist())
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
    for p in pngs:
        z.write(p, p.name)
print(f"[完成] {len(pngs)} 张，像素值 {sorted(vals)}，已打包 {zip_path}")
