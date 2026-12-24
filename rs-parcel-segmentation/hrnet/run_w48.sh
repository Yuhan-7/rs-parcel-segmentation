#!/bin/bash
# HRNet-W48 + HRNetV2 分割头，训练 20 轮（其余设置与基线、W18 完全相同），用于和 20 轮基线、20 轮 W18 对比
# 用法：把 train_and_label.zip 放进本文件夹，cd 进来，nohup bash run.sh > run.log 2>&1 &
cd "$(dirname "$0")"
export HF_ENDPOINT=https://hf-mirror.com
python -c "import segmentation_models_pytorch" 2>/dev/null || pip install segmentation-models-pytorch==0.3.3 -i https://pypi.org/simple
if [ ! -d img_train ]; then unzip -q train_and_label.zip; fi
echo "训练图 $(ls img_train | wc -l) 张"
echo "== 自检（下载 W48 预训练权重、看参数量）"
python train_hrnet.py --data-root . --out runs/check --arch hrnetv2 --hrnet-width 48 --check || exit 1
W=$(nproc); [ $W -gt 16 ] && W=16
echo "== 训练  $(date)"
python train_hrnet.py --data-root . --out runs/hrnetv2_w48_e20 --arch hrnetv2 --hrnet-width 48 --epochs 20 --workers $W > runs/w48.log 2>&1
echo "== 完成  $(date)"
tail -15 runs/w48.log
