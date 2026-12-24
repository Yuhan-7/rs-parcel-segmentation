#!/bin/bash
# 40 轮基线 + CAFA-ASPP（只把标准 ASPP 换成 CAFA-ASPP），训练完做翻转 + 多尺度评估
# 用法：cd 到本文件夹，nohup bash run.sh > run.log 2>&1 &
cd "$(dirname "$0")"
S="0.75,1.0,1.25,1.5"
R=runs/F15_cafa_e40
mkdir -p runs
export HF_ENDPOINT=https://hf-mirror.com
python -c "import segmentation_models_pytorch" 2>/dev/null || pip install -q segmentation-models-pytorch -i https://pypi.org/simple

if [ ! -d img_train ]; then
  Z=$(ls train_and_label.zip /mnt/*/train_and_label.zip /mnt/train_and_label.zip 2>/dev/null | head -1)
  [ -n "$Z" ] && echo "解压 $Z" && unzip -q "$Z"
fi
if [ ! -d img_train ] || [ ! -d lab_train ]; then
  echo "找不到 img_train / lab_train，请把 train_and_label.zip 放进本文件夹"; exit 1
fi
echo "训练图 $(ls img_train | wc -l) 张"

echo "== 1. 训练  $(date)"
python train_ext.py --data-root . --out $R --epochs 40 --aspp cafa --eval-boundary-width 2 > runs/F15.log 2>&1
echo "== 训练结束  $(date)"
tail -3 runs/F15.log

echo "== 2. 最后一轮权重：翻转 + 多尺度"
python train_ext.py --data-root . --out $R/last --eval-only --ckpt $R/last.pth --aspp cafa --tta --scales $S --eval-boundary-width 2
echo "== 全部完成  $(date)"
