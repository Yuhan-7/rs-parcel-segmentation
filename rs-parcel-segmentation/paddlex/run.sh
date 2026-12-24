#!/bin/bash
# 用法：cd 到本文件夹，nohup bash run.sh > run.log 2>&1 &
cd "$(dirname "$0")"
python -c "import paddle; print('paddle', paddle.__version__); paddle.utils.run_check()"
pip install paddlex==1.3.7 imgaug -i https://mirror.baidu.com/pypi/simple || pip install paddlex==1.3.7 imgaug
if [ ! -d img_train ]; then
  [ -f train_and_label.zip ] || cp /mnt/强增强实验/train_and_label.zip .
  unzip -q train_and_label.zip
fi
echo "训练图 $(ls img_train | wc -l) 张"
python train_paddlex.py
grep "EVAL" output/deeplab/*.log 2>/dev/null
echo "== 完成 $(date)"
