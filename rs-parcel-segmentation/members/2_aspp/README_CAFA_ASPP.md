# CAFA-ASPP 对照实验

本实验复用 `train.py` 的全部数据、增强、损失、优化器、学习率、batch、轮数和评估代码，
仅用 `cafa_aspp.py` 中的 CAFA-ASPP 替换 DeepLabV3+ 解码器中的标准 ASPP。

## 与基线保持一致的设置

- DeepLabV3+ / ResNet50 / ImageNet 预训练
- 输出步长 16
- 空洞率 6/12/18
- 交叉熵，忽略标签 255
- SGD，初始学习率 0.002，poly 衰减
- batch 8，训练 10 轮，混合精度
- 种子 5，同一训练/验证名单和评估方式

论文 Fig. 5 使用 1/3/5。这里保留基线的 6/12/18，以保证对照实验中只有特征对齐模块发生变化。

## 运行

```bash
nohup env HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_XET=1 \
python -u train_cafa_aspp.py \
  --data-root /root/autodl-tmp \
  --out runs/cafa_aspp \
  > runs/cafa_aspp.log 2>&1 &
```

查看日志：

```bash
tail -f runs/cafa_aspp.log
```

## 复现说明

论文没有提供官方代码，也没有给出所有中间通道数及偏移初始化细节。本实现严格依据论文
Fig. 4、Fig. 5 和公式 (1)-(7)：坐标注意力、双偏移头、`grid_sample` 双线性对齐，以及
`[aligned_low + aligned_high, high]` 融合。偏移头的最后一层采用零初始化，使训练从恒等
对齐开始，避免随机形变造成不稳定。
