# 遥感影像地块分割

机器学习与数据挖掘实训，第 18 组。

赛题：飞桨学习赛“遥感影像地块分割”，https://aistudio.baidu.com/competition/detail/816/0/introduction

## 任务

给 256×256 的遥感影像逐像素分类，4 个地物类别（0～3），标签 255 为未标注，不参与训练和评分。评价指标为 mIoU。训练集 66,652 张，按随机种子 5 划分为 63,320 张训练、3,332 张验证（名单见 `data/`）。

## 目录

```
data/            训练/验证名单，数据统计与低覆盖率子集脚本
baseline/        统一基线 train.py（DeepLabV3+ / ResNet50）
paddlex/         官方 PaddleX 基线复现（10 轮）
merge/           合并实验：train_ext.py（各方向做成命令行开关）、集成与测试集预测
hrnet/           HRNet 骨干与 HRNetV2 分割头（W18 / W48）
members/         四位组员各自的实验代码（见下）
analysis/        错例可视化
```

## 分工与代码

全组先用 `baseline/train.py` 统一基线，每个方向在同一份脚本上只改自己负责的一处。`members/` 下是组员做个人实验时的原始代码，保持原样；合并实验时，这些方法被接入 `merge/train_ext.py` 作为命令行开关，在 40 轮下重新训练。

| 成员 | 方向 | 文件夹 | 主要文件 | 在合并实验中的开关 |
|---|---|---|---|---|
| 成员 1 | 数据：覆盖率加权采样、CutMix | `members/1_data/` | train_data.py（训练脚本），data_methods.py（采样与 CutMix 的实现） | `--sampler coverage` |
| 成员 2 | 多尺度：CAFA-ASPP | `members/2_aspp/` | cafa_aspp.py（模块实现），train_cafa_aspp.py（把基线的 ASPP 换成 CAFA-ASPP），README_CAFA_ASPP.md | `--aspp cafa`（直接使用 cafa_aspp.py） |
| 成员 3 | 损失：Lovász、加权交叉熵 | `members/3_loss/` | lovasz_loss.py（手写 Lovász-Softmax），train_lovasz.py，train_weighted_ce.py，run_seed6_pair.py（同种子配对对照），compare_three_losses.py、analyze_full_validation.py（结果对比与全验证集分析） | `--loss lovasz` |
| 成员 4 | 边界：边界加权、辅助边界头、距离图损失 | `members/4_boundary/` | train_B1.py（边界加权，B-1 配置），train_aux_h1.py（辅助边界头 H1），train_h2.py（距离图损失 H2） | `--boundary-weight` `--boundary-width` |
| 组长（本人） | 统一基线、HRNet 骨干、合并实验 | `baseline/` `paddlex/` `hrnet/` `merge/` `analysis/` `data/` | train.py，train_hrnet.py，train_ext.py，ensemble6.py，predict_test.py | `--tta` `--scales`，集成 |

各成员的实验过程和结论见各自的实训报告。

## 环境

Python 3.10，PyTorch 2.x，segmentation-models-pytorch 0.3.3，timm。单卡 RTX 4090 / A100。

## 运行

把 `train_and_label.zip` 解压到数据目录（得到 `img_train/`、`lab_train/`），并把 `data/` 下两份名单放进同一目录。

```bash
# 统一基线，10 轮
python baseline/train.py --data-root <数据目录> --out runs/base

# 40 轮基线 / +Lovász / +采样 / +CAFA-ASPP（每次只改一个开关）
python merge/train_ext.py --data-root <数据目录> --out runs/F10_base_e40 --epochs 40
python merge/train_ext.py --data-root <数据目录> --out runs/F12_lovasz_e40 --epochs 40 --loss lovasz
python merge/train_ext.py --data-root <数据目录> --out runs/F13_sampling_e40 --epochs 40 --sampler coverage
python merge/train_ext.py --data-root <数据目录> --out runs/F15_cafa_e40 --epochs 40 --aspp cafa

# HRNetV2-W48
python hrnet/train_hrnet.py --data-root <数据目录> --out runs/hrnetv2_w48 --arch hrnetv2 --hrnet-width 48 --epochs 20

# 翻转 + 多尺度评估
python merge/train_ext.py --data-root <数据目录> --out runs/F10_base_e40/last --eval-only --ckpt runs/F10_base_e40/last.pth --tta --scales 0.75,1.0,1.25,1.5

# 集成评估（权重路径在脚本开头修改）
python merge/ensemble6.py
```

具体参数以各脚本的 `--help` 为准。模型权重和数据集体积较大，没有上传。

## 结果（验证集，翻转 + 多尺度测试）

| 模型 | mIoU | 类别 3 IoU | 3→0 错分 | 边界准确率 |
|---|---|---|---|---|
| 统一基线 10 轮（单尺度） | 60.01 | 46.96 | 17.1% | 47.2 |
| 40 轮基线 | 65.77 | 54.25 | 13.1% | 49.6 |
| 40 轮 + Lovász | 65.86 | 53.12 | 13.4% | 49.2 |
| 40 轮 + 覆盖率加权采样 | 65.04 | 53.24 | 10.9% | 49.3 |
| 40 轮 + CAFA-ASPP | 65.44 | 53.71 | 13.6% | 49.8 |
| HRNetV2-W48（20 + 20 轮） | 65.79 | 53.13 | 11.8% | 50.6 |
| **五模型集成（最终）** | **67.94** | **56.92** | **11.4%** | **50.5** |

最终方案为上表五个模型的概率相加，均使用最后一轮权重。成员按“逐个去掉、至少一项指标变差才保留”确定。比赛平台提交时评测异常，没有取得测试集分数；`merge/predict_test.py` 为当时用四模型生成提交文件的脚本。
