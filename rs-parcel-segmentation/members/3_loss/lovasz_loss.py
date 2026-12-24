"""手写多分类 Lovasz-Softmax：batch 合并，忽略255，仅平均出现的类别。"""

import torch
import torch.nn.functional as F


def lovasz_grad(gt_sorted):
    """排序后，逐步扩大错误集合时的 Jaccard 损失增量。"""
    n = gt_sorted.numel()
    total_positive = gt_sorted.sum()

    intersection = total_positive - gt_sorted.cumsum(0)
    union = total_positive + (1.0 - gt_sorted).cumsum(0)
    jaccard = 1.0 - intersection / union

    if n > 1:
        return torch.cat([
            jaccard[:1],
            jaccard[1:] - jaccard[:-1],
        ])
    return jaccard


def lovasz_softmax(logits, labels, ignore_index=255):
    """
    logits: [B, C, H, W]，未经softmax的网络输出
    labels: [B, H, W]，真实类别编号
    """
    # 用float32计算概率、排序和损失，兼容混合精度训练
    probabilities = F.softmax(logits.float(), dim=1)
    num_classes = probabilities.shape[1]

    # 合并整个batch的像素，保留类别维度
    probabilities = probabilities.permute(0, 2, 3, 1)
    probabilities = probabilities.reshape(-1, num_classes)
    labels = labels.reshape(-1)

    # 255不参与任何类别的损失
    valid = labels != ignore_index
    probabilities = probabilities[valid]
    labels = labels[valid]

    # 全部未标注时返回与计算图相连的零
    if labels.numel() == 0:
        return probabilities.sum() * 0.0

    losses = []
    for c in range(num_classes):
        foreground = (labels == c).to(probabilities.dtype)

        # 仅对有效真值中出现的类别计算并取平均
        if foreground.sum() == 0:
            continue

        # 真值属于c：误差1-p；不属于c：误差p
        errors = (foreground - probabilities[:, c]).abs()

        # 误差降序排列，真值按相同顺序重排
        errors_sorted, permutation = torch.sort(
            errors, descending=True
        )
        foreground_sorted = foreground[permutation]

        # 用Jaccard损失增量加权排序后的概率误差
        weights = lovasz_grad(foreground_sorted)
        losses.append(torch.dot(errors_sorted, weights))

    return torch.stack(losses).mean()


def ce_lovasz_loss(logits, labels, lovasz_weight=1.0,
                   ignore_index=255):
    """项目主实验：有效像素平均CE + lambda * Lovasz。"""
    logits = logits.float()
    valid = labels != ignore_index

    pixel_ce = F.cross_entropy(
        logits, labels,
        ignore_index=ignore_index,
        reduction="none",
    )
    ce = (pixel_ce * valid).sum() / valid.sum().clamp_min(1)
    lovasz = lovasz_softmax(logits, labels, ignore_index)
    return ce + lovasz_weight * lovasz
