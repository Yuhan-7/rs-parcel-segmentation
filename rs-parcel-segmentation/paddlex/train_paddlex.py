# 官方 PaddleX 基线原样训练 10 轮，只把训练轮数从 2 改成 10，
# 划分直接用我们的 train_list / valid_list，保证验证集是同一套 3332 张
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import paddlex as pdx
from paddlex.seg import transforms

train_transforms = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.Resize(target_size=300),
    transforms.RandomPaddingCrop(crop_size=256),
    transforms.RandomBlur(prob=0.1),
    transforms.RandomRotate(rotate_range=15),
    transforms.Normalize()
])
eval_transforms = transforms.Compose([
    transforms.Resize(256),
    transforms.Normalize()
])

with open('labels.txt', 'w') as f:
    for v in ['建筑', '耕地', '林地', '其他']:
        f.write(v + '\n')

train_dataset = pdx.datasets.SegDataset(data_dir='./', file_list='train_list.txt',
                                        label_list='labels.txt', transforms=train_transforms, shuffle=True)
eval_dataset = pdx.datasets.SegDataset(data_dir='./', file_list='valid_list.txt',
                                       label_list='labels.txt', transforms=eval_transforms)

model = pdx.seg.DeepLabv3p(num_classes=len(train_dataset.labels), backbone='Xception65', use_bce_loss=False)
model.train(
    num_epochs=10,
    train_dataset=train_dataset,
    train_batch_size=8,
    eval_dataset=eval_dataset,
    learning_rate=0.0002,
    save_interval_epochs=1,
    save_dir='output/deeplab',
    log_interval_steps=200,
    pretrain_weights='IMAGENET')
