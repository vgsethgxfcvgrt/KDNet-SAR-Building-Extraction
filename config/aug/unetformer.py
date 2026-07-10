import torch
from torch.utils.data import DataLoader

#from datasets.aug_dataset import AugDataset, train_aug, val_aug 

root_path = r"E:\00test\LREIS\fusion\GeoSeg-main"
from geoseg.datasets.aug_dataset import AugDataset, train_aug, val_aug
from geoseg.models.UNetFormer import UNetFormer

from geoseg.losses import * 
from tools.utils import Lookahead
from tools.utils import process_model_params
import os
# =============================================================
# Part 1: Modify the basic hyperparameters.
# =============================================================
use_extra_feats = False  # True: 6 channels (SAR+terrain), False: 2 channels (SAR-only).
in_channels = 6 if use_extra_feats else 2

max_epoch = 60          
train_batch_size = 16   
val_batch_size = 16


CLASSES = ('Background', 'Building')
num_classes = len(CLASSES)
classes = CLASSES
ignore_index = 255      


weights_name = "unetformer-sar-knowledge-6ch" if use_extra_feats else "unetformer-sar-only-2ch"
weights_path = "model_weights/sar_project/{}".format(weights_name)
test_weights_name = weights_name
log_name = 'sar_project/{}'.format(weights_name)

monitor = 'val_mIoU'   
monitor_mode = 'max'
save_top_k = 1
save_last = True
check_val_every_n_epoch = 1
gpus = [0]             

# =============================================================
# Part 2: Define the network (note the number of input channels).
# =============================================================

net = UNetFormer(in_channels=in_channels, num_classes=num_classes)

# If you have downloaded pretrained weights (.pth), specify the path here.
pretrained_ckpt_path = None 
# If you did not have this line before, please add it.
resume_ckpt_path = None
# =============================================================
# Part 3: Modify the data loader (use your AugDataset)
# =============================================================
root = r'E:\00test\LREIS\fusion\GeoSeg-main\data/aug' # 指向你生成的 npy 数据根目录

train_dataset = AugDataset(
    data_root=os.path.join(root, 'train'), 
    mode='train',
    use_extra_feats=use_extra_feats, 
    mosaic_ratio=0.25, 
    transform=train_aug
)

val_dataset = AugDataset(
    data_root=os.path.join(root, 'val'), 
    mode='val',
    use_extra_feats=use_extra_feats, 
    mosaic_ratio=0.0, 
    transform=val_aug
)

# 测试集通常和验证集用一样的数据
test_dataset = val_dataset 

train_loader = DataLoader(
    dataset=train_dataset,
    batch_size=train_batch_size,
    num_workers=4,
    pin_memory=True,
    shuffle=True,
    drop_last=True
)

val_loader = DataLoader(
    dataset=val_dataset,
    batch_size=val_batch_size,
    num_workers=4,
    shuffle=False,
    pin_memory=True,
    drop_last=False
)

# =============================================================
# Part 4: Optimizer and Loss Function (keep mostly as is)
# =============================================================
# For 2-class building extraction, it's recommended to use JointLoss (CE + Dice)
loss = UnetFormerLoss(ignore_index=ignore_index) 
use_aux_loss = True

lr = 6e-4
backbone_lr = 6e-5
weight_decay = 0.01

layerwise_params = {"backbone.*": dict(lr=backbone_lr, weight_decay=0.01)}
net_params = process_model_params(net, layerwise_params=layerwise_params)
base_optimizer = torch.optim.AdamW(net_params, lr=lr, weight_decay=weight_decay)
optimizer = Lookahead(base_optimizer)
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2)