import os
import sys
import torch
from torch import nn, optim
from torch.utils.data import DataLoader


root_path = r"E:\00test\LREIS\fusion\GeoSeg-main"
if root_path not in sys.path:
    sys.path.append(root_path)


from geoseg.datasets.aug_dataset import AugDataset, train_aug, val_aug
from geoseg.losses import UnetFormerLoss # 或者 JointLoss, CELoss, DiceLoss
from tools.utils import Lookahead, process_model_params

# =============================================================
# Automatic parameter retrieval (via environment variables, using default values if not set).
# =============================================================
# 1. Select model: Optional. 'UNetFormer', 'A2FPN', 'ABCNet', 'BANet', 'FTUNetFormer', 'MANet'
ACTIVE_MODEL = os.environ.get('GEOS_MODEL', 'UNetFormer')

# 2. Switch channels: 'True' for 6 channels (knowledge-enhanced), 'False' for 2 channels (SAR-only).
USE_EXTRA_FEATS = os.environ.get('GEOS_EXTRA', 'True') == 'True'

# =============================================================
# Basic experiment settings.
# =============================================================
in_channels = 6 if USE_EXTRA_FEATS else 2
num_classes = 2
classes = ('Background', 'Building')


feat_tag = "6ch_knowledge" if USE_EXTRA_FEATS else "2ch_sar"
weights_name = f"{ACTIVE_MODEL}_{feat_tag}"
weights_path = f"model_weights/sar_project/{weights_name}"
test_weights_name = weights_name
log_name = f"sar_project/{weights_name}"


max_epoch = 60
train_batch_size = 16
val_batch_size = 16
lr = 6e-4
backbone_lr = 6e-5
weight_decay = 0.01

monitor = 'val_mIoU'
monitor_mode = 'max'
save_top_k = 1
save_last = True
check_val_every_n_epoch = 1
gpus = [0]
pretrained_ckpt_path = None
resume_ckpt_path = None

# =============================================================
# Dynamically load the model class.
# =============================================================
print(f"\n[AUTO-CONFIG] Initializing the experiment.: {weights_name}")
print(f"[AUTO-CONFIG] Input channels.: {in_channels}, Target classes: {num_classes}")

if ACTIVE_MODEL == 'UNetFormer':
    from geoseg.models.UNetFormer import UNetFormer as ModelClass
elif ACTIVE_MODEL == 'A2FPN':
    from geoseg.models.A2FPN import A2FPN as ModelClass
elif ACTIVE_MODEL == 'ABCNet':
    from geoseg.models.ABCNet import ABCNet as ModelClass
elif ACTIVE_MODEL == 'BANet':
    from geoseg.models.BANet import BANet as ModelClass
elif ACTIVE_MODEL == 'FTUNetFormer':
    from geoseg.models.FTUNetFormer import FTUNetFormer as ModelClass
elif ACTIVE_MODEL == 'MANet':
    from geoseg.models.MANet import MANet as ModelClass
else:
    raise ValueError(f"未知的模型名称: {ACTIVE_MODEL}")


net = ModelClass(in_channels=in_channels, num_classes=num_classes)

# =============================================================
# Data loader.
# =============================================================
data_root = r'E:\00test\LREIS\fusion\GeoSeg-main\data\aug'

train_dataset = AugDataset(
    data_root=os.path.join(data_root, 'train'),
    mode='train',
    use_extra_feats=USE_EXTRA_FEATS,
    mosaic_ratio=0.25,
    transform=train_aug
)

val_dataset = AugDataset(
    data_root=os.path.join(data_root, 'val'),
    mode='val',
    use_extra_feats=USE_EXTRA_FEATS,
    mosaic_ratio=0.0,
    transform=val_aug
)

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
# Loss function and optimizer.
# =============================================================
loss = UnetFormerLoss(ignore_index=255)
use_aux_loss = True

layerwise_params = {"backbone.*": dict(lr=backbone_lr, weight_decay=weight_decay)}
net_params = process_model_params(net, layerwise_params=layerwise_params)
base_optimizer = torch.optim.AdamW(net_params, lr=lr, weight_decay=weight_decay)
optimizer = Lookahead(base_optimizer)
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2)