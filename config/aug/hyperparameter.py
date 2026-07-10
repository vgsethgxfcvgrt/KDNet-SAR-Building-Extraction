import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

root_path = r"E:\00test\LREIS\fusion\GeoSeg-main"
if root_path not in sys.path: 
    sys.path.append(root_path)

from geoseg.datasets.aug_dataset import AugDataset, train_aug, val_aug
from geoseg.losses import UnetFormerLoss  
from tools.utils import Lookahead, process_model_params

# =============================================================
# 2.Reading hyperparameters and environment variables (core experiment configuration).
# =============================================================
# Mode is fixed to ALL features.
ABLATION_MODE = "ALL"
# Default index: [DSM, Slope, Curv, NDPI] 
KNOWLEDGE_INDICES = [0, 1, 2, 3] 

# Read weights from environment variables, format "1.0,0.4,0.4".
weight_env = os.environ.get('GEOS_LOSS_WEIGHTS', '1.0,0.4,0.4')
LOSS_WEIGHTS = [float(x) for x in weight_env.split(',')]


w_tag = weight_env.replace(',', '_')
log_tag = f"KDFull_{ABLATION_MODE}_W{w_tag}"

log_name = f"sar_project/hyper_param/{log_tag}"
weights_path = f"model_weights/sar_project/hyper_param/{log_tag}"
weights_name = log_tag
test_weights_name = log_tag

# Training management parameters.
num_classes = 2
classes = ('Background', 'Building')  
in_channels = 6                       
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
pretrained_ckpt_path = None   # Pretrained weight path, fill in None if not available.
resume_ckpt_path = None       # Resume training path, fill in None if not available.
# =============================================================
# 3.Model initialization.
# =============================================================
from geoseg.models.kdnet import KDFullModel
# Initialize the model, passing in the full feature indices.
net = KDFullModel(in_channels=6, num_classes=num_classes, kn_indices=KNOWLEDGE_INDICES)

print(f">>> [Hyperparameter experiment] Start!")
print(f">>> Current weight configuration: Fused={LOSS_WEIGHTS[0]}, Data={LOSS_WEIGHTS[1]}, Kn={LOSS_WEIGHTS[2]}")
print(f">>> Storage path:{weights_path}")

# =============================================================
# 4. Data loading.
# =============================================================
train_dataset = AugDataset(
    data_root=os.path.join(root_path, 'data/aug/train'),
    mode='train',
    use_extra_feats=True, # # Full feature mode
    mosaic_ratio=0.25, transform=train_aug
)

val_dataset = AugDataset(
    data_root=os.path.join(root_path, 'data/aug/val'),
    mode='val',
    use_extra_feats=True,
    mosaic_ratio=0.0, transform=val_aug
)

train_loader = DataLoader(train_dataset, batch_size=train_batch_size, num_workers=4, pin_memory=True, shuffle=True, drop_last=True)
val_loader = DataLoader(val_dataset, batch_size=val_batch_size, num_workers=4, pin_memory=True, shuffle=False)

# =============================================================
# 5. Optimizer and Loss (with weights).
# =============================================================
# Initialize the loss with the parsed weights.
loss = UnetFormerLoss(ignore_index=255, weights=LOSS_WEIGHTS)

# Precisely match the two encoders and set layer-wise learning rates.
net_params = process_model_params(net, layerwise_params={
    "(data_encoder|kn_encoder).*": dict(lr=backbone_lr, weight_decay=weight_decay)
})

optimizer = Lookahead(torch.optim.AdamW(net_params, lr=lr, weight_decay=weight_decay))
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2)

# Auxiliary loss switch (used in train_supervision.py).
use_aux_loss = True