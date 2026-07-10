import os
import sys
import torch
from torch.utils.data import DataLoader


root_path = r"E:\00test\LREIS\fusion\GeoSeg-main"
if root_path not in sys.path: 
    sys.path.append(root_path)

from geoseg.datasets.aug_dataset import AugDataset, train_aug, val_aug
from geoseg.losses import UnetFormerLoss
from tools.utils import Lookahead, process_model_params

# =============================================================
# 1. Core environment variables and fine-grained ablation logic.
# =============================================================
ACTIVE_MODEL = os.environ.get('GEOS_MODEL', 'KDFullModel')

#  0:DSM, 1:Slope, 2:Curv, 3:NDPI
ablation_mapping = {
    'SAR_ONLY':  [],          #  SAR VV/VH
    'SAR_DSM':   [0],         # SAR +  DSM
    'SAR_SLOPE': [1],         # SAR +  Slope
    'SAR_CURV':  [2],         # SAR +  Curvature
    'SAR_NDPI':  [3],         # SAR +  NDPI
    'SAR_ALL':   [0, 1, 2, 3] # KDNet -all
}

# Get current mode, default is full.
ABLATION_MODE = os.environ.get('GEOS_ABLATION', 'SAR_ALL')
indices = ablation_mapping.get(ABLATION_MODE, [0, 1, 2, 3])

# =============================================================
# 2.Experiment name and storage path.
# =============================================================
num_classes = 2
classes = ('Background', 'Building')
in_channels = 6  # Uniformly use 6-channel input, with filtering done via internal model indices.


log_tag = f"KDFull_Ablation_{ABLATION_MODE}"

log_name = f"sar_project/ablation_study/{log_tag}"
weights_path = f"model_weights/sar_project/ablation_study/{log_tag}"
weights_name = log_tag
test_weights_name = log_tag

# Training management parameters.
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
# 3. Model initialization.
# =============================================================
from geoseg.models.kdnet import KDFullModel
net = KDFullModel(in_channels=6, num_classes=num_classes, kn_indices=indices)

print(f">>> [Fine-grained ablation experiment] Start!")
print(f">>> Mode: {ABLATION_MODE} | Activated feature indices: {indices}")

# =============================================================
# 4. Data loading
# =============================================================
train_dataset = AugDataset(
    data_root=os.path.join(root_path, 'data/aug/train'),
    mode='train',
    use_extra_feats=True, 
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
# 5. Optimizer and Loss (with fixed weights from hyperparameter experiment)
# =============================================================
loss = UnetFormerLoss(ignore_index=255, weights=[1.0, 0.4, 0.4])

# Use regex to match and adjust learning rates for different layers
net_params = process_model_params(net, layerwise_params={
    "(data_encoder|kn_encoder).*": dict(lr=backbone_lr, weight_decay=weight_decay)
})

optimizer = Lookahead(torch.optim.AdamW(net_params, lr=lr, weight_decay=weight_decay))
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2)

use_aux_loss = True