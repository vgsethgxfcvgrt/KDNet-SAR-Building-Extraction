import os
import os.path as osp
import numpy as np
import torch
from torch.utils.data import Dataset
import albumentations as albu
from .transform import *  
import random

# 类别定义
CLASSES = ('Background', 'Building')
PALETTE = [[0, 0, 0], [255, 255, 255]]
ORIGIN_IMG_SIZE = (128, 128) 

def get_training_transform():
    train_transform = [
        albu.RandomRotate90(p=0.5),
        albu.HorizontalFlip(p=0.5),
        
        # We have already performed Z-Score normalization during preprocessing.
    ]
    return albu.Compose(train_transform)

def train_aug(img, mask):
    
    # crop_aug = Compose([
    #     RandomScale(scale_list=[0.75, 1.0, 1.25], mode='value'),
    #     SmartCropV1(crop_size=128, max_ratio=0.75, ignore_index=255, nopad=False)
    # ])
    # img, mask = crop_aug(img, mask)
    img, mask = np.array(img), np.array(mask)
    aug = get_training_transform()(image=img.copy(), mask=mask.copy())
    return aug['image'], aug['mask']


def val_aug(img, mask):
    """
    Data processing for the validation and test sets.
    """
    img, mask = np.array(img), np.array(mask)

    return img, mask

class AugDataset(Dataset):
    def __init__(self, data_root, mode='train', 
                 use_extra_feats=True, # True corresponds to 6 channels, False corresponds to 2 channels.
                 img_dir='images',     #  SAR (.npy)
                 feat_dir='features', #  Terrain (.npy)
                 mask_dir='labels',   #  Mask (.npy)
                 img_suffix='.npy', 
                 mask_suffix='.npy', 
                 transform=train_aug, 
                 mosaic_ratio=0.25, 
                 img_size=ORIGIN_IMG_SIZE):
        
        self.data_root = data_root
        self.img_dir = img_dir
        self.feat_dir = feat_dir
        self.mask_dir = mask_dir
        self.img_suffix = img_suffix
        self.mask_suffix = mask_suffix
        self.transform = transform
        self.mode = mode
        self.mosaic_ratio = mosaic_ratio
        self.img_size = img_size
        self.use_extra_feats = use_extra_feats
        
        
        self.in_channels = 6 if self.use_extra_feats else 2
        
       
        self.img_ids = self.get_img_ids()
        print(f"Dataset Loaded: {mode} mode, use_extra_feats={use_extra_feats}, channels={self.in_channels}")

    def __len__(self):
        return len(self.img_ids)

    def get_img_ids(self):
        mask_files = os.listdir(osp.join(self.data_root, self.mask_dir))
        return [f.replace(self.mask_suffix, '') for f in mask_files if f.endswith(self.mask_suffix)]

    def load_img_and_mask(self, index):
        img_id = self.img_ids[index]
        
        # 1. SAR (2 channels: HH, HV) must be read
        sar_path = osp.join(self.data_root, self.img_dir, img_id + self.img_suffix)
        img_data = np.load(sar_path) # shape: (2, H, W)
        
        # 2. Read additional features according to the switch
        if self.use_extra_feats:
            feat_path = osp.join(self.data_root, self.feat_dir, img_id + self.img_suffix)
            feat_data = np.load(feat_path) # shape: (4, H, W)
            # Combine into 6 channels.
            img_data = np.concatenate([img_data, feat_data], axis=0)
        
        # 3. Read labels (0, 1)
        mask_path = osp.join(self.data_root, self.mask_dir, img_id + self.mask_suffix)
        mask = np.load(mask_path)
        
        # Transpose to (H, W, C) to fit the image augmentation library.
        img_data = img_data.transpose(1, 2, 0)
        
        return img_data, mask

    def load_mosaic_img_and_mask(self, index):
        """Mosaic augmentation: supports dynamic channel count."""
        indexes = [index] + [random.randint(0, len(self.img_ids) - 1) for _ in range(3)]
        imgs, masks = [], []
        for idx in indexes:
            img, mask = self.load_img_and_mask(idx)
            imgs.append(img)
            masks.append(mask)

        h, w = self.img_size
        xc, yc = int(random.uniform(w//4, 3*w//4)), int(random.uniform(h//4, 3*h//4))
        
        
        full_img = np.zeros((h, w, self.in_channels), dtype=np.float32)
        full_mask = np.zeros((h, w), dtype=np.float32)

        for i, (img, mask) in enumerate(zip(imgs, masks)):
            if i == 0: # top-left
                full_img[:yc, :xc, :] = img[:yc, :xc, :]
                full_mask[:yc, :xc] = mask[:yc, :xc]
            elif i == 1: # top-right
                full_img[:yc, xc:, :] = img[:yc, xc:, :]
                full_mask[:yc, xc:] = mask[:yc, xc:]
            elif i == 2: # bottom-left
                full_img[yc:, :xc, :] = img[yc:, :xc, :]
                full_mask[yc:, :xc] = mask[yc:, :xc]
            elif i == 3: # bottom-right
                full_img[yc:, xc:, :] = img[yc:, xc:, :]
                full_mask[yc:, xc:] = mask[yc:, xc:]
        
        return full_img, full_mask

    def __getitem__(self, index):
        if self.mode == 'train' and random.random() < self.mosaic_ratio:
            img, mask = self.load_mosaic_img_and_mask(index)
        else:
            img, mask = self.load_img_and_mask(index)

        if self.transform:
            img, mask = self.transform(img, mask)

        #  Tensor: (H, W, C) -> (C, H, W)
        img = torch.from_numpy(img).permute(2, 0, 1).float()
        mask = torch.from_numpy(mask).long()
        
        return {
            'img_id': self.img_ids[index],
            'img': img,
            'gt_semantic_seg': mask
        }