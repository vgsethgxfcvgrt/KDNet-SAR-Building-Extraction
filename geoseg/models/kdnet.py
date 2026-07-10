import torch
import torch.nn as nn
import torch.nn.functional as F

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.bn   = nn.BatchNorm2d(out_ch)
        self.act  = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

class SmallEncoder(nn.Module):
    def __init__(self, in_ch, mid_ch=64, out_ch=128, num_blocks=4):
        super().__init__()
        self.block1 = ConvBlock(in_ch,  mid_ch)
        self.block2 = ConvBlock(mid_ch,  mid_ch)
        self.block3 = ConvBlock(mid_ch,  out_ch)
        self.block4 = ConvBlock(out_ch, out_ch) if num_blocks == 4 else nn.Identity()

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.block4(x)

class PredictionHead(nn.Module):
    def __init__(self, in_ch, num_classes):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, num_classes, kernel_size=1)

    def forward(self, feat):
        return self.conv(feat)

class FeatureFusionHead(nn.Module):
    def __init__(self, in_ch_data=128, in_ch_kn=128, mid_ch=128, num_classes=2):
        super().__init__()
        self.pre_fuse = nn.Sequential(
            nn.Conv2d(in_ch_data + in_ch_kn, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True)
        )
        self.gate = nn.Sequential(
            nn.Conv2d(mid_ch, mid_ch, kernel_size=1),
            nn.Sigmoid() 
        )
        self.final_head = nn.Sequential(
            nn.Conv2d(mid_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, num_classes, kernel_size=1)
        )

    def forward(self, feat_data, feat_kn):
        x = torch.cat([feat_data, feat_kn], dim=1)
        fused = self.pre_fuse(x)
        w = self.gate(fused)
        fused = fused * w 
        p_fused = self.final_head(fused)
        return p_fused, w

class KDFullModel(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, kn_indices=None):
        super().__init__()
        # The SAR branch is fixed to 2 channels.
        self.data_encoder = SmallEncoder(in_ch=2, mid_ch=64, out_ch=128, num_blocks=4)
        self.data_head    = PredictionHead(in_ch=128, num_classes=num_classes)

        # Knowledge branch: dynamically determine the input channels based on the passed index.
        # By default, the indices [0,1,2,3] correspond to [DSM, Slope, Curv, NDPI].
        self.kn_indices = kn_indices if kn_indices is not None else [0, 1, 2, 3]
        kn_in_ch = len(self.kn_indices)
        
        
        self.kn_encoder = SmallEncoder(in_ch=max(1, kn_in_ch), mid_ch=64, out_ch=128, num_blocks=4)
        self.kn_head    = PredictionHead(in_ch=128, num_classes=num_classes)
        self.fusion     = FeatureFusionHead(in_ch_data=128, in_ch_kn=128, num_classes=num_classes)

    def forward(self, x):
        # [B, 6, H, W]
        #  0:SAR_VV, 1:SAR_VH, 2:DSM, 3:Slope, 4:Curv, 5:NDPI
        sar = x[:, :2, :, :]
        
        #If no knowledge features are selected, the knowledge branch input is all zeros (placeholder only)
        if len(self.kn_indices) == 0:
            kn = torch.zeros((x.shape[0], 1, x.shape[2], x.shape[3]), device=x.device)
        else:
            # The offset is 2 because the first two are SAR.
            selected_indices = [i + 2 for i in self.kn_indices]
            kn = x[:, selected_indices, :, :]

        feat_data = self.data_encoder(sar)
        p_data    = self.data_head(feat_data)

        feat_kn   = self.kn_encoder(kn)
        p_kn      = self.kn_head(feat_kn)

        p_fused, _ = self.fusion(feat_data, feat_kn)
        return p_fused, p_data, p_kn