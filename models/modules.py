import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba

# ---------------------------- 1. 基础模块：两层3×3卷积块（CFEB） ----------------------------
class CFEB(nn.Module):  # Conv Feature Extraction Block
    """编码器前两层使用的基础模块：两层3×3卷积+BN+ReLU（缩写：CFEB）"""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

# ---------------------------- 2. 编码器最后两层用：Mamba局部全局融合块（MLGFB） ----------------------------
class MLGFB(nn.Module):  # Mamba Local-Global Fusion Block
    """对应图中结构：Local特征提取+Global特征提取（Mamba）+ 自适应融合（缩写：MLGFB）"""

    def __init__(self, in_ch, out_ch, d_state=16, d_conv=3, expand=2):
        super().__init__()
        self.in_ch = in_ch
        self.out_ch = out_ch

        # ========== Local Feature Extraction 分支（核心修改：双3×3普通Conv） ==========
        # 第一层3×3普通Conv：通道转换+初步局部特征提取（padding=1保证尺寸不变）
        self.local_3x3_1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False)
        # 第二层3×3普通Conv：进一步提取局部特征（移除深度卷积，改为标准Conv，padding=1保证尺寸不变）
        self.local_3x3_2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False)
        # 残差匹配：通道数不一致时用1×1Conv匹配，一致时用恒等映射
        self.local_residual = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()
        self.local_bn = nn.BatchNorm2d(out_ch)
        self.local_relu = nn.ReLU(inplace=True)

        # ========== Global Feature Extraction 分支（Mamba）（无核心修改，保留） ==========
        self.global_proj = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
        self.d_model = out_ch
        self.mamba = Mamba(d_model=self.d_model, d_state=d_state, d_conv=d_conv,
                           expand=expand, bias=False)
        self.global_residual = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False) if in_ch != out_ch else nn.Identity()
        self.global_bn = nn.BatchNorm2d(out_ch)
        self.global_relu = nn.ReLU(inplace=True)

        # ========== Adaptive Feature Fusion 融合（简化，保留核心） ==========
        self.fusion_1x1 = nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False)
        self.fusion_bn = nn.BatchNorm2d(out_ch)
        self.fusion_relu = nn.ReLU(inplace=True)

    def forward(self, x):
        B, C, H, W = x.shape

        # 1. Local分支前向（双3×3普通Conv，无深度卷积）
        local_feat = self.local_3x3_1(x)  # 第一层3×3普通Conv
        local_feat = self.local_3x3_2(local_feat)  # 第二层3×3普通Conv（替换原深度卷积）
        local_feat = local_feat + self.local_residual(x)  # 残差连接，保证梯度传播
        local_feat = self.local_relu(self.local_bn(local_feat))  # 归一化+激活

        # 2. Global分支前向（Mamba处理2D→序列→2D）
        global_feat = self.global_proj(x)
        seq_feat = global_feat.flatten(2).permute(0, 2, 1)  # [B, out_ch, H, W] → [B, H*W, out_ch]
        seq_feat = self.mamba(seq_feat)
        global_feat = seq_feat.permute(0, 2, 1).view(B, self.out_ch, H, W)  # 序列转回2D特征图
        global_feat = global_feat + self.global_residual(x)  # 残差连接
        global_feat = self.global_relu(self.global_bn(global_feat))  # 归一化+激活

        # 3. 双分支融合
        fused_feat = local_feat + global_feat
        fused_feat = self.fusion_1x1(fused_feat)
        fused_feat = self.fusion_relu(self.fusion_bn(fused_feat))

        return fused_feat


# ---------------------------- 3. 多层级增强模块（MSEM） ----------------------------
class MSEM(nn.Module):  # Multi-Scale Enhancement Module
    """多尺度特征增强模块（缩写：MSEM）"""
    def __init__(self, in_ch):
        super().__init__()
        self.multi_conv = nn.ModuleList([
            nn.Conv2d(in_ch, in_ch, kernel_size=3, padding=1, bias=False),
            nn.Conv2d(in_ch, in_ch, kernel_size=5, padding=2, bias=False),
            nn.Conv2d(in_ch, in_ch, kernel_size=7, padding=3, bias=False)
        ])
        self.bn = nn.BatchNorm2d(in_ch)
        self.relu = nn.ReLU(inplace=True)
        # 初始化
        for conv in self.multi_conv:
            nn.init.kaiming_normal_(conv.weight, mode='fan_out', nonlinearity='relu')
        nn.init.constant_(self.bn.weight, 1)
        nn.init.constant_(self.bn.bias, 0)

    def forward(self, x):
        multi_feat = 0
        for conv in self.multi_conv:
            multi_feat += conv(x)
        enhanced_feat = multi_feat + x
        enhanced_feat = self.relu(self.bn(enhanced_feat))
        return enhanced_feat
