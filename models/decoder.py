import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------- 8. 解码器基础卷积块（DCEB） ----------------------------
class DCEB(nn.Module):  # Decoder Conv Extraction Block
    """解码器基础卷积块（缩写：DCEB）"""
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

# ---------------------------- 9. UNet++ 解码器（U2D） ----------------------------
class U2D(nn.Module):  # UNet++ Decoder
    """UNet++ 外部编码器解码器（缩写：U2D）"""
    def __init__(self, n_classes, encoder_feat_channels):
        super().__init__()

        self.filters = [64, 128, 256, 512, 1024]
        # ---------------------- 消融实验2：适配四层特征Concat（修改conv0_0~conv3_0的in_ch）- 开始 ----------------------
        # 原代码：接收编码器原始特征通道（注释保留，不删除）
        self.conv0_0 = DCEB(encoder_feat_channels[0], self.filters[0])
        self.conv1_0 = DCEB(encoder_feat_channels[1], self.filters[1])
        self.conv2_0 = DCEB(encoder_feat_channels[2], self.filters[2])
        self.conv3_0 = DCEB(encoder_feat_channels[3], self.filters[3])

        # # 新代码：接收Concat后的通道数（3路径拼接，对应f1~f4）
        # self.conv0_0 = DCEB(192, self.filters[0])  # f1：64×3=192
        # self.conv1_0 = DCEB(384, self.filters[1])  # f2：128×3=384
        # self.conv2_0 = DCEB(768, self.filters[2])  # f3：256×3=768
        # self.conv3_0 = DCEB(1536, self.filters[3])  # f4：512×3=1536
        # ---------------------- 消融实验2：适配四层特征Concat - 结束 ----------------------


        self.conv4_0 = DCEB(self.filters[3], self.filters[4])
        self.pool = nn.MaxPool2d(2)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.conv0_1 = DCEB(self.filters[0] + self.filters[1], self.filters[0])
        self.conv1_1 = DCEB(self.filters[1] + self.filters[2], self.filters[1])
        self.conv2_1 = DCEB(self.filters[2] + self.filters[3], self.filters[2])
        self.conv3_1 = DCEB(self.filters[3] + self.filters[4], self.filters[3])

        self.conv0_2 = DCEB(self.filters[0] * 2 + self.filters[1], self.filters[0])
        self.conv1_2 = DCEB(self.filters[1] * 2 + self.filters[2], self.filters[1])
        self.conv2_2 = DCEB(self.filters[2] * 2 + self.filters[3], self.filters[2])

        self.conv0_3 = DCEB(self.filters[0] * 3 + self.filters[1], self.filters[0])
        self.conv1_3 = DCEB(self.filters[1] * 3 + self.filters[2], self.filters[1])

        self.conv0_4 = DCEB(self.filters[0] * 4 + self.filters[1], self.filters[0])
        self.final = nn.Conv2d(self.filters[0], n_classes, kernel_size=1)

    def forward(self, f1, f2, f3, f4):
        x0_0 = self.conv0_0(f1)
        x1_0 = self.conv1_0(f2)
        x2_0 = self.conv2_0(f3)
        x3_0 = self.conv3_0(f4)

        x3_pool = self.pool(x3_0)
        x4_0 = self.conv4_0(x3_pool)
        up_x4_0 = self.up(x4_0)

        x0_1 = self.conv0_1(torch.cat([x0_0, self.up(x1_0)], dim=1))
        x1_1 = self.conv1_1(torch.cat([x1_0, self.up(x2_0)], dim=1))
        x0_2 = self.conv0_2(torch.cat([x0_0, x0_1, self.up(x1_1)], dim=1))
        x2_1 = self.conv2_1(torch.cat([x2_0, self.up(x3_0)], dim=1))
        x1_2 = self.conv1_2(torch.cat([x1_0, x1_1, self.up(x2_1)], dim=1))
        x0_3 = self.conv0_3(torch.cat([x0_0, x0_1, x0_2, self.up(x1_2)], dim=1))
        x3_1 = self.conv3_1(torch.cat([x3_0, up_x4_0], dim=1))
        x2_2 = self.conv2_2(torch.cat([x2_0, x2_1, self.up(x3_1)], dim=1))
        x1_3 = self.conv1_3(torch.cat([x1_0, x1_1, x1_2, self.up(x2_2)], dim=1))
        x0_4 = self.conv0_4(torch.cat([x0_0, x0_1, x0_2, x0_3, self.up(x1_3)], dim=1))

        return self.final(x0_4)
