import torch
import torch.nn as nn
from .encoder import TPE
from .fusion import GMFM,BMFM,SMFM
from .decoder import U2D
from osgeo import gdal
gdal.UseExceptions()

# ---------------------------- 10. 整体模型（BHE_MMGU） ----------------------------
class MSF_BHE(nn.Module):  # Building Height Estimation - Mamba-Modal-Gated-UNet++
    """建筑高度预测核心模型（缩写：BHE-MMGU）"""
    def __init__(self, s1_ch=2, s2_ch=4, poi_ch=6, patch_size=16, n_classes=1):
        super().__init__()
        self.encoder = TPE(s1_ch=2,s2_ch=4, poi_ch=6)
        self.fusion = GMFM(patch_size=patch_size)

        #####双模态
        # self.encoder=TPE(s1_ch=s1_ch,s2_ch=s2_ch)
        # self.fusion=BMFM(patch_size=patch_size)

        ######单模态
        # self.encoder=TPE(poi_ch=6)
        # self.fusion=SMFM()


        self.decoder = U2D(
            n_classes=n_classes,
            encoder_feat_channels=[64, 128, 256, 512]
        )
        # ---------------------- 消融实验2：适配Concat后的解码器实例化 ----------------------
        # encoder_feat_channels = [192, 384, 768, 1536]
        # self.decoder = U2D(n_classes, encoder_feat_channels)



    def forward(self, s1, s2, poi):
        ###三个个数据源
        s1_feats, s2_feats, poi_feats = self.encoder(s1, s2, poi)
        f1, f2, f3, f4 = self.fusion(s1_feats, s2_feats, poi_feats)

       #两个数据源
        #s1_feats, s2_feats = self.encoder(s1,s2)
        #f1,f2,f3,f4=self.fusion(s1_feats, s2_feats)

        #单个数据源
        #feats= self.encoder(poi)
        #f1,f2,f3,f4 = self.fusion(feats)

        #############消融实验：融合部分用级联
        # s1_1,s1_2,s1_3,s1_4=s1_feats
        # s2_1,s2_2,s2_3,s2_4=s2_feats
        # poi_1,poi_2,poi_3,poi_4=poi_feats
        # f1=torch.cat([s1_1,s2_1,poi_1],dim=1)
        # f2=torch.cat([s1_2,s2_2,poi_2],dim=1)
        # f3=torch.cat([s1_3,s2_3,poi_3],dim=1)
        # f4=torch.cat([s1_4,s2_4,poi_4],dim=1)

        ########消融实验：融合部分用相加
        # f1=s1_1+s2_1+poi_1
        # f2=s1_2+s2_2+poi_2
        # f3=s1_3+s2_3+poi_3
        # f4=s1_4+s2_4+poi_4

        pred = self.decoder(f1, f2, f3, f4)
        return pred

# ---------------------------- 测试代码 ----------------------------
if __name__ == '__main__':
    assert torch.cuda.is_available(), "请使用GPU运行（Mamba依赖CUDA）"
    device = torch.device('cuda:0')
    print(f"使用GPU：{torch.cuda.get_device_name(device)}")

    # 模拟输入（batch=4，256×256尺寸）
    s1 = torch.randn(4, 2, 256, 256).to(device)
    s2 = torch.randn(4, 4, 256, 256).to(device)
    poi = torch.randn(4, 6, 256, 256).to(device)

    # 初始化模型（BHE_MMGU）
    model = MSF_BHE(n_classes=1).to(device)
    model.eval()

    # 前向测试
    with torch.no_grad():
        pred = model(s1, s2, poi)

    # 输出验证
    print("\n===== 模型结构验证 =====")
    print(f"S1输入尺寸：{s1.shape}")
    print(f"预测输出尺寸：{pred.shape}（预期：[4, 1, 256, 256]）")
    print("\n===== 编码器层类型验证 =====")

