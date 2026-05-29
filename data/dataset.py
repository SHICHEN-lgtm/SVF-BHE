from torch.utils.data import Dataset
import os
from osgeo import gdal
import torch
import numpy as np

# 数据归一化参数（根据实际数据分布调整）
# POI数据的归一化参数（6通道）
POI_MIN = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])  # 6个POI特征的最小值
POI_MAX = np.array([0.1320, 0.1422, 0.1649, 0.1563 , 0.1498, 0.1317])  # 6个POI特征的最大值

# 哨兵2数据的归一化参数（4通道）
S2_MIN = np.array([0.0000, 0.0000, 0.0000, 0.0000])
S2_MAX = np.array([19528.0000, 18224.0000, 17280.0000, 16436.0000])

# 哨兵1数据的归一化参数（2通道）
S1_MIN = np.array([-39.5928, -44.6059])
S1_MAX = np.array([23.2899, 15.7243])


class myDataset(Dataset):
    def __init__(self, s2_fold, s1_fold, poi_fold,
                 img_set, label_fold, height_fold, label_set, norm_value=0):
        super(myDataset, self).__init__()
        self.s2_fold = s2_fold          # 哨兵2数据文件夹
        self.s1_fold = s1_fold          # 哨兵1数据文件夹
        self.poi_fold = poi_fold        # POI数据文件夹
        self.label_fold = label_fold    # 标签数据文件夹（建筑足迹）
        self.height_fold = height_fold  # 高度数据文件夹
        self.img_url = img_set          # 图像文件名列表
        self.label_url = label_set      # 标签文件名列表
        self.len = len(self.img_url)
        self.norm_value = norm_value

    def normalize_data(self, data, min_vals, max_vals):
        """通用归一化方法（支持多通道）"""
        # 调整维度为 (H, W, C) 以便按通道归一化
        data = np.transpose(data, (1, 2, 0))
        # 归一化到 [0, 1] 范围
        data = (data - min_vals) / (max_vals - min_vals + 1e-8)  # 避免除零错误
        data = np.clip(data, 0, 1)  # 确保值在合理范围内
        # 调整回 (C, H, W) 格式
        data = np.transpose(data, (2, 0, 1))
        return data

    def __getitem__(self, index):
        # 1. 加载哨兵2数据 (4通道)
        s2_path = os.path.join(self.s2_fold, self.img_url[index])
        srcds = gdal.Open(s2_path)
        if srcds is None:
            raise ValueError(f"无法打开哨兵2文件: {s2_path}")
        s2_data = srcds.ReadAsArray(0, 0, srcds.RasterXSize, srcds.RasterYSize)
        if s2_data.shape[0] != 4:
            raise ValueError(f"哨兵2文件通道数错误，预期4通道，实际{s2_data.shape[0]}通道: {s2_path}")

        # 2. 加载哨兵1数据 (2通道)
        s1_path = os.path.join(self.s1_fold, self.img_url[index])
        srcds = gdal.Open(s1_path)
        if srcds is None:
            raise ValueError(f"无法打开哨兵1文件: {s1_path}")
        s1_data = srcds.ReadAsArray(0, 0, srcds.RasterXSize, srcds.RasterYSize)
        if s1_data.shape[0] != 2:
            raise ValueError(f"哨兵1文件通道数错误，预期2通道，实际{s1_data.shape[0]}通道: {s1_path}")

        # 3. 加载POI数据 (6通道)
        poi_filename = os.path.splitext(self.img_url[index])[0] + ".tif"  # 假设与哨兵数据同名
        poi_path = os.path.join(self.poi_fold, poi_filename)
        srcds = gdal.Open(poi_path)
        if srcds is None:
            raise ValueError(f"无法打开POI文件: {poi_path}")
        poi_data = srcds.ReadAsArray(0, 0, srcds.RasterXSize, srcds.RasterYSize)
        if poi_data.shape[0] != 6:
            raise ValueError(f"POI文件通道数错误，预期6通道，实际{poi_data.shape[0]}通道: {poi_path}")

        # 4. 加载高度数据
        height_path = os.path.join(self.height_fold, self.label_url[index])
        srcds = gdal.Open(height_path)
        if srcds is None:
            raise ValueError(f"无法打开高度文件: {height_path}")
        height_data = srcds.ReadAsArray(0, 0, srcds.RasterXSize, srcds.RasterYSize)
        del srcds  # 释放资源

        # 数据归一化
        s2_data = self.normalize_data(s2_data, S2_MIN, S2_MAX)
        s1_data = self.normalize_data(s1_data, S1_MIN, S1_MAX)

        # 转换为Tensor
        s2_tensor = torch.from_numpy(s2_data).float()
        s1_tensor = torch.from_numpy(s1_data).float()
        poi_tensor = torch.from_numpy(poi_data).float()
        #label_tensor = torch.from_numpy(label_data).long()
        height_tensor = torch.from_numpy(height_data).float().unsqueeze(dim=0)  # 增加通道维度

        return s2_tensor, s1_tensor, poi_tensor,  height_tensor

    def __len__(self):
        return self.len

