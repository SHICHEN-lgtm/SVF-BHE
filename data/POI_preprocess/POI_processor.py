import torch
import os
import numpy as np
import geopandas as gpd
from osgeo import gdal
import time
import glob
from tqdm import tqdm
from height_rules import (
    LITERATURE_CORE_CATEGORIES,
    CATEGORY_MAPPING,
    FILTERED_CATEGORIES,
    poi_config
)


def build_pixel_features(H, W, poi_coords, poi_feats, sigma=0.1, device="cuda"):
    """
    将POI特征映射到像素空间（GPU加速版本）
    """
    # 创建坐标网格 [H, W, 2] - 在GPU上创建
    yy, xx = torch.meshgrid(
        torch.linspace(0, 1, H, device=device),
        torch.linspace(0, 1, W, device=device),
        indexing="ij"
    )
    grid = torch.stack([xx, yy], dim=-1).view(-1, 2)  # [H*W, 2]

    # 处理空POI情况
    if poi_feats.numel() == 0:
        D = poi_feats.size(1) if poi_feats.dim() > 0 else 0
        return torch.zeros(D, H, W, device=device)

    # 确保poi_feats是2维张量 [N, D]
    if poi_feats.dim() == 1:
        poi_feats = poi_feats.unsqueeze(1)  # 从 [N] 扩展为 [N, 1]
    N, D = poi_feats.size()  # N: POI数量，D: 特征维度

    if poi_coords.size(0) == 0:
        return torch.zeros(D, H, W, device=device)

    # 计算距离并生成权重 - 核心计算，GPU加速
    dists = torch.cdist(grid, poi_coords)  # [H*W, N_poi]
    weights = torch.softmax(-dists / sigma, dim=1)

    # 计算像素特征 - 矩阵乘法，GPU加速
    pixel_feats = weights @ poi_feats  # [H*W, D]
    pixel_feats = pixel_feats.transpose(0, 1).view(D, H, W)  # [D, H, W]

    return pixel_feats


def process_and_save_poi_features(poi_fold, output_fold, s2_fold, sigma=0.1, device=None):
    """
    自动扫描并预处理所有POI数据并保存为TIF文件（GPU加速版本）

    参数:
        device: 计算设备，None则自动选择
    """
    # 自动选择设备
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[{time.strftime('%H:%M:%S')}] 使用计算设备: {device}")
    if device == "cuda":
        print(f"[{time.strftime('%H:%M:%S')}] GPU名称: {torch.cuda.get_device_name(0)}")

    # 创建输出文件夹
    os.makedirs(output_fold, exist_ok=True)

    # 建立类别到ID的映射
    CATEGORY2ID = {cat: i for i, cat in enumerate(LITERATURE_CORE_CATEGORIES.values())}
    K = len(LITERATURE_CORE_CATEGORIES)  # 特征维度

    # 自动扫描POI文件夹中的所有SHP文件
    poi_shp_files = glob.glob(os.path.join(poi_fold, "*.shp"))
    if not poi_shp_files:
        print(f"[{time.strftime('%H:%M:%S')}] 警告：在 {poi_fold} 中未找到任何SHP文件")
        return

    total_start_time = time.time()  # 记录总开始时间
    print(f"[{time.strftime('%H:%M:%S')}] 开始预处理POI数据...")
    print(f"[{time.strftime('%H:%M:%S')}] 发现 {len(poi_shp_files)} 个SHP文件，开始处理...")

    # 使用tqdm创建进度条
    for idx, poi_shp_path in enumerate(tqdm(poi_shp_files, desc="处理进度")):
        file_start_time = time.time()  # 记录单个文件开始时间
        sample_name = os.path.splitext(os.path.basename(poi_shp_path))[0]

        # 1. 确定输出文件路径
        output_path = os.path.join(output_fold, f"{sample_name}.tif")
        if os.path.exists(output_path):
            tqdm.write(f"[{time.strftime('%H:%M:%S')}] 已存在，跳过: {sample_name}")
            continue

        # 2. 获取对应S2图像尺寸
        s2_filename = f"{sample_name}.tif"
        s2_path = os.path.join(s2_fold, s2_filename)
        s2_ds = gdal.Open(s2_path)
        if s2_ds is None:
            tqdm.write(f"[{time.strftime('%H:%M:%S')}] 警告：无法找到对应S2文件 {s2_path}，跳过该样本")
            continue

        H = s2_ds.RasterYSize
        W = s2_ds.RasterXSize
        s2_ds = None  # 释放资源

        # 3. 读取并处理POI数据
        try:
            # 读取SHP文件
            pois = gpd.read_file(poi_shp_path)

            # 检查必要字段
            required_fields = [poi_config["big_type_col"], "geometry"]
            if not all(field in pois.columns for field in required_fields):
                missing = [f for f in required_fields if f not in pois.columns]
                tqdm.write(f"[{time.strftime('%H:%M:%S')}] POI文件缺少字段 {missing}，生成空特征: {sample_name}")
                poi_tensor = torch.zeros(K, H, W)
                continue

            if pois.empty:
                tqdm.write(f"[{time.strftime('%H:%M:%S')}] POI文件为空，生成空特征: {sample_name}")
                poi_tensor = torch.zeros(K, H, W)
                continue

            # 过滤非核心小类和空值
            valid_pois = pois[
                pois[poi_config["big_type_col"]].notna() &
                (~pois[poi_config["big_type_col"]].isin(FILTERED_CATEGORIES))
                ]

            # 映射到核心大类并提取坐标
            mapped_texts = []
            mapped_coords = []
            for _, row in valid_pois.iterrows():
                subtype = row[poi_config["big_type_col"]]
                if subtype not in CATEGORY_MAPPING:
                    continue

                core_type_en = CATEGORY_MAPPING[subtype]
                core_type_cn = LITERATURE_CORE_CATEGORIES[core_type_en]

                if row["geometry"].geom_type == "Point":
                    # 归一化坐标到[0,1]范围
                    x = row["geometry"].x
                    y = row["geometry"].y
                    mapped_texts.append(core_type_cn)
                    mapped_coords.append([x, y])

            # 生成整数索引和one-hot编码
            if mapped_texts:
                poi_ids = [CATEGORY2ID[t] for t in mapped_texts]
                poi_ids_np = np.array(poi_ids, dtype=np.int64)

                # 生成one-hot编码
                poi_onehot_np = np.zeros((len(poi_ids), K), dtype=np.float32)
                poi_onehot_np[np.arange(len(poi_ids)), poi_ids] = 1.0

                # 转换为Tensor并转移到GPU
                poi_onehot = torch.from_numpy(poi_onehot_np).float().to(device)
                poi_coords = torch.from_numpy(np.array(mapped_coords)).float().to(device)

                # 生成POI像素特征图（GPU加速）
                poi_tensor = build_pixel_features(
                    H=H,
                    W=W,
                    poi_coords=poi_coords,
                    poi_feats=poi_onehot,
                    sigma=sigma,
                    device=device
                )

                # 将结果转移回CPU
                poi_tensor = poi_tensor.cpu()
            else:
                # 没有有效POI，生成空特征
                poi_tensor = torch.zeros(K, H, W)

        except Exception as e:
            tqdm.write(f"[{time.strftime('%H:%M:%S')}] 处理POI文件时出错: {str(e)}，生成空特征: {sample_name}")
            poi_tensor = torch.zeros(K, H, W)

        # 4. 保存为TIF文件
        driver = gdal.GetDriverByName('GTiff')
        out_ds = driver.Create(
            output_path,
            W, H, K,
            gdal.GDT_Float32
        )

        # 写入数据
        for i in range(K):
            out_ds.GetRasterBand(i + 1).WriteArray(poi_tensor[i].numpy())

        # 设置空间参考
        out_ds.SetGeoTransform([0, 1, 0, 0, 0, 1])
        out_ds.FlushCache()
        out_ds = None  # 释放资源

        # 计算单个文件处理时间
        file_time = time.time() - file_start_time
        tqdm.write(f"[{time.strftime('%H:%M:%S')}] 已保存POI特征 ({file_time:.2f}秒): {sample_name}")

        # 清理GPU内存（防止内存泄漏）
        if device == "cuda":
            torch.cuda.empty_cache()

    # 计算总处理时间
    total_time = time.time() - total_start_time
    minutes, seconds = divmod(total_time, 60)
    print(f"\n[{time.strftime('%H:%M:%S')}] POI数据预处理完成")
    print(f"[{time.strftime('%H:%M:%S')}] 总处理时间: {int(minutes)}分{seconds:.2f}秒")
    print(f"[{time.strftime('%H:%M:%S')}] 处理文件数量: {len(poi_shp_files)}")
    if len(poi_shp_files) > 0:
        print(f"[{time.strftime('%H:%M:%S')}] 平均文件处理时间: {total_time / len(poi_shp_files):.2f}秒")


# 预处理脚本
if __name__ == "__main__":
    # 示例配置
    data_root = r"/media/ubuntu/Elements/test/AllAreas_overlop0.2"
    poi_fold = os.path.join(data_root, "poi")
    output_fold = os.path.join(data_root, "poi_feature")  # 输出文件夹
    s2_fold = os.path.join(data_root, "s2")

    # 执行预处理（自动选择GPU或CPU）
    process_and_save_poi_features(
        poi_fold=poi_fold,
        output_fold=output_fold,
        s2_fold=s2_fold,
        sigma=0.01
    )






