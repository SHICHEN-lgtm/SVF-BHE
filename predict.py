import os
import rasterio
import torch
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import re  # 新增：用于处理文件名
from torch.utils.data import DataLoader
from tqdm import tqdm
from data.dataset import myDataset
from utils.metrics import metrics
from models.MSF_BHE import MSF_BHE

from sklearn.metrics import mean_absolute_error  # 新增MAE计算

# 设置Matplotlib使用英文字体
plt.rcParams["font.family"] = ["DejaVu Sans", "sans-serif"]
plt.rcParams["axes.unicode_minus"] = False  # 确保负号正确显示



class Predictor:
    def __init__(self, label_list, model_path, output_dir, use_gpu=True):
        self.n_label = len(label_list)
        self.output_dir = output_dir
        self.use_gpu = use_gpu and torch.cuda.is_available()
        self.label_names = label_list  # 类别名称

        # 创建输出目录
        self.comparison_dir = os.path.join(output_dir, 'comparison')
        self.regression_dir = os.path.join(output_dir, 'regression')
        os.makedirs(self.comparison_dir, exist_ok=True)
        os.makedirs(self.regression_dir, exist_ok=True)
        os.makedirs(output_dir, exist_ok=True)

        # 初始化模型
        self.model = MSF_BHE()
        self._load_model(model_path)

        self.model.eval()
        self.metric = metrics(self.n_label)
        self.pred_results = []
        self.true_labels = []
        self.height_pred = []
        self.height_true = []
        print(f"模型加载成功。输出目录: {output_dir}")

    def _load_model(self, model_path):
        print(f"从 {model_path} 加载模型")
        if self.use_gpu:
            print("使用GPU进行预测")
            self.device = torch.device("cuda")
            self.model.load_state_dict(torch.load(model_path))
            self.model = self.model.cuda()
        else:
            print("使用CPU进行预测")
            self.device = torch.device("cpu")
            self.model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))

    def predict(self, s2_fold, s1_fold, poi_fold,
                testlabel_fold, testheight_fold, csv_file_path, batchsize=1):
        test_set = self._load_test_set(csv_file_path)
        if not test_set:
            return

        testdata = myDataset(
            s2_fold, s1_fold, poi_fold,
            test_set, testlabel_fold, testheight_fold, test_set
        )
        testloader = DataLoader(testdata, batchsize, shuffle=False)
        print(f"开始预测，共 {len(test_set)} 个样本...")

        # 预测循环
        for i, (s2, s1, poi, height) in enumerate(tqdm(testloader, desc="预测中")):
            original_filename = test_set[i]
            alnum_img_name = re.sub(r'[^a-zA-Z0-9]', '', os.path.splitext(original_filename)[0])
            if not alnum_img_name:
                alnum_img_name = f"img{i:04d}"

            # 获取原始高度图像的路径（用于读取地理坐标）
            original_height_path = os.path.join(testheight_fold, original_filename)

            # 数据移至设备
            s2 = s2.to(self.device)
            s1 = s1.to(self.device)
            poi = poi.to(self.device)
            height = height.float().to(self.device)

            with torch.no_grad():
                out_reg = self.model(s1, s2, poi)

                # 处理高度结果
                height_pred = out_reg.cpu().detach().numpy()
                height_true = height.cpu().detach().numpy()
                self.height_pred.append(height_pred)
                self.height_true.append(height_true)

                #保存高度预测（带地理坐标）
                height_pred_image = height_pred.reshape(
                    height.shape[0], height.shape[2], height.shape[3]
                )[0]
                # 传入原始高度图像路径以读取地理元数据
                pred_save_path = self._save_height_prediction(
                    height_pred_image, original_filename, original_height_path
                )

                # # 创建高度对比图像（统一颜色条，最小值为0）
                # height_true_image = height_true.reshape(
                #     height.shape[0], height.shape[2], height.shape[3]
                # )[0]
                # self._create_height_comparison(
                #     height_pred_image, height_true_image, alnum_img_name, i
                # )

        # 计算并保存指标
        metrics_dict = self._calculate_and_save_metrics()
        self._create_height_regression_plot(metrics_dict)
        print(f"\n预测完成! 所有结果已保存至: {self.output_dir}")

    def _load_test_set(self, csv_file_path):
        try:
            df = pd.read_csv(csv_file_path)
            if 'filename' not in df.columns:
                raise ValueError("CSV文件必须包含'filename'列")
            test_set = df['filename'].tolist()
            print(f"从CSV加载了 {len(test_set)} 个测试图像")
            return test_set
        except Exception as e:
            print(f"读取CSV错误: {e}")
            return []

    def _save_height_prediction(self, prediction, original_filename, original_height_path):
        """保存带地理坐标的预测结果（EPSG:4326）"""
        save_path = os.path.join(self.output_dir, original_filename)
        try:
            # 读取原始高度图像的地理元数据
            with rasterio.open(original_height_path) as src:
                # 复制原始图像的元数据（坐标系、变换矩阵等）
                profile = src.profile
                # 更新数据类型为float32（预测结果为浮点数）
                profile.update(
                    dtype=rasterio.float32,  # 预测高度为浮点数
                    count=1,  # 单波段
                    compress='lzw'  # 压缩存储
                )
                # 写入预测结果并保留元数据
                with rasterio.open(save_path, 'w', **profile) as dst:
                    dst.write(prediction.astype(np.float32), 1)  # 写入第一波段
        except Exception as e:
            print(f"保存带地理坐标的TIFF失败: {e}，将保存无坐标版本")
            # 降级方案：无地理坐标保存
            with rasterio.open(save_path, 'w',
                               driver='GTiff',
                               height=prediction.shape[0],
                               width=prediction.shape[1],
                               count=1,
                               dtype=rasterio.float32) as dst:
                dst.write(prediction.astype(np.float32), 1)
        return save_path

    def _create_height_comparison(self, pred, true, img_name, index):
        """创建预测与真实高度对比图（颜色条最小值固定为0）"""
        # 计算预测和真实数据的联合范围（最小值固定为0，最大值取99%分位数）
        combined_data = np.concatenate([pred.flatten(), true.flatten()])
        vmin = 0  # 强制颜色条最小值为0
        vmax = np.nanpercentile(combined_data, 99)  # 最大值取99%分位数（去除异常值）

        plt.figure(figsize=(15, 6))

        # 左子图：预测高度（统一颜色范围）
        plt.subplot(121)
        im1 = plt.imshow(pred, cmap='viridis', vmin=vmin, vmax=vmax)
        plt.colorbar(im1, label='Height (m)')  # 颜色条最小值为0
        plt.title(f'Pred_{img_name}_{index:04d}')

        # 右子图：真实高度（统一颜色范围）
        plt.subplot(122)
        im2 = plt.imshow(true, cmap='viridis', vmin=vmin, vmax=vmax)  # 共享相同的颜色映射
        plt.colorbar(im2, label='Height (m)')
        plt.title(f'Truth_{img_name}_{index:04d}')

        plt.tight_layout()
        save_path = os.path.join(self.comparison_dir, f"Comp_{img_name}_{index:04d}.png")
        plt.savefig(save_path, dpi=300)
        plt.close()
        return save_path

    def _calculate_and_save_metrics(self):
        print("\n计算评估指标中...")

        height_pred = np.concatenate([p.reshape(-1) for p in self.height_pred])
        height_true = np.concatenate([t.reshape(-1) for t in self.height_true])

        # 过滤NaN值
        valid_mask = ~np.isnan(height_pred) & ~np.isnan(height_true)
        self.valid_pred = height_pred[valid_mask]  # 保存用于回归线计算
        self.valid_true = height_true[valid_mask]

        if len(self.valid_pred) == 0:
            print("警告：没有有效的高度预测数据用于计算指标")
            rmse = 0
            r2 = 0
            r_adjusted = 0
        else:
            mse = np.mean((self.valid_pred - self.valid_true) **2)
            rmse = np.sqrt(mse)
            ss_total = np.sum((self.valid_true - np.mean(self.valid_true))** 2)
            ss_residual = np.sum((self.valid_true - self.valid_pred) **2)
            r2 = 1 - (ss_residual / ss_total) if ss_total != 0 else 0

            # 计算调整后的R²
            n = len(self.valid_true)
            p = 1  # 预测变量数量
            if n - p - 1 <= 0:
                r_adjusted = 0
            else:
                r_adjusted = 1 - (ss_residual / (n - p - 1)) / (ss_total / (n - 1)) if ss_total != 0 else 0

        # 组织指标
        metrics_dict = {
            "Height RMSE (m)": rmse,
            "Height R²": r2,
            "Height Adjusted R²": r_adjusted
        }

        # 保存和打印指标
        self._save_metrics(metrics_dict, "metrics.txt")
        self._print_metrics(metrics_dict)
        return metrics_dict  # 返回指标字典供回归线使用

    def _create_height_regression_plot(self, metrics_dict):
        """绘制高度预测的回归线图（坐标轴范围基于高度数据，最小值为0）"""
        print("\n绘制高度预测回归线图...")
        if len(self.valid_pred) == 0 or len(self.valid_true) == 0:
            print("警告：没有有效数据用于绘制回归线图")
            return

        # 计算MAE
        mae = mean_absolute_error(self.valid_true, self.valid_pred)

        # 拟合回归线
        a, b = np.polyfit(self.valid_true, self.valid_pred, 1)
        fit_line = a * self.valid_true + b

        # 绘制图像
        plt.figure(figsize=(10, 8))

        # 绘制密度散点图
        h, xedges, yedges, img = plt.hist2d(
            self.valid_true,
            self.valid_pred,
            bins=100,
            cmap='Blues',
            alpha=0.9
        )

        # 调整颜色范围（聚焦高密度区域）
        if len(h[h > 0]) > 0:
            vmax = np.percentile(h, 98)
            img.set_clim(vmin=0, vmax=vmax)

        # 添加颜色条
        cbar = plt.colorbar(img)
        cbar.set_label('Density', fontsize=10)
        cbar.ax.tick_params(labelsize=8)

        # 绘制参考线(y=x)和回归线
        plt.plot(
            self.valid_true, self.valid_true,
            color="black", linestyle="--", linewidth=2,
            label="Ideal: y = x"
        )
        plt.plot(
            self.valid_true, fit_line,
            color="red", linestyle="-", linewidth=2,
            label=f"Fit: y = {a:.2f}x + {b:.2f}"
        )

        # 添加评估指标文本
        metrics_text = (f"RMSE = {metrics_dict['Height RMSE (m)']:.2f} m\n"
                        f"MAE = {mae:.2f} m\n"
                        f"R² = {metrics_dict['Height R²']:.4f}")
        plt.text(
            0.95, 0.05, metrics_text,
            transform=plt.gca().transAxes,
            verticalalignment="bottom",
            horizontalalignment="right",
            bbox=dict(facecolor="white", alpha=0.8),
            fontsize=10
        )

        # 设置坐标轴标签
        plt.xlabel("Ref_Height (m)", fontsize=12)
        plt.ylabel("Pred_Height (m)", fontsize=12)
        plt.legend(loc="upper left", fontsize=10)

        # 坐标轴范围：最小值为0，最大值为真实/预测高度的最大值
        max_height = max(np.max(self.valid_true), np.max(self.valid_pred))
        plt.xlim(0, max_height)  # 横轴范围：0到最大高度
        plt.ylim(0, max_height)  # 纵轴范围：0到最大高度（与横轴一致）

        # 保存图像
        save_path = os.path.join(self.regression_dir, "Reg_Curve_001.png")
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"回归线图已保存至: {save_path}")

    def _save_metrics(self, metrics_dict, filename):
        """将指标保存到文件"""
        save_path = os.path.join(self.output_dir, filename)
        with open(save_path, 'w', encoding='utf-8') as f:
            f.write("Evaluation Metrics:\n" + "-" * 50 + "\n")

            # 高度指标
            f.write("\nHeight Prediction Metrics:\n")
            f.write(f"  Root Mean Squared Error (RMSE): {metrics_dict['Height RMSE (m)']:.4f} m\n")
            f.write(f"  Coefficient of Determination (R²): {metrics_dict['Height R²']:.4f}\n")
            f.write(f"  Adjusted R²: {metrics_dict['Height Adjusted R²']:.4f}\n")
        print(f"指标已保存至: {save_path}")

    def _print_metrics(self, metrics_dict):
        """在控制台打印指标"""
        print("\n" + "-" * 50)
        print("Evaluation Metrics:")

        # 高度指标
        print("\nHeight Prediction Metrics:")
        print(f"  Root Mean Squared Error (RMSE): {metrics_dict['Height RMSE (m)']:.4f} m")
        print(f"  Coefficient of Determination (R²): {metrics_dict['Height R²']:.4f}")
        print(f"  Adjusted R²: {metrics_dict['Height Adjusted R²']:.4f}")
        print("\n" + "-" * 50)


if __name__ == '__main__':
    # 配置参数
    model_path = r'/home/ubuntu/tx_height_dataset/MSF-BHE/result/训练-按城市划分训练测试/newMamba_Enhanced_LMAM_Unetplusplus_3Areas.pth'  # 带POI的模型权重
    s2_fold = r'/media/ubuntu/Elements/test/test/s2'  # 哨兵2数据路径
    s1_fold = r'/media/ubuntu/Elements/test/test/s1'  # 哨兵1数据路径
    poi_fold = r'/media/ubuntu/Elements/test/test/poi_feature'  # POI数据路径
    testlabel_fold = r'/media/ubuntu/Elements/test/test/WSF'  # 建筑足迹标签路径
    testheight_fold = r'/media/ubuntu/Elements/test/test/height'  # 高度数据路径
    csv_file_path =r'/media/ubuntu/Elements/test/test/file/datalist_test.csv'  # 测试文件列表
    label_list = ["Non-building", "Building"]  # 分类标签
    output_dir = r'/media/ubuntu/Elements/result/按城市划分训练测试/pred'
    # 输出目录
    batchsize = 1
    use_gpu = torch.cuda.is_available()


    # 运行预测
    predictor = Predictor(label_list, model_path, output_dir, use_gpu)
    predictor.predict(
        s2_fold, s1_fold, poi_fold,
        testlabel_fold, testheight_fold,
        csv_file_path, batchsize=batchsize
    )

