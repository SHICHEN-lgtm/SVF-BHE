import os
import pandas as pd
import torch
from torch import nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import gc

# 导入自定义模块
from data.dataset import myDataset
from models.MSF_BHE import MSF_BHE
from utils.metrics import metrics
# 导入utils中的工具函数（新增split_train_valid）
from utils.utils import load_config, plot_training_val_loss, save_loss_history_to_csv, split_train_valid

gc.collect()

# ---------------------- CNN类：删除内置split_train_valid，调用utils工具 ----------------------
class CNN(object):
    def __init__(self, config, model_name=None, csv_file=None):
        # 初始化数据路径变量
        self.s2_fold, self.s1_fold, self.poi_fold = None, None, None
        self.height_fold = None

        # 拆分配置块，方便调用
        self.config = config
        self.data_config = config["data"]
        self.training_config = config["training"]
        self.model_config = config["model"]
        self.data_paths_config = config["data_paths"]
        self.output_config = config["output"]

        # 初始化核心超参数（修改：对lr做强制浮点数转换）
        self.learning_rate = float(self.training_config["lr"])  # 关键修改：转float
        self.smooth = 1e-5
        self.model_name = model_name or self.training_config["model_name"]
        self.csv_file = csv_file or self.data_paths_config["csv_path"]

        # 从配置读取输出路径
        self.model_save_path = self.output_config["model_save_path"]
        self.loss_plot_path = self.output_config["loss_plot_path"]
        self.loss_csv_path = self.output_config["loss_csv_path"]

    def train(self):
        '''
        训练模型（所有配置从config.yaml读取，调用utils工具处理损失绘图/保存、数据集划分）
        '''
        # 1. 读取数据路径
        self.s2_fold = self.data_paths_config["s2_fold"]
        self.s1_fold = self.data_paths_config["s1_fold"]
        self.poi_fold = self.data_paths_config["poi_fold"]
        self.height_fold = self.data_paths_config["height_fold"]

        # 2. 读取核心训练/模型参数（全量修改：添加类型转换，避免字符串问题）
        EPOCHS = int(self.training_config["epochs"])  # 轮数转整数
        batchsize = int(self.data_config["batch_size"])  # 批次大小转整数
        valid_rate = float(self.training_config["valid_rate"])  # 验证集比例转浮点数
        norm_val = float(self.training_config["norm_val"])  # 归一化参数转浮点数
        out_classes = int(self.model_config["n_classes"])  # 输出类别数转整数

        # 补充：优化器/调度器所需参数的类型转换（关键，避免后续报错）
        weight_decay = float(self.training_config["weight_decay"])  # 权重衰减转浮点数
        momentum = float(self.training_config["momentum"])  # SGD动量转浮点数
        step_size = int(self.training_config["step_size"])  # 调度器步长转整数
        gamma = float(self.training_config["gamma"])  # 调度器衰减系数转浮点数

        # 3. 初始化模型
        try:
            model = MSF_BHE(
                n_classes=out_classes,
                patch_size=self.data_config["patch_size"],
                s1_ch=self.data_config["s1_channel"],
                s2_ch=self.data_config["s2_channel"],
                poi_ch=self.data_config["poi_channel"]
            )
        except TypeError:
            print("⚠️  模型MSF_BHE不支持额外参数，使用基础初始化")
            model = MSF_BHE(n_classes=out_classes)
        model = model.cuda()

        # 4. 损失函数与优化器
        # 4. 损失函数与优化器
        criterion_name = self.training_config["criterion"]
        if criterion_name == "MAELoss":
            reg_criterion = nn.L1Loss()
        else:
            reg_criterion = nn.MSELoss()

        optimizer_params = {
            "params": model.parameters(),
            "lr": self.learning_rate,  # 已在__init__中转为float
            "weight_decay": weight_decay  # 使用转换后的浮点数（修改点）
        }
        optimizer_name = self.training_config["optimizer"]
        if optimizer_name == "Adam":
            optimizer = optim.Adam(**optimizer_params)
        elif optimizer_name == "AdamW":
            optimizer = optim.AdamW(**optimizer_params)
        else:
            optimizer = optim.SGD(
                **optimizer_params,
                momentum=momentum  # 使用转换后的浮点数（修改点）
            )

        # 5. 学习率调度器
        lr_scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=step_size,  # 使用转换后的整数（修改点）
            gamma=gamma  # 使用转换后的浮点数（修改点）
        )

        # 6. 调用utils工具函数：划分训练/验证集（删除内置方法，改用外部工具）
        train_set, val_set = split_train_valid(self.csv_file, self.s2_fold, valid_rate)
        train_numb = len(train_set)
        valid_numb = len(val_set)
        print(f"训练数据数量: {train_numb}")
        print(f"验证数据数量: {valid_numb}")

        # 7. 创建数据加载器
        traindata = myDataset(
            self.s2_fold, self.s1_fold, self.poi_fold,
            train_set, None, self.height_fold, train_set, norm_value=norm_val
        )
        trainloader = DataLoader(
            traindata,
            batchsize,
            shuffle=True,
            num_workers=self.data_config["num_workers"],
            pin_memory=True
        )

        validdata = myDataset(
            self.s2_fold, self.s1_fold, self.poi_fold,
            val_set, None, self.height_fold, val_set, norm_value=0
        )
        validloader = DataLoader(
            validdata,
            batchsize,
            shuffle=False,
            num_workers=self.data_config["num_workers"],
            pin_memory=True
        )

        # 8. 初始化训练变量
        best_val_loss = 1000000
        history = []

        # 9. 训练循环
        for epoch in range(EPOCHS):
            train_loss = 0.0
            train_pbar = tqdm(trainloader, dynamic_ncols=True, unit='batch')

            # 训练阶段
            model.train()
            for s2, s1, poi, height in train_pbar:
                s2 = s2.cuda()
                s1 = s1.cuda()
                poi = poi.cuda()
                height = height.float().cuda()

                optimizer.zero_grad()
                out_reg = model(s1, s2, poi)
                loss = reg_criterion(out_reg, height)
                loss.backward()
                optimizer.step()

                train_loss += loss.item() * s1.size(0)
                train_pbar.set_postfix({
                    'batch_loss': f'{loss.item():.4f}',
                    'avg_loss': f'{train_loss / (len(train_pbar) * batchsize):.4f}'
                })

            # 学习率更新
            lr_scheduler.step()

            # 验证阶段
            val_loss = self.validation(model, validloader, reg_criterion)

            # 计算平均损失
            train_loss_avg = train_loss / len(trainloader)
            val_loss_avg = val_loss / len(validloader)

            # 记录损失历史
            history.append([train_loss_avg, val_loss_avg])

            # 打印epoch结果
            print(
                f"Epoch {epoch + 1}/{EPOCHS}\n"
                f"Train: Loss={train_loss_avg:.4f} "
                f"Valid: Loss={val_loss_avg:.4f} "
            )

            # 保存最佳模型
            if val_loss_avg < best_val_loss:
                final_model_path = self.model_save_path.format(self.model_name)
                os.makedirs(os.path.dirname(final_model_path), exist_ok=True)
                torch.save(model.state_dict(), final_model_path)
                print(f"保存最佳模型 (loss: {val_loss_avg:.4f}) 至 {final_model_path}")
                best_val_loss = val_loss_avg

            # 调用utils工具函数：绘制损失曲线（验证损失<33时）
            plot_training_val_loss(history, self.loss_plot_path)

            # 调用utils工具函数：保存损失历史到CSV
            save_loss_history_to_csv(history, self.loss_csv_path)

            gc.collect()

    def validation(self, model, validloader, reg_criterion):
        """验证函数，返回总验证损失"""
        model.eval()
        val_loss = 0.0

        valid_pbar = tqdm(validloader, dynamic_ncols=True, unit='batch')
        with torch.no_grad():
            for s2, s1, poi, height in valid_pbar:
                s2 = s2.cuda()
                s1 = s1.cuda()
                poi = poi.cuda()
                height = height.float().cuda()

                pred = model(s1, s2, poi)
                loss = reg_criterion(pred, height)
                val_loss += loss.item() * s1.size(0)
                valid_pbar.set_postfix(batch_loss=f'{loss.item():.4f}')

        model.train()
        return val_loss

# ---------------------- 主函数：运行训练 ----------------------
if __name__ == '__main__':
    # 1. 加载配置
    config = load_config(config_path="/home/ubuntu/tx_height_dataset/MSF-BHE/config.yaml")

    # 2. 设置GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = config["global"]["cuda_visible_devices"]

    # 3. 初始化训练器并开始训练
    cnn = CNN(
        config=config,
        model_name=config["training"]["model_name"],
        csv_file=config["data_paths"]["csv_path"]
    )
    cnn.train()
