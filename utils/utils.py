import os
import yaml
import pandas as pd
import random
from matplotlib import pyplot as plt

# ---------------------- 加载yaml配置文件 ----------------------
def load_config(config_path="config.yaml"):
    """
    加载yaml配置文件，统一管理项目参数
    :param config_path: yaml文件路径
    :return: 配置字典
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"配置文件不存在：{config_path}")
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    return config

# ---------------------- 绘制训练/验证损失曲线 ----------------------
def plot_training_val_loss(history, loss_plot_path):
    """
    绘制训练集和验证集损失曲线，并保存到指定路径
    :param history: 损失历史列表，格式为[[train_loss1, val_loss1], [train_loss2, val_loss2], ...]
    :param loss_plot_path: 损失曲线图片保存路径
    """
    # 提取训练/验证损失
    train_losses = [h[0] for h in history]
    val_losses = [h[1] for h in history]

    # 绘制图表
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='Training Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()

    # 确保输出目录存在
    output_dir = os.path.dirname(loss_plot_path)
    os.makedirs(output_dir, exist_ok=True)

    # 保存并关闭图表
    plt.savefig(loss_plot_path)
    plt.show()
    plt.close()

# ---------------------- 保存损失历史到CSV文件 ----------------------
def save_loss_history_to_csv(history, loss_csv_path):
    """
    将训练/验证损失历史保存到CSV文件，方便后续分析
    :param history: 损失历史列表，格式为[[train_loss1, val_loss1], [train_loss2, val_loss2], ...]
    :param loss_csv_path: 损失CSV文件保存路径
    """
    # 构造DataFrame
    columns = ['Train Loss', 'Val Loss']
    df = pd.DataFrame(history, columns=columns)

    # 确保输出目录存在
    output_dir = os.path.dirname(loss_csv_path)
    os.makedirs(output_dir, exist_ok=True)

    # 保存CSV文件
    df.to_csv(loss_csv_path, index=False)

# ---------------------- 新增：划分训练集/验证集 ----------------------
def split_train_valid(csv_file, s2_fold, valid_rate=0.25):
    """
    从CSV文件或S2数据文件夹划分训练集和验证集
    :param csv_file: CSV文件路径（包含filename列），为None时从s2_fold读取
    :param s2_fold: S2数据文件夹路径，csv_file为None时生效
    :param valid_rate: 验证集占比
    :return: train_set（训练集文件名列表）、val_set（验证集文件名列表）
    """
    if csv_file:
        df = pd.read_csv(csv_file)
        if 'filename' not in df.columns:
            raise ValueError("CSV文件必须包含'filename'列")
        train_url = df['filename'].dropna().tolist()
    else:
        train_url = [f for f in os.listdir(s2_fold)]

    random.shuffle(train_url)
    total_num = len(train_url)
    val_num = int(valid_rate * total_num)
    val_set = train_url[:val_num]
    train_set = train_url[val_num:]
    return train_set, val_set
