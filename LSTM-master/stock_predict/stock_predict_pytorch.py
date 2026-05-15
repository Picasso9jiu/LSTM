# ------------------ 导入常用库 ------------------
import pandas as pd  # 用于读取和处理CSV数据表
import numpy as np  # 数值计算和数组操作
import matplotlib.pyplot as plt  # 绘图工具，用于可视化预测结果
import torch  # PyTorch深度学习框架
import torch.nn as nn  # 神经网络模块
from torch.utils.data import Dataset, DataLoader, random_split  # 数据集基类、数据加载器、数据划分工具
from sklearn.metrics import r2_score  # 用于评价预测的R²指标

# ------------------ 超参数 ------------------
rnn_unit = 10      # LSTM隐藏层神经元数量
lstm_layers = 2    # LSTM堆叠层数
input_size = 7     # 输入特征维度（这里取open, close, low, high, volume, money, change）
output_size = 1    # 输出维度（预测标签列）
lr = 0.0001        # 学习率
batch_size = 128    # 每批次样本数
time_step = 20     # LSTM时间步长度，每个样本使用过去20天的数据
train_begin = 0    # 从数据的第0条开始训练
train_end = 5800   # 训练数据结束索引
epochs = 100       # 总训练轮数
val_split = 0.2    # 验证集占训练集比例

# ------------------ 导入数据 ------------------
df = pd.read_csv(r'stock_predict\dataset_2.csv')  # 读取CSV文件
data = df.iloc[:, 2:10].values  # 取第3到第10列，第1-7列是输入，第8列是目标标签

# ------------------ 构建数据集 ------------------
class StockDataset(Dataset):
    """自定义数据集，将时间序列数据转为 LSTM 输入形式"""
    def __init__(self, data, time_step, begin=0, end=None):
        # 截取训练范围的数据
        data_train = data[begin:end] if end is not None else data[begin:]
        # 计算均值和标准差，用于归一化
        self.mean = np.mean(data_train, axis=0)
        self.std = np.std(data_train, axis=0)
        # 标准化数据
        self.normalized_data = (data_train - self.mean) / self.std

        self.X, self.Y = [], []
        # 构造序列样本，每个样本长度为time_step
        for i in range(len(self.normalized_data) - time_step):
            x = self.normalized_data[i:i + time_step, :7]  # 输入特征序列
            y = self.normalized_data[i:i + time_step, 7]   # 输出标签序列
            self.X.append(x)
            self.Y.append(y)

    def __len__(self):
        # 返回数据集总样本数
        return len(self.X)

    def __getitem__(self, idx):
        # 返回指定索引的数据，转换为torch.tensor
        return torch.tensor(self.X[idx], dtype=torch.float32), \
               torch.tensor(self.Y[idx], dtype=torch.float32).unsqueeze(-1)  # Y增加最后一维

# ------------------ LSTM 模型 ------------------
class LSTMModel(nn.Module):
    """定义LSTM预测模型"""
    def __init__(self, input_size, rnn_unit, lstm_layers, output_size):
        super(LSTMModel, self).__init__()
        self.input_fc = nn.Linear(input_size, rnn_unit)  # 输入全连接层，把输入维度映射到隐藏维度
        self.lstm = nn.LSTM(input_size=rnn_unit, hidden_size=rnn_unit,
                            num_layers=lstm_layers, batch_first=True)  # LSTM层
        self.output_fc = nn.Linear(rnn_unit, output_size)  # 输出全连接层，将隐藏状态映射为预测值

    def forward(self, x):
        x = self.input_fc(x)   # 输入线性变换
        out, _ = self.lstm(x)  # LSTM前向传播，得到隐藏状态序列
        out = self.output_fc(out)  # 输出预测值序列
        return out

# ------------------ 数据加载 ------------------
dataset = StockDataset(data, time_step, train_begin, train_end)  # 构造训练数据集
val_size = int(len(dataset) * val_split)  # 验证集大小
train_size = len(dataset) - val_size     # 训练集大小
# 划分训练集和验证集
train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

# 创建数据加载器
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)  # 训练集按批次随机打乱
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)     # 验证集不打乱

# ------------------ 模型、优化器、损失 ------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # GPU/CPU
model = LSTMModel(input_size, rnn_unit, lstm_layers, output_size).to(device)  # 初始化模型并移动到设备
criterion = nn.MSELoss()  # 损失函数：均方误差
optimizer = torch.optim.Adam(model.parameters(), lr=lr)  # 优化器：Adam

# ------------------ 训练 ------------------
best_val_loss = float('inf')  # 保存最优验证损失
best_model_path = 'stock_predict/model_save2/best_model.pth'  # 最优模型路径

for epoch in range(epochs):
    model.train()  # 设置模型为训练模式
    epoch_loss = 0
    for batch_x, batch_y in train_loader:  # 遍历训练集每个批次
        batch_x, batch_y = batch_x.to(device), batch_y.to(device)  # 移动到设备
        optimizer.zero_grad()  # 梯度清零
        output = model(batch_x)  # 前向传播
        loss = criterion(output, batch_y)  # 计算损失
        loss.backward()  # 反向传播
        optimizer.step()  # 更新参数
        epoch_loss += loss.item()  # 累加批次损失
    train_loss = epoch_loss / len(train_loader)  # 平均训练损失

    # ------------------ 验证集评估 ------------------
    model.eval()  # 设置模型为评估模式
    val_loss = 0
    with torch.no_grad():  # 验证阶段不计算梯度
        for batch_x, batch_y in val_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            output = model(batch_x)
            loss = criterion(output, batch_y)
            val_loss += loss.item()
    val_loss /= len(val_loader)  # 平均验证损失

    # 保存验证损失最小模型
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), best_model_path)

    # 打印训练进度
    print(f"Epoch {epoch+1}/{epochs}, Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

print("Training finished. Best model saved at:", best_model_path)

# ------------------ 测试与预测 ------------------
def prediction(time_step=20):
    """对测试数据进行预测并绘图"""
    data_test = data[train_end:]  # 测试数据取训练集之后的数据
    mean = np.mean(data_test, axis=0)  # 计算均值
    std = np.std(data_test, axis=0)    # 计算标准差
    normalized_test_data = (data_test - mean) / std  # 标准化

    # ------------------ 划分测试序列 ------------------
    size = (len(normalized_test_data) + time_step - 1) // time_step
    test_x, test_y = [], []
    for i in range(size - 1):
        x = normalized_test_data[i*time_step:(i+1)*time_step, :7]  # 特征
        y = normalized_test_data[i*time_step:(i+1)*time_step, 7]   # 标签
        test_x.append(x)
        test_y.extend(y)
    x_last = normalized_test_data[(i+1)*time_step:, :7]  # 最后一段可能不足time_step
    y_last = normalized_test_data[(i+1)*time_step:, 7]
    if len(x_last) > 0:
        test_x.append(x_last)
        test_y.extend(y_last)

    # ------------------ 加载最优模型 ------------------
    model.load_state_dict(torch.load(best_model_path))
    model.eval()

    # ------------------ 预测 ------------------
    test_predict = []
    with torch.no_grad():  # 不计算梯度
        for seq in test_x:  # 遍历每段序列
            seq_tensor = torch.tensor(seq[np.newaxis, :, :], dtype=torch.float32).to(device)  # 增加batch维度
            pred = model(seq_tensor).cpu().numpy().reshape(-1)  # LSTM预测并转numpy
            test_predict.extend(pred)  # 拼接成完整预测序列

    # ------------------ 反归一化 ------------------
    test_y = np.array(test_y) * std[7] + mean[7]
    test_predict = np.array(test_predict) * std[7] + mean[7]

    # ------------------ 评价指标 ------------------
    mean_rel_error = np.mean(np.abs(test_predict - test_y[:len(test_predict)]) / test_y[:len(test_predict)]) * 100
    r2 = r2_score(test_y[:len(test_predict)], test_predict)

    print("Average relative error: {:.2f}%".format(mean_rel_error))
    print("R² score: {:.4f}".format(r2))

    # ------------------ 绘图 ------------------
    plt.figure()
    plt.plot(list(range(len(test_predict))), test_predict, label='Predict')
    plt.plot(list(range(len(test_y))), test_y, label='Real')
    plt.legend()
    plt.show()

# ------------------ 运行预测 ------------------
prediction()
