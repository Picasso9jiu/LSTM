# LSTM 时间序列分析预测

使用 LSTM 神经网络进行时间序列数据预测分析，基于 PyTorch、TensorFlow 框架及 Keras 接口开发网络模型。涵盖数据清洗、特征提取、数据建模与预测。

## 项目结构

```
LSTM/
├── cnn-lstm.ipynb               # CNN+LSTM 混合模型：德里气候温度预测
├── archive/                     # 数据集（训练/测试）
├── LSTM-master/
│   ├── LSTM系列/                 # LSTM 单变量/多变量/多步预测
│   │   ├── LSTM单变量1~5/        # 香皂销量预测（shampoo-sales）
│   │   ├── LSTM多变量1~3/        # 空气污染预测（air_pollution）
│   │   └── Multi-Step LSTM预测/  # 多步滚动预测
│   ├── LSTM_Fly/                # LSTM 回归网络入门（airline-passengers）
│   ├── stock_predict/           # 股票预测（PyTorch）
│   ├── LSTM无框架源码实现/       # 从零手写 LSTM（纯 NumPy 实现）
│   └── 长短期记忆(LSTM)/
│       ├── LSTM的特性/           # 编码器-解码器、TimeDistributed、有状态网络
│       ├── Keras生命周期/        # Keras 中 LSTM 模型的 5 步操作
│       ├── LSTM的数据准备/       # 缺失值处理、归一化/标准化、差分、One-Hot
│       ├── 使用LSTM建模/         # 堆叠 LSTM、模型保存、过拟合/欠拟合诊断
│       └── LSTM实例/             # 空气质量 & 洗发水销量完整案例
```

## 主要内容

### CNN + LSTM 混合模型
- 使用 CNN 提取局部时序特征，LSTM 捕捉长期依赖
- 在德里每日气候数据集上预测平均温度

### LSTM 单变量预测
- 观测值缩放、时间序列转监督学习数据
- 差分消除趋势与季节性
- 完整 LSTM 案例与健壮性改进

### LSTM 多变量预测
- 空气污染数据集（多特征输入）
- 数据预处理、特征工程
- 多步预测（Multi-Step）

### 股票预测
- 基于 PyTorch 的股票价格预测
- 包含数据加载、模型训练与保存

### LSTM 无框架源码实现
- 纯 NumPy 手动实现 LSTM 前向/反向传播
- 包含 RNN、CNN、FC、BN、激活函数、优化器等模块

### LSTM 理论与实战
- 编码器-解码器架构与回声序列
- 输入输出对与 TimeDistributed 层
- 有状态 vs 无状态 LSTM
- Keras 5 步生命周期
- 数据准备：缺失值、归一化、One-Hot 编码、序列重塑
- 堆叠 LSTM、过拟合/欠拟合诊断

## 环境依赖

- Python 3.x
- PyTorch / TensorFlow / Keras
- NumPy, Pandas, Matplotlib
- Scikit-learn

## 数据集

| 数据集 | 用途 |
|--------|------|
| DailyDelhiClimate | 德里每日气候（温度、湿度、风速、气压） |
| shampoo-sales | 洗发水月度销量 |
| airline-passengers | 航空月度乘客数 |
| air_pollution | 空气污染数据 |
| stock datasets | 股票历史数据 |

## 参考链接

- [TimeSeriesForecasting — AR/ARIMA 模型合集](https://github.com/yangwohenmai/TimeSeriesForecasting)
- [DeepLearningForTSF — 深度学习时间序列合集](https://github.com/yangwohenmai/DeepLearningForTSF)
- [NLP — 文本分析项目合集](https://github.com/yangwohenmai/NLP)
