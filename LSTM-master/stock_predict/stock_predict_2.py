# coding=utf-8

# 常用库导入
import pandas as pd               # 用于读取 csv、处理表格数据
import numpy as np                # 数值计算
import matplotlib.pyplot as plt   # 画图
import tensorflow as tf
import tensorflow.compat.v1 as tf  # 下面用的是 TF1.x 风格的 API
tf.disable_v2_behavior()          # 关闭 TF2 行为，启用 TF1.x 兼容模式

# ------------------ 超参数与全局变量 ------------------
rnn_unit = 10      # LSTM 隐层神经元个数（每层的隐藏维度）
lstm_layers = 2    # LSTM 堆叠层数（多层 LSTM）
input_size = 7     # 每个 time step 输入的特征维（这里取第3-9列的前7列作为输入）
output_size = 1    # 输出维度（每个 time step 预测 1 个值）
lr = 0.0006        # 学习率

# ———————— 导入数据 —————————
# 打开 CSV 文件并读取（相对路径）
f = open(r'stock_predict\dataset_2.csv')
df = pd.read_csv(f)               # 用 pandas 读 csv 到 DataFrame
data = df.iloc[:, 2:10].values    # 选择第3~10列（索引从0开始，所以2:10），转换成 numpy 数组
# 说明：data 的每一行对应一个时间点的 8 列数据，前7列是输入特征，第8列是要预测的目标

# ==================== 获取训练集的函数 ====================
def get_train_data(batch_size=60, time_step=20, train_begin=0, train_end=5800):
    """
    返回:
      batch_index: 用于分 batch 的起始索引列表
      train_x: list of samples，每个元素为 time_step x input_size 的序列（已标准化）
      train_y: list of labels，每个元素为 time_step x 1 的序列（已标准化）
    参数:
      batch_size: 用于形成 batch 的步长（不是每个 batch 的样本数，而是分 batch 的间隔）
      time_step: 时间步长（序列长度）
      train_begin/train_end: 在 data 中切出训练数据的区间
    """
    batch_index = []                             # 保存每个 batch 的起始位置索引
    data_train = data[train_begin:train_end]     # 截取训练区间
    # 对每一列做标准化：减均值除以标准差（column-wise）
    normalized_train_data = (data_train - np.mean(data_train, axis=0)) / np.std(data_train, axis=0)
    train_x, train_y = [], []                    # 初始化列表，后面 append 向量/序列
    # 遍历每一个可能的 time window
    for i in range(len(normalized_train_data) - time_step):
        if i % batch_size == 0:
            batch_index.append(i)                # 每隔 batch_size 记录一个 batch 起点
        # 取 i .. i+time_step-1 的前7列作为输入 x（shape: time_step x 7）
        x = normalized_train_data[i:i + time_step, :7]
        # 取同一 window 的第8列（索引7）作为 y（shape: time_step,）再扩展成列向量 time_step x 1
        y = normalized_train_data[i:i + time_step, 7, np.newaxis]
        train_x.append(x.tolist())              # 转为 list 存入（为了后面 feed to TF）
        train_y.append(y.tolist())
    # 最后一个 batch 的结束索引（用于切片）
    batch_index.append((len(normalized_train_data) - time_step))
    return batch_index, train_x, train_y

# ==================== 获取测试集的函数 ====================
def get_test_data(time_step=20, test_begin=5800):
    """
    返回:
      mean, std: 用于把标准化数据反算回来（还原真实值）
      test_x: list of 测试样本，每个元素为 time_step x input_size
      test_y: list of 对应真实标签（按时间序列展平）
    说明: 测试数据按照 time_step 切成若干段，最后一段可能不足 time_step，会单独加入
    """
    data_test = data[test_begin:]                     # 取测试区间
    mean = np.mean(data_test, axis=0)                 # 记录均值、方差用于反归一化
    std = np.std(data_test, axis=0)
    normalized_test_data = (data_test - mean) / std   # 标准化
    # 计算可以划分成多少个完整的 time_step 窗口（向上取整）
    size = (len(normalized_test_data) + time_step - 1) // time_step
    test_x, test_y = [], []
    # 对所有完整窗口进行切分
    for i in range(size - 1):  # 注意这里 size-1，是把最后一个（可能不满的）单独处理
        x = normalized_test_data[i * time_step:(i + 1) * time_step, :7]
        y = normalized_test_data[i * time_step:(i + 1) * time_step, 7]
        test_x.append(x.tolist())
        # test_y 用 extend 将序列拼接到大列表中（测试标签按时间轴展平成一维）
        test_y.extend(y)
    # 把最后一个不满 time_step 的尾部也加入 test_x/test_y
    test_x.append((normalized_test_data[(i + 1) * time_step:, :7]).tolist())
    test_y.extend((normalized_test_data[(i + 1) * time_step:, 7]).tolist())
    return mean, std, test_x, test_y

# ==================== 定义网络参数（权重、偏置） ====================
# 这里使用 tf.Variable 随机初始化输入层和输出层的权重
weights = {
    'in': tf.Variable(tf.random_normal([input_size, rnn_unit])),  # 输入到 LSTM 前的全连接权重
    'out': tf.Variable(tf.random_normal([rnn_unit, 1]))           # LSTM 输出到预测的全连接权重
}
biases = {
    'in': tf.Variable(tf.constant(0.1, shape=[rnn_unit, ])),     # 输入层偏置
    'out': tf.Variable(tf.constant(0.1, shape=[1, ]))            # 输出层偏置
}
# dropout 保持率的占位符（训练时给 0.5，预测时给 1.0）
keep_prob = tf.placeholder(tf.float32, name='keep_prob')

# ==================== 构建 LSTM 单元的函数 ====================
def lstmCell():
    """
    构造一个单层 LSTM 单元并包装 dropout。
    注意：这里返回的是 basicLstm（未包装的），但代码里实际在 MultiRNNCell 中使用了 lstmCell()。
    如果想生效 dropout，应该返回 drop（DropoutWrapper 的结果）。
    目前返回 basicLstm（即没有 dropout 生效）——保留原代码行为。
    """
    basicLstm = tf.nn.rnn_cell.BasicLSTMCell(rnn_unit)  # 创建 BasicLSTMCell
    drop = tf.nn.rnn_cell.DropoutWrapper(basicLstm, output_keep_prob=keep_prob)  # 包装 dropout
    return basicLstm  # 注意：此处返回 basicLstm 而不是 drop，若想启用 dropout，请改为 return drop

# ==================== 定义 LSTM 前向计算 ====================
def lstm(X):
    """
    X: 占位符或输入 tensor，shape = [batch_size, time_step, input_size]
    返回:
      pred: LSTM 在每个 time_step 的输出预测（已展平为 [batch*time_step, 1] 的形式）
      final_states: LSTM 的最终状态（可以用来做状态传递或分析）
    说明：此处对输入做了一层全连接变换，再输入到多层 LSTM 中；最后再经一层全连接得到预测
    """
    # 动态获取 batch_size 与 time_step（支持不同 batch 下序列长度相同）
    batch_size = tf.shape(X)[0]   # 动态批次大小（placeholder 的第一维）
    time_step = tf.shape(X)[1]    # 动态时间步长（placeholder 的第二维）

    w_in = weights['in']          # 输入映射权重，shape: [input_size, rnn_unit]
    b_in = biases['in']           # 输入映射偏置，shape: [rnn_unit,]

    # 把三维张量 reshape 为二维以便做矩阵乘法: [batch*time_step, input_size]
    input = tf.reshape(X, [-1, input_size])  # 将 tensor 转成 2 维进行计算
    # 输入层的全连接：把 input_size 投影到 rnn_unit 维度，作为 LSTM 的特征输入
    input_rnn = tf.matmul(input, w_in) + b_in
    # 再 reshape 回三维：[batch, time_step, rnn_unit]，喂给 LSTM
    input_rnn = tf.reshape(input_rnn, [-1, time_step, rnn_unit])

    # 创建多层 LSTM：把 lstmCell() 调用 lstm_layers 次组成 MultiRNNCell
    cell = tf.nn.rnn_cell.MultiRNNCell([lstmCell() for i in range(lstm_layers)])
    # 初始化 LSTM 的初始状态为全 0（shape 与 cell 相匹配）
    init_state = cell.zero_state(batch_size, dtype=tf.float32)

    # 使用 dynamic_rnn 计算 LSTM 的前向传播（支持变长序列等）
    # output_rnn: shape = [batch, time_step, rnn_unit]
    # final_states: 最终的隐状态（包括各层的 c 和 h）
    output_rnn, final_states = tf.nn.dynamic_rnn(cell, input_rnn, initial_state=init_state, dtype=tf.float32)

    # 把 output_rnn reshape 为 2D，方便接输出层： [batch*time_step, rnn_unit]
    output = tf.reshape(output_rnn, [-1, rnn_unit])

    # 输出层的权重与偏置
    w_out = weights['out']   # shape: [rnn_unit, 1]
    b_out = biases['out']    # shape: [1,]

    # 最后一层全连接，得到每个 time step 的预测值 pred（未 reshape 回 batch/time_step 形式）
    pred = tf.matmul(output, w_out) + b_out

    return pred, final_states

# ==================== 训练模型 ====================
def train_lstm(batch_size=60, time_step=20, train_begin=2000, train_end=5800):
    # 定义占位符：X 的形状为 [None, time_step, input_size]，None 表示 batch 可以变化
    X = tf.placeholder(tf.float32, shape=[None, time_step, input_size])
    Y = tf.placeholder(tf.float32, shape=[None, time_step, output_size])  # 目标为 time_step x 1 的序列

    # 获取训练数据（根据 train_begin/end 指定区间）
    batch_index, train_x, train_y = get_train_data(batch_size, time_step, train_begin, train_end)

    # 使用命名空间 "sec_lstm" 方便后面恢复模型时指定同一 scope
    with tf.variable_scope("sec_lstm"):
        pred, _ = lstm(X)  # pred 的 shape: [batch*time_step, 1]

    # 计算 loss：把 pred 与真实 Y 展平成一维后计算均方误差
    loss = tf.reduce_mean(tf.square(tf.reshape(pred, [-1]) - tf.reshape(Y, [-1])))

    # 优化器：Adam 最小化 loss
    train_op = tf.train.AdamOptimizer(lr).minimize(loss)

    # 保存模型对象，最多保存 15 个 checkpoint
    saver = tf.train.Saver(tf.global_variables(), max_to_keep=15)

    # 启动 Session 训练
    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())  # 初始化变量
        # 这里固定训练 100 个 epoch（可以增大以提高效果）
        for i in range(20):
            # 遍历所有 batch
            for step in range(len(batch_index) - 1):
                # 取出当前 batch 的 train_x 和 train_y（batch_index 保存起点、终点）
                batch_x = train_x[batch_index[step]:batch_index[step + 1]]
                batch_y = train_y[batch_index[step]:batch_index[step + 1]]
                # 执行一次训练并拿回 loss 值
                _, loss_ = sess.run([train_op, loss],
                                    feed_dict={X: batch_x, Y: batch_y, keep_prob: 0.5})
            print("Number of iterations:", i, " loss:", loss_)
        # 保存模型到指定路径
        print("model_save: ", saver.save(sess, 'stock_predict\\model_save2\\modle.ckpt'))
        print("The train has finished")


# 运行训练（默认参数）
train_lstm()

# ==================== 预测模型 ====================
def prediction(time_step=20):
    # 定义与训练时相同形状的占位符
    X = tf.placeholder(tf.float32, shape=[None, time_step, input_size])

    # 获取测试数据与用于还原的均值方差
    mean, std, test_x, test_y = get_test_data(time_step)

    # 使用与训练相同的变量域（reuse= AUTO_REUSE 允许重用变量）
    with tf.variable_scope("sec_lstm", reuse=tf.AUTO_REUSE):
        pred, _ = lstm(X)

    saver = tf.train.Saver(tf.global_variables())
    with tf.Session() as sess:
        # 恢复最近的 checkpoint（latest_checkpoint 会返回最新保存的 ckpt 文件名）
        module_file = tf.train.latest_checkpoint('stock_predict\\model_save2')
        saver.restore(sess, module_file)

        test_predict = []
        # 遍历测试集的每个 sample（test_x 存的每个元素是一个序列 time_step x 7）
        for step in range(len(test_x) - 1):
            # 进行预测：输入一个 batch（这里只输入 1 个样本），keep_prob 在预测时设为 1（不 dropout）
            prob = sess.run(pred, feed_dict={X: [test_x[step]], keep_prob: 1})
            predict = prob.reshape((-1))        # 把预测展平成一维（time_step,）
            test_predict.extend(predict)        # 将每个 time_step 的预测拼接到总列表

        # 将标准化后的结果反归一化回真实值（使用第8列的均值与 std）
        test_y = np.array(test_y) * std[7] + mean[7]
        test_predict = np.array(test_predict) * std[7] + mean[7]

        # 计算相对误差的平均值作为一个粗略的“准确度”指标
        acc = np.average(np.abs(test_predict - test_y[:len(test_predict)]) / test_y[:len(test_predict)])
        print("The accuracy of this predict:", acc)

        # 画图比较预测值与真实值（折线图）
        plt.figure()
        plt.plot(list(range(len(test_predict))), test_predict)     # 预测（蓝线）
        plt.plot(list(range(len(test_y))), test_y)                 # 真实（红线）
        plt.show()

# 运行预测
prediction()
