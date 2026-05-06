import os
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter

import matplotlib
matplotlib.use('TkAgg')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def show_digit(idx):
    """
      显示数据集中指定索引的手写数字图片

      功能说明：
      1. 读取CSV文件中的手写数字数据
      2. 检查索引是否在有效范围内
      3. 获取指定索引的图片数据和标签
      4. 将784个像素点重塑为28x28的图片矩阵
      5. 使用matplotlib显示灰度图片

      参数：
          idx: int - 要显示的数字在数据集中的索引位置（从0开始）

      返回：
          无返回值，直接显示图片和相关信息
      """
    # 检查文件是否存在
    if not os.path.exists("手写数字识别.csv"):
        print("错误：找不到数据文件 '手写数字识别.csv'")
        return

    data = pd.read_csv("手写数字识别.csv")
    if idx < 0 or idx > len(data) - 1:
        print(f"错误：索引 {idx} 超出范围 (0-{len(data) - 1})")
        return
    x = data.iloc[:, 1:]
    y = data.iloc[:, 0]
    print("数据基本信息：", x.shape)
    print("类别数据比例：", Counter(y))
    print("当前数字的标签为：", y[idx])

    data_ = x.iloc[idx].values
    data_ = data_.reshape(28, 28)
    plt.axis('off')
    plt.imshow(data_, cmap='gray')
    plt.show()