import os
# 导本地包
# 显示数据集中指定索引的手写数字图片
from show import show_digit
# 训练KNN手写数字识别模型
from train import train_model
# 使用训练好的模型识别自定义的手写数字图片
from test import test_model

if __name__ == "__main__":
    # 先确保数据文件存在
    if not os.path.exists("手写数字识别.csv"):
        print("请确保 '手写数字识别.csv' 文件在当前目录下")
    else:
        show_digit(idx=100)
        train_model()
        test_model()
