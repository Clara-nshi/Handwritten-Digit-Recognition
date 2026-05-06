import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
import joblib


def train_model():
    """
        训练KNN手写数字识别模型

        功能说明：
        1. 读取CSV数据文件
        2. 数据预处理（归一化）
        3. 划分训练集和测试集
        4. 创建并训练KNN分类器
        5. 评估模型准确率
        6. 保存训练好的模型到文件

        参数：
            无

        返回：
            无返回值，直接保存模型文件并打印训练结果
    """
    # 检查数据文件是否存在
    if not os.path.exists("手写数字识别.csv"):
        print("错误：找不到数据文件 '手写数字识别.csv'")
        return

    # 自动创建model文件夹
    if not os.path.exists("model"):
        os.makedirs("model")

    data = pd.read_csv("手写数字识别.csv")
    x = data.iloc[:, 1:] / 255
    y = data.iloc[:, 0]

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, stratify=y, random_state=0)

    estimator = KNeighborsClassifier(n_neighbors=3)
    estimator.fit(x_train, y_train)

    acc = estimator.score(x_test, y_test)
    print("测试集准确率：%.2f" % acc)

    joblib.dump(estimator, "model/knn.pth")
    print("模型保存成功！")