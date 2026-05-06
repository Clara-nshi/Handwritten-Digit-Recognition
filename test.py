import os
import cv2
import joblib
import numpy as np
import matplotlib.pyplot as plt

import matplotlib
matplotlib.use('TkAgg')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def test_model():
    """
    使用训练好的模型识别自定义的手写数字图片

    功能说明：
    1. 检查模型文件和图片文件是否存在
    2. 读取并预处理自定义图片（灰度化、缩放、反色、归一化）
    3. 显示预处理后的图片
    4. 加载训练好的KNN模型
    5. 对图片进行预测并输出识别结果

    参数：
        无

    返回：
        无返回值，直接显示预测结果和图片

    注意事项：
        - 图片路径默认为"img/demo.png"
        - 会自动判断是否需要反色（白底黑字转为黑底白字）
        - 图片会被强制缩放到28x28像素
    """
    # 检查模型是否存在
    if not os.path.exists("model/knn.pth"):
        print("错误：找不到模型文件 'model/knn.pth'，请先运行训练")
        return

    img_path = "img/row_20__0.png"  # 你的图片路径

    # 检查图片是否存在
    if not os.path.exists(img_path):
        print(f"错误：找不到图片文件 '{img_path}'")
        print("提示：请创建 img 文件夹并放入 demo.png 图片")
        return

    # 1. 灰度读取
    img = cv2.imread(img_path, 0)
    if img is None:
        print("错误：无法读取图片文件")
        return

    # 2. 强制缩放到28x28
    img = cv2.resize(img, (28, 28))

    # 3. 反色（白底黑字 → 转为黑底白字）
    # 判断是否需要反色：计算图片的平均灰度值
    if np.mean(img) > 127:
        # 如果平均灰度较高（偏白），说明是白底，需要反色
        img = 255 - img

    # 4. 归一化
    img = img / 255.0

    # 显示处理后的图
    plt.imshow(img, cmap='gray')
    plt.axis('off')
    plt.title("预处理后的图片")
    plt.show()

    # 预测
    knn = joblib.load("model/knn.pth")
    y_pred = knn.predict(img.reshape(1, -1))
    print(f"您绘制的数字是：{y_pred[0]}")