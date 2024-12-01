import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
mpl.use('Agg')
import os
plt.rcParams['font.sans-serif']=['SimHei'] #用来正常显示中文标签
plt.rcParams['axes.unicode_minus']=False #用来正常显示负号 #有中文出现的情况，需要u'内容'
# list归一化
def normalization(data):
    min_value = min(data)
    max_value = max(data)
    if (max_value == min_value): return [0.0]*len(data)
    new_list = []
    for i in data:
        new_list.append((i - min_value) / (max_value - min_value))
    return new_list
# 画图函数
base_path='./'
def painting(ts_data, folderName, size = 64):
    if not os.path.exists(folderName):
        os.makedirs(folderName)
    x_norm = range(0, ts_data.shape[1])
    for index in range(len(ts_data)):
        try:
            y = ts_data.iloc[index,:].tolist()
        except:
            y = ts_data[index, :].tolist()
        y_norm = normalization(y)
        fig = plt.figure(figsize=(size/100, size/100), dpi=100)
        plt.plot(x_norm, y_norm, lw=1.5, color = 'k')
        plt.axis('off')
        fig.savefig( folderName  + str(index) + '.jpg')
        fig.clf()
        plt.close()
    return

