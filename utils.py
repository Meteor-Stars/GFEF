# some tools for wide deep model
# author: WenYi
# create: 2019-09-23
import time

import torch.nn as nn
import torch
import torch.nn.functional as F

import numpy as np
import pickle
# import torch
import random
from datetime import datetime
import torch
from sklearn.metrics import matthews_corrcoef, accuracy_score, precision_score, recall_score, f1_score, cohen_kappa_score, roc_auc_score, confusion_matrix, auc, roc_curve, precision_recall_curve

def eval_cus(y_classes, yhat_classes):
    """

    :param y_classes:  true labels
    :param yhat_classes: predicted labels
    :return:
    """

    accuracy = accuracy_score(y_classes, yhat_classes)
    # print('Accuracy: %f' % accuracy)
    # precision tp / (tp + fp)
    preci = precision_score(y_classes, yhat_classes,average='weighted')
    # print('Precision: %f' % preci)
    # recall: tp / (tp + fn)
    recal = recall_score(y_classes, yhat_classes,average='weighted')
    # print('Recall: %f' % recal)
    # f1: 2 tp / (2 tp + fp + fn)
    mcc = matthews_corrcoef(y_classes,yhat_classes)
    # print('mcc: %f' % mcc)
    f1 = f1_score(y_classes, yhat_classes,average='weighted')
    # print('F1 score: %f' % f1)
    # kappa
    kappa = cohen_kappa_score(y_classes, yhat_classes)

    # return accuracy, preci, recal, mcc, f1, kappa
    return {'accuracy':np.round(accuracy,3),'preci': np.round(preci,3),'recal':np.round(recal,3),'mcc':np.round(mcc,3) ,'f1':np.round(f1,3),'kappa':np.round(kappa,3)}
def linear(inp, out, dropout):
    """
    linear model module by nn.sequential
    :param inp: int, linear model input dimensio
    :param out: int, linear model output dimension
    :param dropout: float dropout probability for linear layer
    :return: tensor
    """
    return nn.Sequential(
        nn.Linear(inp, out),
        nn.LeakyReLU(),
        nn.Dropout(dropout)
    )


def set_method(method):
    if method == 'regression':
        return None, F.mse_loss
    if method == 'binary':
        return torch.sigmoid, F.binary_cross_entropy
    if method == 'multiclass':
        return F.softmax, F.cross_entropy

def save_model(model, path):
    torch.save(model.state_dict(), path)


# 参数model是事先定义好的网络模型
def load_model(model, path):
    model.load_state_dict(torch.load(path))


def to_device(gpu_id):
    """
    user gpu or cpu
    """
    return torch.device("cuda:"+str(gpu_id) if torch.cuda.is_available() else "cpu")