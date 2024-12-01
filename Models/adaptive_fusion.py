import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
import math
import numpy as np

class Attention(nn.Module):
    def __init__(self, in_c, zin_c):
        super().__init__()
        self.in_c = in_c
        self.zin_c = zin_c

        self.Q = nn.Conv1d(in_channels=in_c, out_channels=in_c, kernel_size=1)
        self.K = nn.Sequential(
            nn.Conv1d(in_channels=in_c, out_channels=in_c, kernel_size=1),
            nn.BatchNorm1d(in_c)
        )
        # self.V = nn.Conv1d(in_channels=zin_c, out_channels=zin_c, kernel_size=1)
        self.W = nn.Conv1d(in_channels=zin_c, out_channels=zin_c, kernel_size=1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x, y, z):
        '''x: CNN feature: b,1,d
           y: Dist feature: b,c,d
           z: CNN or Dist feature depand on operation
        '''
        ## expand dimention
        B, C, dim = y.size()

        ## calc weight(or similarity)
        query = self.Q(x).permute(0, 2, 1).expand(B, dim, C)  # B, D, C
        key = self.K(y)  # B, C, D
        energy = torch.matmul(query, key)  # B, D, D
        attention = self.softmax(energy)

        # use V or not
        # value = self.V(z)
        value = z  # B, 1/C, D

        # permute是为了让value与列相乘，列和为1, here, out can be the OUTPUT.
        out = torch.matmul(value, attention.permute(0, 2, 1))  # B, 1/C, D

        # op use W or not
        out = self.W(out)

        # residual connection use or not
        out = out + value
        return out

class FeatFusion(nn.Module):
    def __init__(self, in_c, zin_c):
        super().__init__()
        self.F1 = Attention(in_c, zin_c)
        self.F2 = Attention(in_c, in_c)
        self.F3 = Attention(in_c, zin_c)

    def forward(self, x, y):
        ''' output shape is same as x
            x: B, 1, D
            y: B, C, D
            output: B, 1, D
        '''
        # x, y are used to calculate weight, z(aka x) is weighted output
        _x = self.F1(x, y, x)
        _y = self.F2(_x, y, y)
        out = self.F3(_x, _y, _x)
        return out
