# import random
# import time
#
import time

import torch
import torch.nn as nn, torch.nn.functional as F
from .MDTSC_MTS_Layers import *
#
#
# import math
# import numpy as np
#
# from TransformerTools.layer_utils import *
# import torch, numpy as np, scipy.sparse as sp
# import torch_sparse
#
# from torch_scatter import scatter
# from torch_geometric.utils import softmax
# from sklearn.preprocessing import normalize, StandardScaler
# import os
# import torch
import numpy as np
from cytoolz import curry
# import multiprocessing as mp
from TransformerTools.TransformerEncoder import TSTEncoder
from TransformerTools.VetexEncoder_AirData import VetexEncoder

# from TransformerTools.VetexEncoder_AirData_old0328 import VetexEncoder

# from TransformerTools.VetexEncoder_0314 import VetexEncoder
# from TransformerTools.VetexEncoder_0316 import VetexEncoder
# NOTE: can not tell which implementation is better statistically

def generate_list_numpy(k, b):
    c = np.arange(0, k + 1)
    return np.where(c > 0, b * (c ), 0)

def generate_list_torch(k, b):
    c = torch.arange(0, k + 1)
    return torch.where(c > 0, b * (c ), 0)



# v1: X -> XW -> AXW -> norm
class HyperFeatInteract(nn.Module):

    def __init__(self, args, in_channels, out_channels, heads=4, dropout=0., negative_slope=0.2):
        super().__init__()
        # print(out_channels)
        # time.sleep(500)
        self.W = nn.Linear(in_channels, out_channels, bias=False)
        # self.W2 = nn.Linear(in_channels, heads * out_channels, bias=False)
        self.heads = heads
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.dropout = dropout
        self.args = args



        # self.VetexEncoder=VetexEncoder(None, args.d_model_former, self.args.n_heads, d_k=None, d_ff=self.args.d_ff,
        #                               attn_dropout=0, dropout=self.args.dropout,
        #                               n_layers=self.args.e_layers, args=args)
        self.layers = nn.ModuleList([MDILayer(out_channels,heads,args.d_ff,args=args) for i in range(self.args.e_layers)])


    def __repr__(self):
        return '{}({}, {}, heads={})'.format(self.__class__.__name__,
                                             self.in_channels,
                                             self.out_channels, self.heads)

    def forward(self, multiFeats):

        # time.sleep(500)
        # print(multiFeats.shape,self.in_channels,self.out_channels)
        # time.sleep(500)

        # multiFeats = self.W(multiFeats)

        # Xe,D_loss=self.VetexEncoder([X,X,X],adj=adj,vertex=vertex,edges=edges)
        HypermultiFeats=multiFeats
        for i, mod in enumerate(self.layers):
            HypermultiFeats, D_loss = mod(HypermultiFeats)

        # Xe=output[-1]
        # Xe=torch.reshape(Xe,[bs,self.args.patch_num,self.args.d_model_former])#+X
        return HypermultiFeats,D_loss



