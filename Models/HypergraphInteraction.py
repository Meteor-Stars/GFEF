import torch
import torch.nn as nn
from .GFEF_Layers import HILayer

import numpy as np


def generate_list_numpy(k, b):
    c = np.arange(0, k + 1)
    return np.where(c > 0, b * (c ), 0)

def generate_list_torch(k, b):
    c = torch.arange(0, k + 1)
    return torch.where(c > 0, b * (c ), 0)



# v1: X -> XW -> AXW -> norm
class HypergraphInteraction(nn.Module):

    def __init__(self, args, in_channels, out_channels, heads=4, dropout=0., negative_slope=0.2):
        super().__init__()

        self.W = nn.Linear(in_channels, args.d_model_other, bias=False)
        self.heads = heads
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.dropout = dropout
        self.args = args

        self.layers = nn.ModuleList([HILayer(args.d_model_other,args=args) for i in range(self.args.e_layers)])


    def __repr__(self):
        return '{}({}, {}, heads={})'.format(self.__class__.__name__,
                                             self.in_channels,
                                             self.out_channels, self.heads)

    def forward(self, multiFeats):

        multiFeats = self.W(multiFeats)

        for i, mod in enumerate(self.layers):
            HypermultiFeats = mod(multiFeats)

        return HypermultiFeats



