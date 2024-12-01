
import torch.nn as nn, torch.nn.functional as F

import math

import torch
import numpy as np
import torch.nn.functional as f


def glorot(tensor):
    if tensor is not None:
        stdv = math.sqrt(6.0 / (tensor.size(-2) + tensor.size(-1)))
        tensor.data.uniform_(-stdv, stdv)

def normalize_l2(X):
    """Row-normalize  matrix"""
    rownorm = X.detach().norm(dim=1, keepdim=True)
    scale = rownorm.pow(-1)
    scale[torch.isinf(scale)] = 0.
    X = X * scale
    return X

def sample_gumbel(shape, eps=1e-20,device=None):
    U = torch.rand(shape).to(device)
    return -torch.autograd.Variable(torch.log(-torch.log(U + eps) + eps))

def gumbel_softmax_sample(logits, temperature, eps=1e-10,device=None):
    sample = sample_gumbel(logits.size(), eps=eps,device=device)
    y = logits + sample
    return F.softmax(y / temperature, dim=-1)

def gumbel_softmax(logits, temperature, hard=False, eps=1e-10,device=None):
  """Sample from the Gumbel-Softmax distribution and optionally discretize.
  Args:
    logits: [batch_size, n_class] unnormalized log-probs
    temperature: non-negative scalar
    hard: if True, take argmax, but differentiate w.r.t. soft sample y
  Returns:
    [batch_size, n_class] sample from the Gumbel-Softmax distribution.
    If hard=True, then the returned sample will be one-hot, otherwise it will
    be a probabilitiy distribution that sums to 1 across classes
  """
  y_soft = gumbel_softmax_sample(logits, temperature=temperature, eps=eps,device=device)
  if hard:
      shape = logits.size()
      _, k = y_soft.data.max(-1)
      y_hard = torch.zeros(*shape).to(device)
      y_hard = y_hard.zero_().scatter_(-1, k.view(shape[:-1] + (1,)), 1.0)
      y = torch.autograd.Variable(y_hard - y_soft.data) + y_soft
  else:
      y = y_soft
  return y


class ConnectionMatrixLearning(nn.Module):
    def __init__(self, args,fcdim=65248,num_nodes=48,k_n=36):

        super().__init__()
        self.args=args

        self.num_nodes=num_nodes

        self.k_n=k_n
        self.fc_1=nn.Linear(self.args.d_model_other,2048)
        def encode_onehot(labels):
            classes = set(labels)
            classes_dict = {c: np.identity(len(classes))[i, :] for i, c in
                            enumerate(classes)}
            labels_onehot = np.array(list(map(classes_dict.get, labels)),
                                     dtype=np.int32)
            return labels_onehot
        # Generate off-diagonal interaction graph
        off_diag = np.ones([self.num_nodes, self.num_nodes])#207*207的graph
        rel_rec = np.array(encode_onehot(np.where(off_diag)[0]), dtype=np.float32)
        rel_send = np.array(encode_onehot(np.where(off_diag)[1]), dtype=np.float32)
        self.rel_rec = torch.FloatTensor(rel_rec).to(args.device)
        self.rel_send = torch.FloatTensor(rel_send).to(args.device)
        self.fc_out = nn.Linear(args.d_model_other*2, args.d_model_other)
        self.fc_cat = nn.Linear(args.d_model_other, 2)
        self.hidden_sizes = [128, 256, 128]
        self.kernel_sizes = [9, 5, 3]
        self._build_model(1, self.hidden_sizes, self.kernel_sizes)

    def _build_model(self, input_size, hidden_sizes, kernel_sizes):

        self.conv1 = nn.Conv1d(in_channels=input_size,
                               out_channels=hidden_sizes[0],
                               kernel_size=kernel_sizes[0])

        self.conv2 = nn.Conv1d(in_channels=hidden_sizes[0],
                               out_channels=hidden_sizes[1],
                               kernel_size=kernel_sizes[1])

        self.conv3 = nn.Conv1d(in_channels=hidden_sizes[1],
                               out_channels=hidden_sizes[2],
                               kernel_size=kernel_sizes[2])

        self.norm1 = nn.BatchNorm1d(num_features=hidden_sizes[0])
        self.norm2 = nn.BatchNorm1d(num_features=hidden_sizes[1])
        self.norm3 = nn.BatchNorm1d(num_features=hidden_sizes[2])

    def get_htensor(self, x):
        h = x
        h = f.pad(h, (int(self.kernel_sizes[0] / 2), int(self.kernel_sizes[0] / 2)), "constant", 0)
        h = f.relu(self.norm1(self.conv1(h)))
        h = f.pad(h, (int(self.kernel_sizes[1] / 2), int(self.kernel_sizes[1] / 2)), "constant", 0)
        h = f.relu(self.norm2(self.conv2(h)))
        h = f.pad(h, (int(self.kernel_sizes[2] / 2), int(self.kernel_sizes[2] / 2)), "constant", 0)
        h = f.relu(self.norm3(self.conv3(h)))
        return h

    def forward(self, x):
        if len(x.shape)!=3:
            x=x.unsqueeze(-2)
        #Extracting node features from node embeddings
        x=self.get_htensor(x)
        feat = F.max_pool1d(
            x.transpose(1, 2),
            kernel_size=128,
        ).transpose(1, 2).squeeze(1)

        receivers = torch.matmul(self.rel_rec, feat)
        senders = torch.matmul(self.rel_send, feat)
        x = torch.cat([senders, receivers], dim=1)
        x = torch.relu(self.fc_out(x))
        x = self.fc_cat(x)

        connection_matrix = gumbel_softmax(x, temperature=0.5, hard=True,device=self.args.device) #边连接预测

        connection_matrix = connection_matrix[:, 0].clone().reshape(self.num_nodes, -1)

        return connection_matrix,feat



