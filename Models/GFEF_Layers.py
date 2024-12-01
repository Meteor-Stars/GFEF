
from torch import Tensor
import torch.nn.functional as F
from TransformerTools.Transformer_layers import *
from .ConnectionMatrixLearning import ConnectionMatrixLearning
import torch.nn as nn
import torch, numpy as np, scipy.sparse as sp
import torch_sparse
from torch_scatter import scatter

class Transform(nn.Module):
    def __init__(self, dim_in, k):
        """
        :param dim_in: input feature dimension
        :param k: k neighbors
        """
        super().__init__()

        self.convKK = nn.Conv1d(k, k * k, dim_in, groups=k)
        self.activation = nn.Softmax(dim=-1)
        self.dp = nn.Dropout()

    def forward(self, region_feats):
        """
        :param region_feats: (N, k, d)
        :return: (N, k, d)
        """
        N, k, _ = region_feats.size()  # (N, k, d)
        conved = self.convKK(region_feats)  # (N, k*k, 1)
        multiplier = conved.view(N, k, k)  # (N, k, k)
        multiplier = self.activation(multiplier)  # softmax along last dimension
        transformed_feats = torch.matmul(multiplier, region_feats)  # (N, k, d)
        return transformed_feats
class HyperGraphConv(nn.Module):
    """
    A HyperGraph Convolution layer
    Transform (N, k, d) feature to (N, d) feature by transform matrix and 1-D convolution
    """
    def __init__(self, dim_in, k):
        """
        :param dim_in: input feature dimension
        :param k: k neighbors
        """
        super().__init__()

        self.trans = Transform(dim_in, k)                   # (N, k, d) -> (N, k, d)
        self.convK1 = nn.Conv1d(k, 1, 1)                    # (N, k, d) -> (N, 1, d)

    def forward(self, region_feats):
        """
        :param region_feats: (N, k, d)
        :return: (N, d)
        """
        transformed_feats = self.trans(region_feats)
        pooled_feats = self.convK1(transformed_feats)             # (N, 1, d)
        pooled_feats = pooled_feats.squeeze(1)
        return pooled_feats

class HILayer(nn.Module):
    def __init__(self,  d_model,args=None):
        super().__init__()
        self.args=args
        self.hyperInteract = HyperInteraction(d_model, args=args)

    def forward(self,multiFeats) -> Tensor:

        HypermultiFeats = self.hyperInteract(multiFeats)


        return HypermultiFeats

def cos_dis(X):
    """
    cosine distance
    :param X: (N, d)
    :return: (N, N)
    """
    X = nn.functional.normalize(X)
    XT = X.transpose(0, 1)
    return torch.matmul(X, XT)
class HyperInteraction(nn.Module):
    def __init__(self, d_model,args=None):

        super().__init__()

        self.args=args
        self.W_V = nn.Linear(d_model, d_model)
        self.HyperConv2 = HyperGraphConv(self.args.d_model_other, self.args.kn)
        self.HyperConv1 = HyperGraphConv(self.args.d_model_other, self.args.kn)

        self.Hypergraph_Attention =self.args.Hypergraph_Attention 

        self.args.n_heads = 1
        self.sftp=nn.Softmax(dim=1)
        self.node_ids = torch.arange(self.args.patch_num).to(self.args.device)


        #initialize learnable node embeddings
        self.emb1 = nn.Embedding(48, self.args.d_model_other*self.args.n_heads)
        activation='gelu'
        d_ff=self.args.d_model_other//2
        self.lin1 = nn.Sequential(nn.Linear(self.args.d_model_other, d_ff),
                                get_activation_fn(activation),
                                nn.Linear(d_ff, self.args.d_model_other))
        self.Dynamic_Hyperedges=self.args.Dynamic_Hyperedges

        self.emb_e_1 = nn.Embedding(48, self.args.d_model_other*self.args.n_heads)
        self.lin_e_1 = nn.Sequential(nn.Linear(self.args.d_model_other, d_ff),
                                  get_activation_fn(activation),
                                  nn.Linear(d_ff, self.args.d_model_other))
        self.ConnectionMatrixLearning = ConnectionMatrixLearning(self.args, num_nodes=self.args.patch_num,
                                k_n=self.args.kn, fcdim=32544) #1760 32480

        self.ConnectionMatrixLearning2 = ConnectionMatrixLearning(self.args, num_nodes=self.args.patch_num,
                                k_n=self.args.kn, fcdim=32544)  # 1760 32480
        self.W_K=nn.Linear(self.args.d_model_other, self.args.d_model_other)
        self.W_K2 = nn.Linear(self.args.d_model_other, self.args.d_model_other)
        self.Self_Attention=self.args.Self_Attention
        self.Key_Embedding=self.args.Key_Embedding
        self.norm_hyperedges = nn.LayerNorm(d_model)
        self.norm_nodes = nn.LayerNorm(d_model)

    def ConstructHypergraph(self, adj,feats=None):

        N, M = self.args.patch_num, self.args.patch_num
        indptr, indices, data = [0], [], []
        for ind in range(adj.shape[0]):
            max_sim, idxs = torch.sort(adj[ind, :], descending=True)
            neig_id=idxs[:self.args.kn].detach().cpu().numpy().tolist()
            list_tag=isinstance(neig_id,list)
            if not list_tag:
                neig_id=[neig_id]
            else:
                pass
            indices += neig_id
            data += [1] * len(neig_id)
            indptr.append(len(indices))
        H = sp.csc_matrix((data, indices, indptr), shape=(N, M), dtype=int).tocsr()  # V x E
        (row, col), value = torch_sparse.from_scipy(H)
        nodes, hyperedges_indices = row.to(self.args.device), col.to(self.args.device)
        return nodes, hyperedges_indices


    def _calculate_random_walk_matrix(self, adj_mx):
        adj_mx = adj_mx + torch.eye(int(adj_mx.shape[0])).to(self.args.device)
        d = torch.sum(adj_mx, 1)
        d_inv = 1. / d
        d_inv = torch.where(torch.isinf(d_inv), torch.zeros(d_inv.shape).to(self.args.device), d_inv)
        d_mat_inv = torch.diag(d_inv)
        random_walk_mx = torch.mm(d_mat_inv, adj_mx)
        return random_walk_mx
    def _get_knearest(self,feats):
        if len(feats.shape)==2:
            pass
        else:
            feats = torch.mean(feats.transpose(1, 0), dim=1)
        dis = cos_dis(feats)
        _, idx = torch.topk(dis, self.args.kn, dim=1)

        return idx

    def forward(self, multiFeats):

        bs=multiFeats.shape[0]
        v_s = self.W_V(multiFeats)      # v_s    : [bs x n_heads x q_len x d_v]
        connection_matrix=None

        if not self.args.RWHC:
            """
            KNN-based hypergraphs and propagate nodes information to hyperedges through a convolutional module
            We implement by refering to https://github.com/iMoonLab/DHGNN
            """
            idxs=self._get_knearest(v_s)
            Xve=v_s[:,idxs,:]
            Xve = torch.reshape(Xve, [Xve.shape[0] * self.args.patch_num, -1, self.args.d_model_other])
            Xve = self.HyperConv1(Xve)
            Xve = torch.reshape(Xve, [bs, self.args.patch_num, self.args.d_model_other])
            Xve = self.norm_hyperedges(Xve)

        else:
            nodevec1 = self.emb1(self.node_ids)

            nodevec1 = nodevec1.view(self.args.patch_num, self.args.n_heads, -1)

            nodevec1 = self.lin1(nodevec1)

            #learning correlations among cross-type nodes
            connection_matrix_or, feat_nodes = self.ConnectionMatrixLearning(nodevec1)

            for _ in range(1):
                connection_matrix = self._calculate_random_walk_matrix(connection_matrix_or).t()
            nodes, hyperedges = self.ConstructHypergraph(connection_matrix)

            if self.Hypergraph_Attention :
                q = v_s
                if self.Key_Embedding:
                    k=feat_nodes.unsqueeze(0)
                else:
                    k= self.W_K(v_s)

                attn_scores = torch.matmul(q, k.transpose(1, 2))

                if self.Self_Attention:
                    attn_weights = F.softmax(attn_scores, dim=-1)
                    v_s = torch.matmul(attn_weights, v_s)
                    Xve = v_s[:, nodes, :]  # [nnz, C]
                else:
                    attn_scores = torch.sum(attn_scores, dim=-2)

                    attn_weights = F.softmax(attn_scores,dim=-1)

                    Xve = v_s[:, nodes, :]  # Extract the node embeddings in the hyperedges.

                    attn_weights = attn_weights[:, nodes].unsqueeze(-1)
                    Xve = Xve * attn_weights
            else:
                Xve = v_s[:, nodes, :]

            Xve = scatter(Xve, hyperedges, dim=1, reduce='mean') #Update hyperedge information using nodes

            Xve = self.norm_hyperedges(Xve)

            if Xve.shape[1]!=self.args.patch_num:
                padding_size = self.args.patch_num - Xve.shape[1]
                Xve = torch.nn.functional.pad(Xve, (0, 0, 0, padding_size),
                                                      mode='constant', value=0)

        if not self.args.RWHC:
            """
            KNN-based hypergraphs and propagate hyperedges information to ndoes through a convolutional module
            We implement by refering to https://github.com/iMoonLab/DHGNN
            """
            idxs = self._get_knearest(Xve)
            Xev = Xve[:, idxs, :]
            Xev = torch.reshape(Xev, [Xev.shape[0] * self.args.patch_num, -1, self.args.d_model_other])
            output = self.HyperConv2(Xev)
            output = torch.reshape(output, [bs, self.args.patch_num, self.args.d_model_other])
        else:
            nodevec_e_1 = self.emb_e_1(self.node_ids)
            nodevec_e_1 = nodevec_e_1.view(self.args.patch_num, self.args.n_heads, -1)
            nodevec_e_1 = self.lin_e_1(nodevec_e_1)
            connection_matrix2_or, feat_nodes2 = self.ConnectionMatrixLearning2(nodevec_e_1)
            for _ in range(1):
                connection_matrix2 = self._calculate_random_walk_matrix(connection_matrix2_or).t()
            if self.Dynamic_Hyperedges:
                nodes, hyperedges= self.ConstructHypergraph(connection_matrix2, feats=None)
            if self.Hypergraph_Attention :
                q = Xve
                if self.Key_Embedding:

                    k= feat_nodes2.unsqueeze(0)
                else:
                    k= self.W_K2(Xve)

                attn_scores = torch.matmul(q, k.transpose(1, 2))
                if self.Self_Attention:
                    # print('ok')
                    attn_weights = F.softmax(attn_scores, dim=-1)
                    Xve = torch.matmul(attn_weights, Xve)
                    Xev = Xve[:, hyperedges, :]  # [nnz, C]

                else:
                    attn_scores = torch.sum(attn_scores, dim=-2)
                    attn_weights = F.softmax(attn_scores, dim=-1)
                    Xev = Xve[:, hyperedges, :]  # Extract the hyperedge embeddings.
                    attn_weights = attn_weights[:, hyperedges].unsqueeze(-1)
                    Xev = Xev * attn_weights

            else:

                Xev = Xve[:, hyperedges, :]
            output=scatter(Xev, nodes, dim=1, reduce='mean') #Update node information using hyperedges

            if output.shape[1]!=self.args.patch_num:
                padding_size = self.args.patch_num - output.shape[1]
                output = torch.nn.functional.pad(output, (0, 0, 0, padding_size),
                                                      mode='constant', value=0)
        output =output+v_s


        output = self.norm_nodes(output)


        return output
