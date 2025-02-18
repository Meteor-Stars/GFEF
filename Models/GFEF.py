import time

import numpy as np
import torch.nn as nn
import torch

from .FeatExtractor.OmniScaleCNN import OmniScaleCNN
from .FeatExtractor.ImageEncoder import ImageEncoder
from .FeatExtractor.InceptionNet import InceptionNet
from .FeatExtractor.FCNet_ResNet import FCN, ResNet
from .FeatExtractor.FormerTime import FormerTime

from TransformerTools.TransformerEncoder import TransformerEncoder

from Models.HypergraphInteraction import HypergraphInteraction
from TransformerTools.Transformer_layers import positional_encoding
from Models.adaptive_fusion import FeatFusion
import torch.nn.functional as F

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

class NodesConstruction(nn.Module):
    """Patchify time series."""

    def __init__(self, patch_size, in_channel, embed_dim, norm_layer):
        super().__init__()
        self.output_channel = embed_dim
        self.len_patch = patch_size

        self.input_channel = in_channel
        self.output_channel = embed_dim

        self.input_embedding = nn.Conv2d(
                                        in_channel,
                                        embed_dim,
                                        kernel_size=(self.len_patch, 1),
                                        stride=(self.len_patch, 1))
        self.norm_layer = norm_layer if norm_layer is not None else nn.Identity()

    def forward(self, long_term_history):
        """
        Args:
            long_term_history (torch.Tensor): Very long-term historical MTS with shape [B, N, 1, P * L],
                                                which is used in the TSFormer.
                                                P is the number of segments (patches).

        Returns:
            torch.Tensor: patchified time series with shape [B, N, d, P]
        """

        batch_size, num_nodes, num_feat, len_time_series = long_term_history.shape #torch.Size([8, 207, 1, 2016])
        long_term_history = long_term_history.unsqueeze(-1) # B, N, C, L, 1
        # B*N,  C, L, 1
        long_term_history = long_term_history.reshape(batch_size*num_nodes, num_feat, len_time_series, 1)

        # B*N,  d, L/P, 1
        output = self.input_embedding(long_term_history)

        # norm
        output = self.norm_layer(output)
        # reshape
        output = output.squeeze(-1).view(batch_size, num_nodes, self.output_channel, -1)    # B, N, d, P


        assert output.shape[-1] == len_time_series / self.len_patch
        return output

def list_to_dict(lst):
    return {index: value for index, value in enumerate(lst)}

class GFEF(nn.Module):
    def __init__(self, args=None):
        """
        Global Feature Enhancing and Fusion (GFEF) Framework for Strain
        Gauge Status Recognition (Time Series Classification)
        """

        super(GFEF, self).__init__()

        self.args=args

        self.expertFeat_enc=nn.Linear(args.expert_in_dim,args.d_model_expert)

        self.LocalFeatureExtractor=OmniScaleCNN(c_in=self.args.var_num,seq_len=self.args.sequence_length,args=args)
        self.fuse_cnn = InceptionNet(input_channle_size=self.args.patch_num, nb_classes=args.num_class, args=args, depth=1)
        self.mlp_fuse= nn.Sequential(nn.Linear(args.d_model_other, args.d_model_other//2),
                                     nn.Linear(args.d_model_other//2, args.d_model_other))
        self.image_feat_enc = ImageEncoder(args=args)

        self.flat=torch.nn.Flatten(1)

        self.classifier = nn.Linear(args.patch_num * args.d_model_other, args.num_class)

        self.transformer_fusion=args.transformer_fusion

        self.encoder = TransformerEncoder(None, args.d_model_other, self.args.n_heads, d_k=None,  d_ff=self.args.d_ff, attn_dropout=0, dropout=self.args.dropout,
                                   n_layers=self.args.e_layers)

        patch_size=8
        self.embed_ts_nodes=NodesConstruction(patch_size=patch_size,in_channel=1,embed_dim=args.d_model_other,norm_layer=None)
        self.embed_expert_nodes = NodesConstruction(patch_size=patch_size, in_channel=1, embed_dim=args.d_model_other, norm_layer=None)
        self.embed_img_nodes = NodesConstruction(patch_size=patch_size, in_channel=1, embed_dim=args.d_model_other, norm_layer=None)

        if args.patch_num==16:
            self.args.kn =6 # for random-walk based hypergraphs construction
        else:
            self.args.kn = 12

        self.hypergraph_interaction=HypergraphInteraction(in_channels=args.d_model_other,out_channels=32,heads=4,args=self.args)

        pe = 'zeros'
        learn_pe = True
        self.W_pos = positional_encoding(pe, learn_pe,args.patch_num, args.d_model_other)


        self.wide_model=nn.Linear(args.expert_in_dim, self.args.num_class)
        self.classifier_image=nn.Linear(self.args.d_model_other*16,self.args.num_class)
        self.classifier_ts=nn.Linear(self.args.d_model_other*16,self.args.num_class)
        self.classifier_expert = nn.Linear(self.args.d_model_other*16, self.args.num_class)

        if self.args.CNN_Fusion:
            self.cnn_class=nn.Linear(self.args.d_model_other,self.args.num_class)


        self.ts_mask_f = nn.Linear(32, 2)

        if self.args.patch_num==32:
            self.adaptive_fuse_1 = FeatFusion(args.patch_num // 2, args.patch_num // 2)
            self.adaptive_fuse_class = nn.Linear((args.patch_num // 2) * self.args.d_model_other, self.args.num_class)
        elif self.args.patch_num==48:
            self.adaptive_fuse_1=FeatFusion(args.patch_num//3, args.patch_num//3)
            self.adaptive_fuse_2 = FeatFusion(args.patch_num//3, args.patch_num//3)
            self.adaptive_fuse_class=nn.Linear((args.patch_num//3)*self.args.d_model_other,self.args.num_class)
    def measure_distribution_variance(self,data_source,classifier_branch,noise_level=[1,2,3]):
        logit_noise_all=[]
        for noise_ in noise_level:
            X_noise_image = data_source.clone() * (torch.randn_like(data_source) + 1) * noise_
            logit_noise=classifier_branch(self.flat(X_noise_image))
            logit_noise_all.append(logit_noise.unsqueeze(-1))
        variance=torch.var(torch.cat(logit_noise_all,dim=-1),dim=-1)
        variance_relative = torch.max(variance, dim=1)[0] - torch.min(variance, dim=1)[0]
        return torch.log(variance_relative).unsqueeze(-1)
    def forward(self, x):
        original_time_series, global_features_expertise, global_profile_feature_image=x[0],x[1],x[2]
        encoded_expert_feature=None

        if global_features_expertise!=None:
            encoded_expert_feature = self.expertFeat_enc(global_features_expertise)
        encoded_image_profile_feature = self.image_feat_enc(global_profile_feature_image)

        if len(original_time_series.shape)!=3:
            original_time_series=original_time_series.unsqueeze(1)

        TimeLocalFeatures = self.LocalFeatureExtractor(original_time_series.float())
        logit_expert_normal = None
        logit_image_normal=None
        logit_ts_normal=None
        embed_patch_ts=self.embed_ts_nodes(TimeLocalFeatures.unsqueeze(1).unsqueeze(1)).squeeze(1).transpose(1,2)
        if global_features_expertise != None:
            embed_patch_expert=self.embed_expert_nodes(encoded_expert_feature.unsqueeze(1).unsqueeze(1)).squeeze(1).transpose(1,2)
        embed_patch_img = self.embed_img_nodes(encoded_image_profile_feature.unsqueeze(1).unsqueeze(1)).squeeze(1).transpose(1,2)


        if self.args.NormalOSCNN:

            return self.classifier_ts(self.flat(embed_patch_ts)),None


        if self.args.fature_quality:
            ts_mask = self.ts_mask_f(torch.cat([embed_patch_ts, embed_patch_img], dim=1).transpose(1, 2))
            ts_masks = gumbel_softmax(ts_mask, temperature=0.5, hard=True, device=self.args.device)[:, :,1].unsqueeze(1)
            embed_patch_ts = embed_patch_ts * ts_masks

        if self.args.data_source_quality:
            logit_image_normal=self.classifier_image(self.flat(embed_patch_img) )
            logit_ts_normal = self.classifier_ts(self.flat(embed_patch_ts) )
            variance_relative_img=self.measure_distribution_variance(embed_patch_img,self.classifier_image)
            variance_relative_ts=self.measure_distribution_variance(embed_patch_ts,self.classifier_ts)
            variance_all_data=torch.cat([variance_relative_img,variance_relative_ts],dim=-1)
            datasource_quality=torch.softmax(variance_all_data,dim=-1)
            embed_patch_img = embed_patch_img * (1-datasource_quality[:, 0].unsqueeze(1).unsqueeze(1))

        if self.args.img_only:
            input_all=embed_patch_img
        elif self.args.expert_only:
            input_all=embed_patch_expert
        elif self.args.ts_only:
            input_all=embed_patch_ts
        elif self.args.ts_img:
            input_all=torch.cat([embed_patch_ts,embed_patch_img], dim=1)
        elif self.args.ts_expert:
            input_all=torch.cat([embed_patch_ts,embed_patch_expert], dim=1)
        elif self.args.ts_img_expert:
            input_all=torch.cat([embed_patch_ts,embed_patch_expert,embed_patch_img], dim=1)

        if self.transformer_fusion:
            input_all = input_all + self.W_pos
            HypermultiFeats = self.encoder(input_all)
            HypermultiFeats=self.flat(HypermultiFeats)
            logit=self.classifier(HypermultiFeats)
            return logit,None
        elif self.args.hyperGraphFusion:
            HypermultiFeats=self.hypergraph_interaction(input_all)#+cross_att_out[-1]
            HypermultiFeats=self.flat(HypermultiFeats)
            logit=self.classifier(HypermultiFeats)
            return logit,[logit_image_normal,logit_ts_normal,logit_expert_normal]
        elif self.args.WideDeep_Fusion:
            logit_ts_local_feature=self.classifier_ts(self.flat(embed_patch_ts))
            logit_image_profile_feature = self.classifier_image(self.flat(embed_patch_img))
            if global_features_expertise != None:
                logit_expert_global_feature=self.classifier_expert(self.flat(embed_patch_expert))
                res=logit_ts_local_feature.add_(logit_expert_global_feature)
                res=res.add_(logit_image_profile_feature)
                return res,None
            else:
                return logit_ts_local_feature.add_(logit_image_profile_feature), None

        elif self.args.CNN_Fusion:
            HypermultiFeats=self.fuse_cnn(input_all)
            return self.cnn_class(HypermultiFeats),None
        elif self.args.adaptiveFuse:

            if self.args.patch_num==32:
                fuse_ts_img=self.adaptive_fuse_1(embed_patch_ts,embed_patch_img)
                HypermultiFeats = self.flat(fuse_ts_img)

            elif self.args.patch_num==48:
                fuse_ts_expert=self.adaptive_fuse_1(embed_patch_ts,embed_patch_expert)
                fuse_ts_expert_img=self.adaptive_fuse_2(fuse_ts_expert,embed_patch_img)
                HypermultiFeats = self.flat(fuse_ts_expert_img)
            return self.adaptive_fuse_class(HypermultiFeats), None
        elif self.args.mlp_fusion:
            HypermultiFeats=self.mlp_fuse(input_all)
  
            HypermultiFeats=self.flat(HypermultiFeats)
            logit=self.classifier(HypermultiFeats)

            return logit,None
        




