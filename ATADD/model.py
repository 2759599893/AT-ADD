import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init
import os, sys
from pytorch_model_summary import summary
from typing import Union
from feature_extraction import *
import torchvision.models as models
import torchaudio
from dataclasses import dataclass
from exp.feature_extraction_exp import *
import numpy as np
import librosa
from scipy.fft import dct
from backbone.nes2net import Nested_Res2Net_TDNN
from backbone.rawaasist import CONV, Residual_block

class GraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, **kwargs):
        super().__init__()

        # attention map
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_weight = self._init_new_params(out_dim, 1)

        # project
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)

        # batch norm
        self.bn = nn.BatchNorm1d(out_dim)

        # dropout for inputs
        self.input_drop = nn.Dropout(p=0.2)

        # activate
        self.act = nn.SELU(inplace=True)

        # temperature
        self.temp = 1.
        if "temperature" in kwargs:
            self.temp = kwargs["temperature"]

    def forward(self, x):
        '''
        x   :(#bs, #node, #dim)
        '''
        # apply input dropout
        x = self.input_drop(x)

        # derive attention map
        att_map = self._derive_att_map(x)

        # projection
        x = self._project(x, att_map)

        # apply batch norm
        x = self._apply_BN(x)
        x = self.act(x)
        return x

    def _pairwise_mul_nodes(self, x):
        '''
        Calculates pairwise multiplication of nodes.
        - for attention map
        x           :(#bs, #node, #dim)
        out_shape   :(#bs, #node, #node, #dim)
        '''

        nb_nodes = x.size(1)
        x = x.unsqueeze(2).expand(-1, -1, nb_nodes, -1)
        x_mirror = x.transpose(1, 2)

        return x * x_mirror

    def _derive_att_map(self, x):
        '''
        x           :(#bs, #node, #dim)
        out_shape   :(#bs, #node, #node, 1)
        '''
        att_map = self._pairwise_mul_nodes(x)
        # size: (#bs, #node, #node, #dim_out)
        att_map = torch.tanh(self.att_proj(att_map))
        # size: (#bs, #node, #node, 1)
        att_map = torch.matmul(att_map, self.att_weight)

        # apply temperature
        att_map = att_map / self.temp

        att_map = F.softmax(att_map, dim=-2)

        return att_map

    def _project(self, x, att_map):
        x1 = self.proj_with_att(torch.matmul(att_map.squeeze(-1), x))
        x2 = self.proj_without_att(x)

        return x1 + x2

    def _apply_BN(self, x):
        org_size = x.size()
        x = x.view(-1, org_size[-1])
        x = self.bn(x)
        x = x.view(org_size)

        return x

    def _init_new_params(self, *size):
        out = nn.Parameter(torch.FloatTensor(*size))
        nn.init.xavier_normal_(out)
        return out


class HtrgGraphAttentionLayer(nn.Module):
    def __init__(self, in_dim, out_dim, **kwargs):
        super().__init__()

        self.proj_type1 = nn.Linear(in_dim, in_dim)
        self.proj_type2 = nn.Linear(in_dim, in_dim)

        # attention map
        self.att_proj = nn.Linear(in_dim, out_dim)
        self.att_projM = nn.Linear(in_dim, out_dim)

        self.att_weight11 = self._init_new_params(out_dim, 1)
        self.att_weight22 = self._init_new_params(out_dim, 1)
        self.att_weight12 = self._init_new_params(out_dim, 1)
        self.att_weightM = self._init_new_params(out_dim, 1)

        # project
        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)

        self.proj_with_attM = nn.Linear(in_dim, out_dim)
        self.proj_without_attM = nn.Linear(in_dim, out_dim)

        # batch norm
        self.bn = nn.BatchNorm1d(out_dim)

        # dropout for inputs
        self.input_drop = nn.Dropout(p=0.2)

        # activate
        self.act = nn.SELU(inplace=True)

        # temperature
        self.temp = 1.
        if "temperature" in kwargs:
            self.temp = kwargs["temperature"]

    def forward(self, x1, x2, master=None):
        '''
        x1  :(#bs, #node, #dim)
        x2  :(#bs, #node, #dim)
        '''
        # print('x1',x1.shape)
        # print('x2',x2.shape)
        num_type1 = x1.size(1)
        num_type2 = x2.size(1)
        # print('num_type1',num_type1)
        # print('num_type2',num_type2)
        x1 = self.proj_type1(x1)
        # print('proj_type1',x1.shape)
        x2 = self.proj_type2(x2)
        # print('proj_type2',x2.shape)
        x = torch.cat([x1, x2], dim=1)
        # print('Concat x1 and x2',x.shape)

        if master is None:
            master = torch.mean(x, dim=1, keepdim=True)
            # print('master',master.shape)
        # apply input dropout
        x = self.input_drop(x)

        # derive attention map
        att_map = self._derive_att_map(x, num_type1, num_type2)
        # print('master',master.shape)
        # directional edge for master node
        master = self._update_master(x, master)
        # print('master',master.shape)
        # projection
        x = self._project(x, att_map)
        # print('proj x',x.shape)
        # apply batch norm
        x = self._apply_BN(x)
        x = self.act(x)

        x1 = x.narrow(1, 0, num_type1)
        # print('x1',x1.shape)
        x2 = x.narrow(1, num_type1, num_type2)
        # print('x2',x2.shape)
        return x1, x2, master

    def _update_master(self, x, master):

        att_map = self._derive_att_map_master(x, master)
        master = self._project_master(x, master, att_map)

        return master

    def _pairwise_mul_nodes(self, x):
        '''
        Calculates pairwise multiplication of nodes.
        - for attention map
        x           :(#bs, #node, #dim)
        out_shape   :(#bs, #node, #node, #dim)
        '''

        nb_nodes = x.size(1)
        x = x.unsqueeze(2).expand(-1, -1, nb_nodes, -1)
        x_mirror = x.transpose(1, 2)

        return x * x_mirror

    def _derive_att_map_master(self, x, master):
        '''
        x           :(#bs, #node, #dim)
        out_shape   :(#bs, #node, #node, 1)
        '''
        att_map = x * master
        att_map = torch.tanh(self.att_projM(att_map))

        att_map = torch.matmul(att_map, self.att_weightM)

        # apply temperature
        att_map = att_map / self.temp

        att_map = F.softmax(att_map, dim=-2)

        return att_map

    def _derive_att_map(self, x, num_type1, num_type2):
        '''
        x           :(#bs, #node, #dim)
        out_shape   :(#bs, #node, #node, 1)
        '''
        att_map = self._pairwise_mul_nodes(x)
        # size: (#bs, #node, #node, #dim_out)
        att_map = torch.tanh(self.att_proj(att_map))
        # size: (#bs, #node, #node, 1)

        att_board = torch.zeros_like(att_map[:, :, :, 0]).unsqueeze(-1)

        att_board[:, :num_type1, :num_type1, :] = torch.matmul(
            att_map[:, :num_type1, :num_type1, :], self.att_weight11)
        att_board[:, num_type1:, num_type1:, :] = torch.matmul(
            att_map[:, num_type1:, num_type1:, :], self.att_weight22)
        att_board[:, :num_type1, num_type1:, :] = torch.matmul(
            att_map[:, :num_type1, num_type1:, :], self.att_weight12)
        att_board[:, num_type1:, :num_type1, :] = torch.matmul(
            att_map[:, num_type1:, :num_type1, :], self.att_weight12)

        att_map = att_board

        # apply temperature
        att_map = att_map / self.temp

        att_map = F.softmax(att_map, dim=-2)

        return att_map

    def _project(self, x, att_map):
        x1 = self.proj_with_att(torch.matmul(att_map.squeeze(-1), x))
        x2 = self.proj_without_att(x)

        return x1 + x2

    def _project_master(self, x, master, att_map):

        x1 = self.proj_with_attM(torch.matmul(
            att_map.squeeze(-1).unsqueeze(1), x))
        x2 = self.proj_without_attM(master)

        return x1 + x2

    def _apply_BN(self, x):
        org_size = x.size()
        x = x.view(-1, org_size[-1])
        x = self.bn(x)
        x = x.view(org_size)

        return x

    def _init_new_params(self, *size):
        out = nn.Parameter(torch.FloatTensor(*size))
        nn.init.xavier_normal_(out)
        return out


class GraphPool(nn.Module):
    def __init__(self, k: float, in_dim: int, p: Union[float, int]):
        super().__init__()
        self.k = k
        self.sigmoid = nn.Sigmoid()
        self.proj = nn.Linear(in_dim, 1)
        self.drop = nn.Dropout(p=p) if p > 0 else nn.Identity()
        self.in_dim = in_dim

    def forward(self, h):
        Z = self.drop(h)
        weights = self.proj(Z)
        scores = self.sigmoid(weights)
        new_h = self.top_k_graph(scores, h, self.k)

        return new_h

    def top_k_graph(self, scores, h, k):
        """
        args
        =====
        scores: attention-based weights (#bs, #node, 1)
        h: graph data (#bs, #node, #dim)
        k: ratio of remaining nodes, (float)
        returns
        =====
        h: graph pool applied data (#bs, #node', #dim)
        """
        _, n_nodes, n_feat = h.size()
        n_nodes = max(int(n_nodes * k), 1)
        _, idx = torch.topk(scores, n_nodes, dim=1)
        idx = idx.expand(-1, -1, n_feat)

        h = h * scores
        h = torch.gather(h, 1, idx)

        return h


class Residual_block(nn.Module):
    def __init__(self, nb_filts, first=False):
        super().__init__()
        self.first = first

        if not self.first:
            self.bn1 = nn.BatchNorm2d(num_features=nb_filts[0])
        self.conv1 = nn.Conv2d(in_channels=nb_filts[0],
                               out_channels=nb_filts[1],
                               kernel_size=(2, 3),
                               padding=(1, 1),
                               stride=1)
        self.selu = nn.SELU(inplace=True)

        self.bn2 = nn.BatchNorm2d(num_features=nb_filts[1])
        self.conv2 = nn.Conv2d(in_channels=nb_filts[1],
                               out_channels=nb_filts[1],
                               kernel_size=(2, 3),
                               padding=(0, 1),
                               stride=1)

        if nb_filts[0] != nb_filts[1]:
            self.downsample = True
            self.conv_downsample = nn.Conv2d(in_channels=nb_filts[0],
                                             out_channels=nb_filts[1],
                                             padding=(0, 1),
                                             kernel_size=(1, 3),
                                             stride=1)

        else:
            self.downsample = False

    def forward(self, x):
        identity = x
        if not self.first:
            out = self.bn1(x)
            out = self.selu(out)
        else:
            out = x

        # print('out',out.shape)
        out = self.conv1(x)

        # print('aft conv1 out',out.shape)
        out = self.bn2(out)
        out = self.selu(out)
        # print('out',out.shape)
        out = self.conv2(out)
        # print('conv2 out',out.shape)

        if self.downsample:
            identity = self.conv_downsample(identity)

        out += identity
        # out = self.mp(out)
        return out


class SSLAASIST(nn.Module):
    def __init__(self):
        super().__init__()

        # AASIST parameters
        filts = [128, [1, 32], [32, 32], [32, 64], [64, 64]]
        gat_dims = [64, 32]
        pool_ratios = [0.5, 0.5, 0.5, 0.5]
        temperatures = [2.0, 2.0, 100.0, 100.0]

        ####
        # create network wav2vec 2.0
        ####

        self.first_bn = nn.BatchNorm2d(num_features=1)
        self.first_bn1 = nn.BatchNorm2d(num_features=64)
        self.drop = nn.Dropout(0.5, inplace=True)
        self.drop_way = nn.Dropout(0.2, inplace=True)
        self.selu = nn.SELU(inplace=True)

        # RawNet2 encoder
        self.encoder = nn.Sequential(
            nn.Sequential(Residual_block(nb_filts=filts[1], first=True)),
            nn.Sequential(Residual_block(nb_filts=filts[2])),
            nn.Sequential(Residual_block(nb_filts=filts[3])),
            nn.Sequential(Residual_block(nb_filts=filts[4])),
            nn.Sequential(Residual_block(nb_filts=filts[4])),
            nn.Sequential(Residual_block(nb_filts=filts[4])))
        self.LL = nn.Linear(1024, 128)
        
        self.attention = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=(1, 1)),
            nn.SELU(inplace=True),
            nn.BatchNorm2d(128),
            nn.Conv2d(128, 64, kernel_size=(1, 1)),

        )
        # position encoding
        self.pos_S = nn.Parameter(torch.randn(1, 42, filts[-1][-1]))

        self.master1 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))
        self.master2 = nn.Parameter(torch.randn(1, 1, gat_dims[0]))

        # Graph module
        self.GAT_layer_S = GraphAttentionLayer(filts[-1][-1],
                                               gat_dims[0],
                                               temperature=temperatures[0])
        self.GAT_layer_T = GraphAttentionLayer(filts[-1][-1],
                                               gat_dims[0],
                                               temperature=temperatures[1])
        # HS-GAL layer
        self.HtrgGAT_layer_ST11 = HtrgGraphAttentionLayer(
            gat_dims[0], gat_dims[1], temperature=temperatures[2])
        self.HtrgGAT_layer_ST12 = HtrgGraphAttentionLayer(
            gat_dims[1], gat_dims[1], temperature=temperatures[2])
        self.HtrgGAT_layer_ST21 = HtrgGraphAttentionLayer(
            gat_dims[0], gat_dims[1], temperature=temperatures[2])
        self.HtrgGAT_layer_ST22 = HtrgGraphAttentionLayer(
            gat_dims[1], gat_dims[1], temperature=temperatures[2])

        # Graph pooling layers
        self.pool_S = GraphPool(pool_ratios[0], gat_dims[0], 0.3)
        self.pool_T = GraphPool(pool_ratios[1], gat_dims[0], 0.3)
        self.pool_hS1 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hT1 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)

        self.pool_hS2 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)
        self.pool_hT2 = GraphPool(pool_ratios[2], gat_dims[1], 0.3)

        self.out_layer = nn.Linear(5 * gat_dims[1], 2)


    def forward(self, x):

        x = x.squeeze(dim=1)

        x = self.LL(x)
        x = x.transpose(1, 2)  # (bs,feat_out_dim,frame_number)
        x = x.unsqueeze(dim=1)  # add channel
        x = F.max_pool2d(x, (3, 3))
        x = self.first_bn(x)
        x = self.selu(x)

        # RawNet2-based encoder
        x = self.encoder(x)
        x = self.first_bn1(x)
        x = self.selu(x)

        w = self.attention(x)

        # ------------SA for spectral feature-------------#
        w1 = F.softmax(w, dim=-1)
        m = torch.sum(x * w1, dim=-1)
        e_S = m.transpose(1, 2) + self.pos_S

        # graph module layer
        gat_S = self.GAT_layer_S(e_S)
        out_S = self.pool_S(gat_S)  # (#bs, #node, #dim)

        # ------------SA for temporal feature-------------#
        w2 = F.softmax(w, dim=-2)
        m1 = torch.sum(x * w2, dim=-2)

        e_T = m1.transpose(1, 2)

        # graph module layer
        gat_T = self.GAT_layer_T(e_T)
        out_T = self.pool_T(gat_T)

        # learnable master node
        master1 = self.master1.expand(x.size(0), -1, -1)
        master2 = self.master2.expand(x.size(0), -1, -1)

        # inference 1
        out_T1, out_S1, master1 = self.HtrgGAT_layer_ST11(
            out_T, out_S, master=self.master1)

        out_S1 = self.pool_hS1(out_S1)
        out_T1 = self.pool_hT1(out_T1)

        out_T_aug, out_S_aug, master_aug = self.HtrgGAT_layer_ST12(
            out_T1, out_S1, master=master1)
        out_T1 = out_T1 + out_T_aug
        out_S1 = out_S1 + out_S_aug
        master1 = master1 + master_aug

        # inference 2
        out_T2, out_S2, master2 = self.HtrgGAT_layer_ST21(
            out_T, out_S, master=self.master2)
        out_S2 = self.pool_hS2(out_S2)
        out_T2 = self.pool_hT2(out_T2)

        out_T_aug, out_S_aug, master_aug = self.HtrgGAT_layer_ST22(
            out_T2, out_S2, master=master2)
        out_T2 = out_T2 + out_T_aug
        out_S2 = out_S2 + out_S_aug
        master2 = master2 + master_aug

        out_T1 = self.drop_way(out_T1)
        out_T2 = self.drop_way(out_T2)
        out_S1 = self.drop_way(out_S1)
        out_S2 = self.drop_way(out_S2)
        master1 = self.drop_way(master1)
        master2 = self.drop_way(master2)

        out_T = torch.max(out_T1, out_T2)
        out_S = torch.max(out_S1, out_S2)
        master = torch.max(master1, master2)

        # Readout operation
        T_max, _ = torch.max(torch.abs(out_T), dim=1)
        T_avg = torch.mean(out_T, dim=1)

        S_max, _ = torch.max(torch.abs(out_S), dim=1)
        S_avg = torch.mean(out_S, dim=1)

        last_hidden = torch.cat(
            [T_max, T_avg, S_max, S_avg, master.squeeze(1)], dim=1)

        last_hidden = self.drop(last_hidden)
        output = self.out_layer(last_hidden)

        return last_hidden,output


class ChannelExpert(nn.Module):
    """Residual MLP expert for one SSL layer group (shallow/mid/deep)."""

    def __init__(self, input_dim=1024):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.LayerNorm(input_dim),
            nn.SELU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(input_dim, input_dim),
            nn.LayerNorm(input_dim)
        )
        self.act = nn.SELU(inplace=True)

    def forward(self, x):
        # x: (B, T, D)
        residual = x
        out = self.fc(x)
        return self.act(out + residual)


class MultiChannel_CGC(nn.Module):
    """3-channel CGC: shallow/mid/deep experts + gated fusion -> unified features."""

    def __init__(self, input_dim=1024, output_dim=1024):
        super().__init__()
        self.input_dim = input_dim

        self.expert_shallow = ChannelExpert(input_dim)
        self.expert_mid = ChannelExpert(input_dim)
        self.expert_deep = ChannelExpert(input_dim)

        self.gate = nn.Sequential(
            nn.Linear(input_dim * 3, input_dim // 2),
            nn.LayerNorm(input_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(input_dim // 2, 3),
            nn.Softmax(dim=-1)
        )

        self.fuse_proj = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim)
        )

    def forward(self, f_s, f_m, f_d):
        # f_s, f_m, f_d: (B, T, D)
        B, T, D = f_s.shape

        # Step 1: expert processing
        out_s = self.expert_shallow(f_s)
        out_m = self.expert_mid(f_m)
        out_d = self.expert_deep(f_d)

        # Step 2: global context gating
        context_s = torch.mean(f_s, dim=1)  # (B, D)
        context_m = torch.mean(f_m, dim=1)
        context_d = torch.mean(f_d, dim=1)
        global_context = torch.cat([context_s, context_m, context_d], dim=-1)  # (B, 3*D)
        weights = self.gate(global_context)  # (B, 3)

        w1 = weights[:, 0].view(B, 1, 1)
        w2 = weights[:, 1].view(B, 1, 1)
        w3 = weights[:, 2].view(B, 1, 1)

        # Step 3: weighted fusion + projection
        combined_feat = w1 * out_s + w2 * out_m + w3 * out_d  # (B, T, D)
        return self.fuse_proj(combined_feat)  # (B, T, output_dim)


class MultiChannel_CGC_4(nn.Module):
    """4-channel CGC: shallow/mid/deep SSL + LFCC experts + gated fusion."""

    def __init__(self, input_dim=1024, output_dim=1024):
        super().__init__()
        self.expert_s = ChannelExpert(input_dim)
        self.expert_m = ChannelExpert(input_dim)
        self.expert_d = ChannelExpert(input_dim)
        self.expert_lfcc = ChannelExpert(input_dim)

        self.gate = nn.Sequential(
            nn.Linear(input_dim * 4, input_dim // 2),
            nn.LayerNorm(input_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(input_dim // 2, 4),
            nn.Softmax(dim=-1)
        )

        self.fuse_proj = nn.Sequential(
            nn.Linear(input_dim, output_dim),
            nn.LayerNorm(output_dim)
        )

    def forward(self, f_s, f_m, f_d, f_lfcc):
        B, T, D = f_s.shape
        out_s = self.expert_s(f_s)
        out_m = self.expert_m(f_m)
        out_d = self.expert_d(f_d)
        out_lfcc = self.expert_lfcc(f_lfcc)

        ctx_s = torch.mean(f_s, dim=1)
        ctx_m = torch.mean(f_m, dim=1)
        ctx_d = torch.mean(f_d, dim=1)
        ctx_lfcc = torch.mean(f_lfcc, dim=1)
        global_ctx = torch.cat([ctx_s, ctx_m, ctx_d, ctx_lfcc], dim=-1)
        weights = self.gate(global_ctx)  # (B, 4)

        w_s = weights[:, 0].view(B, 1, 1)
        w_m = weights[:, 1].view(B, 1, 1)
        w_d = weights[:, 2].view(B, 1, 1)
        w_l = weights[:, 3].view(B, 1, 1)

        combined = w_s * out_s + w_m * out_m + w_d * out_d + w_l * out_lfcc
        return self.fuse_proj(combined)


class XLSR_LFCC_CGC4_NES2NET(nn.Module):
    """XLSR + LFCC as 4th CGC expert → 4-way gated fusion → Nes2Net."""

    def __init__(self, model_dir, device='cuda', freeze=True,
                 agg='SEA', dilation=1, pool_func='mean', SE_ratio=(1,), Nes_ratio=(8, 8)):
        super().__init__()
        self.ssl = XLSR_AllLayers(model_dir=model_dir, device=device, freeze=freeze)

        # LFCC encoder → 1024-dim to match SSL expert dimension
        self.lfcc_encoder = nn.Sequential(
            LFCCEncoder(n_lfcc=60, hidden=512),
            nn.Conv1d(512, 1024, kernel_size=1),
            nn.BatchNorm1d(1024),
            nn.SELU(inplace=True),
        )

        self.cgc = MultiChannel_CGC_4(input_dim=1024, output_dim=1024)

        self.backend = Nested_Res2Net_TDNN(
            Nes_ratio=Nes_ratio, input_channel=1024, dilation=dilation,
            pool_func=pool_func, SE_ratio=SE_ratio)

    def forward(self, audio_data):
        f_s, f_m, f_d = self.ssl(audio_data)  # (B, T_ssl, 1024)
        T_ssl = f_s.shape[1]

        # LFCC features → encode to 1024 → time-align → (B, T_ssl, 1024)
        lfcc_feat = self.lfcc_encoder(audio_data)  # (B, 1024, T_lfcc)
        lfcc_feat = F.adaptive_avg_pool1d(lfcc_feat, T_ssl).permute(0, 2, 1)

        # 4-way CGC gating
        fused = self.cgc(f_s, f_m, f_d, lfcc_feat)  # (B, T, 1024)
        fused = fused.permute(0, 2, 1)  # (B, 1024, T)
        feats, logits = self.backend(fused)
        return feats, logits

    def train(self, mode=True):
        if mode:
            self.lfcc_encoder.train(mode); self.cgc.train(mode); self.backend.train(mode)
        else:
            self.lfcc_encoder.eval(); self.cgc.eval(); self.backend.eval()

    def eval(self):
        self.lfcc_encoder.eval(); self.cgc.eval(); self.backend.eval(); self.ssl.eval()


class XLSR_CGC_AASIST(nn.Module):
    """Multi-layer XLSR-300M -> CGC gating -> AASIST backend for T1 binary detection."""

    def __init__(self, model_dir, device='cuda', freeze=True, visual=False):
        super().__init__()
        self.ssl = XLSR_AllLayers(model_dir=model_dir, device=device, freeze=freeze)
        self.cgc = MultiChannel_CGC(input_dim=1024, output_dim=1024)
        self.backend = SSLAASIST()
        self.visual = visual

    def forward(self, audio_data):
        feat_shallow, feat_mid, feat_deep = self.ssl(audio_data)
        fused_feat = self.cgc(feat_shallow, feat_mid, feat_deep)
        feats, logits = self.backend(fused_feat)
        return feats, logits

    def train(self, mode=True):
        if mode:
            self.cgc.train(mode)
            self.backend.train(mode)
        else:
            self.cgc.eval()
            self.backend.eval()

    def eval(self):
        self.cgc.eval()
        self.backend.eval()
        self.ssl.eval()


class WAVLM_CGC_AASIST(nn.Module):
    """Multi-layer WavLM -> CGC gating -> AASIST backend for T1 binary detection."""

    def __init__(self, model_dir, device='cuda', freeze=True, visual=False):
        super().__init__()
        self.ssl = WAVLM_AllLayers(model_dir=model_dir, device=device, freeze=freeze)
        self.cgc = MultiChannel_CGC(input_dim=1024, output_dim=1024)
        self.backend = SSLAASIST()
        self.visual = visual

    def forward(self, audio_data):
        feat_shallow, feat_mid, feat_deep = self.ssl(audio_data)
        fused_feat = self.cgc(feat_shallow, feat_mid, feat_deep)
        feats, logits = self.backend(fused_feat)
        return feats, logits

    def train(self, mode=True):
        if mode:
            self.cgc.train(mode)
            self.backend.train(mode)
        else:
            self.cgc.eval()
            self.backend.eval()

    def eval(self):
        self.cgc.eval()
        self.backend.eval()
        self.ssl.eval()


class XLSR_CGC_NES2NET(nn.Module):
    """Multi-layer XLSR-300M -> CGC gating -> Nes2Net backend for T1 binary detection."""

    def __init__(self, model_dir, device='cuda', freeze=True,
                 agg='SEA', dilation=1, pool_func='mean', SE_ratio=(1,), Nes_ratio=(8, 8)):
        super().__init__()
        self.ssl = XLSR_AllLayers(model_dir=model_dir, device=device, freeze=freeze)
        self.cgc = MultiChannel_CGC(input_dim=1024, output_dim=1024)
        self.backend = Nested_Res2Net_TDNN(
            Nes_ratio=Nes_ratio, input_channel=1024, dilation=dilation,
            pool_func=pool_func, SE_ratio=SE_ratio)

    def forward(self, audio_data):
        feat_shallow, feat_mid, feat_deep = self.ssl(audio_data)
        fused_feat = self.cgc(feat_shallow, feat_mid, feat_deep)  # (B, T, 1024)
        fused_feat = fused_feat.permute(0, 2, 1)                 # (B, 1024, T)
        feats, logits = self.backend(fused_feat)
        return feats, logits

    def train(self, mode=True):
        if mode:
            self.cgc.train(mode)
            self.backend.train(mode)
        else:
            self.cgc.eval()
            self.backend.eval()

    def eval(self):
        self.cgc.eval()
        self.backend.eval()
        self.ssl.eval()


class DualSSL_CGC_NES2NET(nn.Module):
    """Dual-SSL: XLSR + WavLM -> parallel CGC gating -> concat fusion -> Nes2Net."""

    def __init__(self, xlsr_dir, wavlm_dir, device='cuda', freeze=True,
                 agg='SEA', dilation=1, pool_func='mean', SE_ratio=(1,), Nes_ratio=(8, 8)):
        super().__init__()
        self.ssl_xlsr = XLSR_AllLayers(model_dir=xlsr_dir, device=device, freeze=freeze)
        self.ssl_wavlm = WAVLM_AllLayers(model_dir=wavlm_dir, device=device, freeze=freeze)
        self.cgc_xlsr = MultiChannel_CGC(input_dim=1024, output_dim=1024)
        self.cgc_wavlm = MultiChannel_CGC(input_dim=1024, output_dim=1024)

        # Fusion: 2048 -> 1024
        self.fusion = nn.Sequential(
            nn.Linear(2048, 1024),
            nn.LayerNorm(1024),
            nn.SELU(inplace=True)
        )

        self.backend = Nested_Res2Net_TDNN(
            Nes_ratio=Nes_ratio, input_channel=1024, dilation=dilation,
            pool_func=pool_func, SE_ratio=SE_ratio)

    def forward(self, audio_data):
        # XLSR branch
        f_s, f_m, f_d = self.ssl_xlsr(audio_data)
        fused_xlsr = self.cgc_xlsr(f_s, f_m, f_d)        # (B, T, 1024)

        # WavLM branch
        f_s, f_m, f_d = self.ssl_wavlm(audio_data)
        fused_wavlm = self.cgc_wavlm(f_s, f_m, f_d)      # (B, T, 1024)

        # Fusion
        combined = torch.cat([fused_xlsr, fused_wavlm], dim=-1)  # (B, T, 2048)
        fused = self.fusion(combined)                             # (B, T, 1024)
        fused = fused.permute(0, 2, 1)                            # (B, 1024, T)

        feats, logits = self.backend(fused)
        return feats, logits

    def train(self, mode=True):
        if mode:
            self.cgc_xlsr.train(mode)
            self.cgc_wavlm.train(mode)
            self.backend.train(mode)
        else:
            self.cgc_xlsr.eval()
            self.cgc_wavlm.eval()
            self.backend.eval()

    def eval(self):
        self.cgc_xlsr.eval()
        self.cgc_wavlm.eval()
        self.backend.eval()
        self.ssl_xlsr.eval()
        self.ssl_wavlm.eval()


class LFCCEncoder(nn.Module):
    """LFCC extraction (torchaudio) + light conv encoder for handcrafted features."""

    def __init__(self, n_lfcc=60, hidden=512):
        super().__init__()
        self.n_lfcc = n_lfcc
        self.lfcc_transform = torchaudio.transforms.LFCC(
            sample_rate=16000,
            n_lfcc=n_lfcc,
            n_filter=80,
            speckwargs={
                "n_fft": 512,
                "hop_length": 160,
                "win_length": 400,
                "window_fn": torch.hann_window,
            },
        )
        self.encoder = nn.Sequential(
            nn.Conv1d(n_lfcc, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.SELU(inplace=True),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.SELU(inplace=True),
            nn.Conv1d(256, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
        )

    def forward(self, waveforms):
        # waveforms: (B, 1, T) or (B, T) — raw audio on same device as model
        if waveforms.dim() == 3:
            waveforms = waveforms.squeeze(1)  # (B, T)

        lfcc_list = []
        for wav in waveforms:
            lfcc = self.lfcc_transform(wav)  # (n_lfcc, T_lfcc)
            lfcc_list.append(lfcc)
        lfcc_batch = torch.stack(lfcc_list, dim=0)  # (B, n_lfcc, T_lfcc)
        return self.encoder(lfcc_batch)  # (B, hidden, T_lfcc)


class MFCCEncoder(nn.Module):
    """MFCC extraction (torchaudio) + light conv encoder."""

    def __init__(self, n_mfcc=40, hidden=384):
        super().__init__()
        self.mfcc_transform = torchaudio.transforms.MFCC(
            sample_rate=16000,
            n_mfcc=n_mfcc,
            melkwargs={
                "n_fft": 512, "hop_length": 160, "win_length": 400,
                "n_mels": 80,
                "window_fn": torch.hann_window,
            },
        )
        self.encoder = nn.Sequential(
            nn.Conv1d(n_mfcc, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128), nn.SELU(inplace=True),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256), nn.SELU(inplace=True),
            nn.Conv1d(256, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
        )

    def forward(self, waveforms):
        if waveforms.dim() == 3:
            waveforms = waveforms.squeeze(1)
        mfcc_list = [self.mfcc_transform(w) for w in waveforms]
        mfcc_batch = torch.stack(mfcc_list, dim=0)
        return self.encoder(mfcc_batch)


class CrossAttentionFusion(nn.Module):
    """Cross-attention: SSL features query auxiliary features for complementary info."""

    def __init__(self, q_dim, kv_dim, hidden=None):
        super().__init__()
        hidden = hidden or q_dim
        self.W_q = nn.Linear(q_dim, hidden, bias=False)
        self.W_k = nn.Linear(kv_dim, hidden, bias=False)
        self.W_v = nn.Linear(kv_dim, hidden, bias=False)
        self.W_o = nn.Linear(hidden, q_dim)
        self.norm = nn.LayerNorm(q_dim)
        self.scale = hidden ** -0.5
        self.drop = nn.Dropout(0.1)

    def forward(self, x_q, x_kv):
        # x_q: (B, T_q, D_q) — primary features (SSL)
        # x_kv: (B, T_kv, D_kv) — auxiliary features from handcrafted encoder
        q = self.W_q(x_q)
        k = self.W_k(x_kv)
        v = self.W_v(x_kv)
        attn = torch.softmax(q @ k.transpose(-2, -1) * self.scale, dim=-1)
        attn = self.drop(attn)
        out = self.W_o(attn @ v)
        return self.norm(x_q + out)


class CQCCEncoder(nn.Module):
    """Light conv encoder for pre-computed CQCC features (extraction done in DataLoader)."""

    def __init__(self, n_cqcc=40, hidden=384):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(n_cqcc, 128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128), nn.SELU(inplace=True),
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256), nn.SELU(inplace=True),
            nn.Conv1d(256, hidden, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden),
        )

    def forward(self, cqcc_precomputed):
        # cqcc_precomputed: (B, n_cqcc, T_cqcc) — computed in DataLoader
        return self.encoder(cqcc_precomputed)


class XLSR_LFCC_CQCC_CGC_NES2NET(nn.Module):
    """XLSR SSL + LFCC + CQCC → Cross-Attention fusion → Nes2Net.

    SSL features act as Query, handcrafted features as Key/Value.
    CQCC is pre-computed in DataLoader for speed.
    Model input: (waveform, cqcc_precomputed) tuple from DataLoader.
    """

    def __init__(self, model_dir, device='cuda', freeze=True,
                 agg='SEA', dilation=1, pool_func='mean', SE_ratio=(1,), Nes_ratio=(8, 8)):
        super().__init__()
        self.ssl = XLSR_AllLayers(model_dir=model_dir, device=device, freeze=freeze)
        self.cgc = MultiChannel_CGC(input_dim=1024, output_dim=1024)

        self.lfcc_encoder = LFCCEncoder(n_lfcc=60, hidden=512)
        self.cqcc_encoder = CQCCEncoder(n_cqcc=40, hidden=384)

        # Cross-attention: SSL(Q) ← LFCC(K,V)
        self.xattn_lfcc = CrossAttentionFusion(q_dim=1024, kv_dim=512, hidden=256)
        # Cross-attention: SSL(Q) ← CQCC(K,V)
        self.xattn_cqcc = CrossAttentionFusion(q_dim=1024, kv_dim=384, hidden=256)

        # Gated merge: combine two attention outputs with SSL original
        self.gate = nn.Sequential(
            nn.Linear(1024 * 3, 1024),
            nn.LayerNorm(1024),
            nn.SELU(inplace=True),
        )

        self.backend = Nested_Res2Net_TDNN(
            Nes_ratio=Nes_ratio, input_channel=1024, dilation=dilation,
            pool_func=pool_func, SE_ratio=SE_ratio)

    def forward(self, inputs):
        # inputs: (waveform, cqcc_precomputed) from DataLoader
        audio_data, cqcc_pre = inputs
        f_s, f_m, f_d = self.ssl(audio_data)
        fused_ssl = self.cgc(f_s, f_m, f_d)  # (B, T, 1024)
        T_ssl = fused_ssl.shape[1]

        # LFCC → Cross-Attention (torchaudio LFCC on GPU, fast)
        lfcc_feat = self.lfcc_encoder(audio_data)
        lfcc_feat = F.adaptive_avg_pool1d(lfcc_feat, T_ssl).permute(0, 2, 1)
        enhanced_lfcc = self.xattn_lfcc(fused_ssl, lfcc_feat)  # (B, T, 1024)

        # CQCC → Cross-Attention (pre-computed, conv only, fast)
        cqcc_feat = self.cqcc_encoder(cqcc_pre)
        cqcc_feat = F.adaptive_avg_pool1d(cqcc_feat, T_ssl).permute(0, 2, 1)
        enhanced_cqcc = self.xattn_cqcc(fused_ssl, cqcc_feat)  # (B, T, 1024)

        # Gated merge of original + two attention-enhanced versions
        combined = torch.cat([fused_ssl, enhanced_lfcc, enhanced_cqcc], dim=-1)
        fused = self.gate(combined).permute(0, 2, 1)  # (B, 1024, T)
        feats, logits = self.backend(fused)
        return feats, logits

    def train(self, mode=True):
        if mode:
            self.cgc.train(mode); self.lfcc_encoder.train(mode)
            self.cqcc_encoder.train(mode); self.xattn_lfcc.train(mode)
            self.xattn_cqcc.train(mode); self.backend.train(mode)
        else:
            self.cgc.eval(); self.lfcc_encoder.eval(); self.cqcc_encoder.eval()
            self.xattn_lfcc.eval(); self.xattn_cqcc.eval(); self.backend.eval()

    def eval(self):
        self.cgc.eval(); self.lfcc_encoder.eval(); self.cqcc_encoder.eval()
        self.xattn_lfcc.eval(); self.xattn_cqcc.eval()
        self.backend.eval(); self.ssl.eval()


class XLSR_LFCC_MFCC_CGC_NES2NET(nn.Module):
    """XLSR SSL + LFCC + MFCC → 3-branch fusion → Nes2Net."""

    def __init__(self, model_dir, device='cuda', freeze=True,
                 agg='SEA', dilation=1, pool_func='mean', SE_ratio=(1,), Nes_ratio=(8, 8)):
        super().__init__()
        self.ssl = XLSR_AllLayers(model_dir=model_dir, device=device, freeze=freeze)
        self.cgc = MultiChannel_CGC(input_dim=1024, output_dim=1024)

        self.lfcc_encoder = LFCCEncoder(n_lfcc=60, hidden=512)
        self.mfcc_encoder = MFCCEncoder(n_mfcc=40, hidden=384)

        # Per-branch normalization for scale alignment
        self.norm_lfcc = nn.LayerNorm(512)
        self.norm_mfcc = nn.LayerNorm(384)

        # Fusion: 1024 (SSL) + 512 (LFCC) + 384 (MFCC) → 1024
        fusion_dim = 1024 + 512 + 384
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, 1024),
            nn.LayerNorm(1024),
            nn.SELU(inplace=True),
        )

        self.backend = Nested_Res2Net_TDNN(
            Nes_ratio=Nes_ratio, input_channel=1024, dilation=dilation,
            pool_func=pool_func, SE_ratio=SE_ratio)

    def forward(self, audio_data):
        f_s, f_m, f_d = self.ssl(audio_data)
        fused_ssl = self.cgc(f_s, f_m, f_d)  # (B, T_ssl, 1024)
        T_ssl = fused_ssl.shape[1]

        lfcc_feat = self.lfcc_encoder(audio_data)  # (B, 512, T_lfcc)
        lfcc_feat = F.adaptive_avg_pool1d(lfcc_feat, T_ssl).permute(0, 2, 1)  # (B, T, 512)
        lfcc_feat = self.norm_lfcc(lfcc_feat)

        mfcc_feat = self.mfcc_encoder(audio_data)  # (B, 384, T_mfcc)
        mfcc_feat = F.adaptive_avg_pool1d(mfcc_feat, T_ssl).permute(0, 2, 1)  # (B, T, 384)
        mfcc_feat = self.norm_mfcc(mfcc_feat)

        combined = torch.cat([fused_ssl, lfcc_feat, mfcc_feat], dim=-1)
        fused = self.fusion(combined).permute(0, 2, 1)  # (B, 1024, T)
        feats, logits = self.backend(fused)
        return feats, logits

    def train(self, mode=True):
        if mode:
            self.cgc.train(mode); self.lfcc_encoder.train(mode)
            self.mfcc_encoder.train(mode); self.backend.train(mode)
        else:
            self.cgc.eval(); self.lfcc_encoder.eval()
            self.mfcc_encoder.eval(); self.backend.eval()

    def eval(self):
        self.cgc.eval(); self.lfcc_encoder.eval()
        self.mfcc_encoder.eval(); self.backend.eval(); self.ssl.eval()


class RawNet2TimeEncoder(nn.Module):
    """RawNet2 SincNet + residual blocks as time-domain feature extractor."""

    def __init__(self, filts=None):
        super().__init__()
        if filts is None:
            filts = [70, [1, 32], [32, 32], [32, 64], [64, 64]]
        self.conv_time = CONV(out_channels=filts[0], kernel_size=128, in_channels=1)
        self.first_bn = nn.BatchNorm2d(num_features=1)
        self.selu = nn.SELU(inplace=True)
        self.encoder = nn.Sequential(
            Residual_block(nb_filts=filts[1], first=True),
            Residual_block(nb_filts=filts[2]),
            Residual_block(nb_filts=filts[3]),
            Residual_block(nb_filts=filts[4]),
            Residual_block(nb_filts=filts[4]),
            Residual_block(nb_filts=filts[4]),
        )
        self.hidden_dim = filts[-1][-1]  # 64

    def forward(self, x):
        # x: (B, 1, T) raw audio
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.conv_time(x)
        x = x.unsqueeze(dim=1)
        x = F.max_pool2d(torch.abs(x), (3, 3))
        x = self.first_bn(x)
        x = self.selu(x)
        e = self.encoder(x)  # (B, 64, freq, time)
        # max-pool along frequency → time-domain features
        e_t, _ = torch.max(torch.abs(e), dim=2)  # (B, 64, T_time)
        e_t = e_t.transpose(1, 2)  # (B, T_time, 64)
        return e_t


class XLSR_RawNet2_CGC_NES2NET(nn.Module):
    """XLSR SSL (freq-domain) + RawNet2 (time-domain) → cross-domain fusion → Nes2Net."""

    def __init__(self, model_dir, device='cuda', freeze=True,
                 agg='SEA', dilation=1, pool_func='mean', SE_ratio=(1,), Nes_ratio=(8, 8)):
        super().__init__()
        self.ssl = XLSR_AllLayers(model_dir=model_dir, device=device, freeze=freeze)
        self.cgc = MultiChannel_CGC(input_dim=1024, output_dim=1024)
        self.rawnet = RawNet2TimeEncoder()
        self.norm_rawnet = nn.LayerNorm(64)

        # Fusion: 1024 (SSL freq) + 64 (RawNet2 time) → 1024
        self.fusion = nn.Sequential(
            nn.Linear(1024 + 64, 1024),
            nn.LayerNorm(1024),
            nn.SELU(inplace=True),
        )

        self.backend = Nested_Res2Net_TDNN(
            Nes_ratio=Nes_ratio, input_channel=1024, dilation=dilation,
            pool_func=pool_func, SE_ratio=SE_ratio)

    def forward(self, audio_data):
        # SSL freq-domain branch
        f_s, f_m, f_d = self.ssl(audio_data)
        fused_ssl = self.cgc(f_s, f_m, f_d)  # (B, T_ssl, 1024)
        T_ssl = fused_ssl.shape[1]

        # RawNet2 time-domain branch
        raw_feat = self.rawnet(audio_data)  # (B, T_raw, 64)
        raw_feat = self.norm_rawnet(raw_feat)
        raw_feat = F.adaptive_avg_pool1d(
            raw_feat.permute(0, 2, 1), T_ssl).permute(0, 2, 1)  # (B, T_ssl, 64)

        # Fusion
        combined = torch.cat([fused_ssl, raw_feat], dim=-1)  # (B, T_ssl, 1088)
        fused = self.fusion(combined).permute(0, 2, 1)  # (B, 1024, T)
        feats, logits = self.backend(fused)
        return feats, logits

    def train(self, mode=True):
        if mode:
            self.cgc.train(mode); self.rawnet.train(mode); self.backend.train(mode)
        else:
            self.cgc.eval(); self.rawnet.eval(); self.backend.eval()

    def eval(self):
        self.cgc.eval(); self.rawnet.eval(); self.backend.eval(); self.ssl.eval()


class RawNet3TimeEncoder(nn.Module):
    """RawNet3 encoder backbone: SincNet → 3×Bottle2neck(AFMS) → time-domain features."""

    def __init__(self, C=1024):
        super().__init__()
        self.preprocess = nn.Sequential(
            PreEmphasis(), nn.InstanceNorm1d(1, eps=1e-4, affine=True))
        self.conv1 = Encoder(ParamSincFB(C // 4, 251, stride=10))
        self.bn1 = nn.BatchNorm1d(C // 4)
        self.relu = nn.ReLU()

        self.layer1 = RN3Bottle2neck(C // 4, C, kernel_size=3, dilation=2, scale=8, pool=5)
        self.layer2 = RN3Bottle2neck(C, C, kernel_size=3, dilation=3, scale=8, pool=3)
        self.layer3 = RN3Bottle2neck(C, C, kernel_size=3, dilation=4, scale=8)
        self.mp3 = nn.MaxPool1d(3)
        self.layer4 = nn.Conv1d(3 * C, 1536, kernel_size=1)
        self.output_dim = 1536

    def forward(self, x):
        if x.dim() == 3:
            x = x.squeeze(1)  # (B, T)
        with torch.cuda.amp.autocast(enabled=False):
            x = self.preprocess(x)
            x = torch.abs(self.conv1(x))
            x = torch.log(x + 1e-6)
            x = x - torch.mean(x, dim=-1, keepdim=True)
        x = self.relu(self.bn1(x))
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(self.mp3(x1) + x2)
        x = self.layer4(torch.cat((self.mp3(x1), x2, x3), dim=1))
        x = self.relu(x)
        return x  # (B, 1536, T_raw3)


class XLSR_RawNet3_CGC_NES2NET(nn.Module):
    """XLSR SSL (freq-domain) + RawNet3 (time-domain with AFMS) → cross-domain fusion → Nes2Net."""

    def __init__(self, model_dir, device='cuda', freeze=True,
                 agg='SEA', dilation=1, pool_func='mean', SE_ratio=(1,), Nes_ratio=(8, 8)):
        super().__init__()
        self.ssl = XLSR_AllLayers(model_dir=model_dir, device=device, freeze=freeze)
        self.cgc = MultiChannel_CGC(input_dim=1024, output_dim=1024)
        self.rawnet3 = RawNet3TimeEncoder(C=1024)

        # Project RawNet3 features: 1536 → 512
        self.proj_rawnet3 = nn.Sequential(
            nn.Conv1d(1536, 512, kernel_size=1),
            nn.BatchNorm1d(512),
            nn.SELU(inplace=True),
        )

        # Fusion: 1024 (SSL) + 512 (RawNet3 proj) → 1024
        self.fusion = nn.Sequential(
            nn.Linear(1024 + 512, 1024),
            nn.LayerNorm(1024),
            nn.SELU(inplace=True),
        )

        self.backend = Nested_Res2Net_TDNN(
            Nes_ratio=Nes_ratio, input_channel=1024, dilation=dilation,
            pool_func=pool_func, SE_ratio=SE_ratio)

    def forward(self, audio_data):
        # SSL branch
        f_s, f_m, f_d = self.ssl(audio_data)
        fused_ssl = self.cgc(f_s, f_m, f_d)  # (B, T_ssl, 1024)
        T_ssl = fused_ssl.shape[1]

        # RawNet3 time-domain branch
        raw_feat = self.rawnet3(audio_data)  # (B, 1536, T_raw3)
        raw_feat = self.proj_rawnet3(raw_feat)  # (B, 512, T_raw3)
        raw_feat = F.adaptive_avg_pool1d(raw_feat, T_ssl)  # (B, 512, T_ssl)
        raw_feat = raw_feat.permute(0, 2, 1)  # (B, T_ssl, 512)

        # Fusion
        combined = torch.cat([fused_ssl, raw_feat], dim=-1)  # (B, T_ssl, 1536)
        fused = self.fusion(combined).permute(0, 2, 1)  # (B, 1024, T)
        feats, logits = self.backend(fused)
        return feats, logits

    def train(self, mode=True):
        if mode:
            self.cgc.train(mode); self.rawnet3.train(mode)
            self.proj_rawnet3.train(mode); self.backend.train(mode)
        else:
            self.cgc.eval(); self.rawnet3.eval()
            self.proj_rawnet3.eval(); self.backend.eval()

    def eval(self):
        self.cgc.eval(); self.rawnet3.eval()
        self.proj_rawnet3.eval(); self.backend.eval(); self.ssl.eval()


class XLSR_LFCC_CGC_NES2NET(nn.Module):
    """XLSR SSL + LFCC handcrafted → parallel encoding → concat fusion → Nes2Net."""

    def __init__(self, model_dir, device='cuda', freeze=True,
                 agg='SEA', dilation=1, pool_func='mean', SE_ratio=(1,), Nes_ratio=(8, 8)):
        super().__init__()
        self.ssl = XLSR_AllLayers(model_dir=model_dir, device=device, freeze=freeze)
        self.cgc = MultiChannel_CGC(input_dim=1024, output_dim=1024)
        self.lfcc_encoder = LFCCEncoder(n_lfcc=60, hidden=512)
        self.fusion = nn.Sequential(
            nn.Linear(1024 + 512, 1024),
            nn.LayerNorm(1024),
            nn.SELU(inplace=True),
        )
        self.backend = Nested_Res2Net_TDNN(
            Nes_ratio=Nes_ratio, input_channel=1024, dilation=dilation,
            pool_func=pool_func, SE_ratio=SE_ratio)

    def forward(self, audio_data):
        f_s, f_m, f_d = self.ssl(audio_data)
        fused_ssl = self.cgc(f_s, f_m, f_d)
        T_ssl = fused_ssl.shape[1]
        lfcc_feat = self.lfcc_encoder(audio_data)
        lfcc_feat = F.adaptive_avg_pool1d(lfcc_feat, T_ssl).permute(0, 2, 1)
        combined = torch.cat([fused_ssl, lfcc_feat], dim=-1)
        fused = self.fusion(combined).permute(0, 2, 1)
        feats, logits = self.backend(fused)
        return feats, logits

    def train(self, mode=True):
        if mode:
            self.cgc.train(mode); self.lfcc_encoder.train(mode); self.backend.train(mode)
        else:
            self.cgc.eval(); self.lfcc_encoder.eval(); self.backend.eval()

    def eval(self):
        self.cgc.eval(); self.lfcc_encoder.eval(); self.backend.eval(); self.ssl.eval()


class XLSRAASIST(nn.Module):
    def __init__(self, model_dir, device='cuda', freeze = True, visual=False):
        super(XLSRAASIST, self).__init__()

        # Initialize XLSRWithPrompt (features extractor)
        self.wav2vec2 = XLSR(
            model_dir=model_dir,
            device=device,
            freeze=freeze,
            visual=visual
        )

        # Initialize W2VAASIST (main model)
        self.w2vaasist = SSLAASIST()
        self.visual = visual
    def forward(self, audio_data):
        if self.visual:
            features, attention_weights = self.wav2vec2.extract_features(audio_data)
            last_hidden, output = self.w2vaasist(features)
            return last_hidden, output, attention_weights
        # Extract features using XLSRWithPrompt
        features = self.wav2vec2.extract_features(audio_data)

        # Pass the features through W2VAASIST
        last_hidden, output = self.w2vaasist(features)
        return last_hidden, output

    def train(self, mode=True):
        # Set train status for both components
        if mode:
            self.w2vaasist.train(mode)
        else:
            self.w2vaasist.eval()

    def eval(self):
        # Set eval status for both components
        self.w2vaasist.eval()
        self.wav2vec2.eval()   # important

        
class WAVLMAASIST(nn.Module):
    def __init__(self, model_dir, device='cuda', freeze = True):
        super(WAVLMAASIST, self).__init__()

        # Initialize XLSRWithPrompt (features extractor)
        self.wavlm = WAVLM(
            model_dir=model_dir,
            device=device,
            freeze=freeze
        )

        # Initialize W2VAASIST (main model)
        self.w2vaasist = SSLAASIST()

    def forward(self, audio_data):
        # Extract features using XLSRWithPrompt
        features = self.wavlm.extract_features(audio_data)

        # Pass the features through W2VAASIST
        last_hidden, output = self.w2vaasist(features)
        return last_hidden, output

    def train(self, mode=True):
        # Set train status for both components
        if mode:
            self.w2vaasist.train(mode)
        else:
            self.w2vaasist.eval()

    def eval(self):
        self.w2vaasist.eval()
        self.wavlm.eval()   # important       


class MERTAASIST(nn.Module):
    def __init__(self, model_dir, device='cuda',freeze = True):
        super(MERTAASIST, self).__init__()

        # Initialize XLSRWithPrompt (features extractor)
        self.MERT = MERT(
            model_dir=model_dir,
            device=device,
            freeze=freeze
        )

        # Initialize W2VAASIST (main model)
        self.w2vaasist = SSLAASIST()

    def forward(self, audio_data):
        # Extract features using XLSRWithPrompt
        features = self.MERT.extract_features(audio_data)

        # Pass the features through W2VAASIST
        last_hidden, output = self.w2vaasist(features)
        return last_hidden, output

    def train(self, mode=True):
        # Set train status for both components
        if mode:
            self.w2vaasist.train(mode)
        else:
            self.w2vaasist.eval()

    def eval(self):
        # Set eval status for both components
        self.w2vaasist.eval()
        self.MERT.eval()

        
class ResNet18ForAudio(nn.Module):
    def __init__(self, enc_dim=256, nclasses=2):
        super(ResNet18ForAudio, self).__init__()

        self.resnet18 = models.resnet18(pretrained=False)
        self.resnet18.conv1 = nn.Conv2d(1, 64, kernel_size=(9, 3), stride=(3, 1), padding=(1, 1), bias=False)
        self.resnet18.fc = nn.Identity()

        self.fc = nn.Linear(512, enc_dim)
        self.fc_mu = nn.Linear(enc_dim, nclasses) if nclasses >= 2 else nn.Linear(enc_dim, 1)

        self.spec = torchaudio.transforms.Spectrogram(n_fft=512, hop_length=160, win_length=512, power=2, normalized=True)

        self.initialize_params()

    def initialize_params(self):
        for layer in self.modules():
            if isinstance(layer, torch.nn.Conv2d):
                init.kaiming_normal_(layer.weight, a=0, mode='fan_out')
            elif isinstance(layer, torch.nn.Linear):
                init.kaiming_uniform_(layer.weight)
            elif isinstance(layer, torch.nn.BatchNorm2d) or isinstance(layer, torch.nn.BatchNorm1d):
                layer.weight.data.fill_(1)
                layer.bias.data.zero_()

    def forward(self, x):
        x = self.spec(x.cuda().float()).unsqueeze(dim=1)
        x = self.resnet18(x)
        x = x.view(x.size(0), -1)  
        feat = self.fc(x)
        mu = self.fc_mu(feat)
        return feat, mu
    
class PTW2V2AASIST(nn.Module):
    def __init__(self, model_dir, prompt_dim=1024, device='cuda', sampling_rate=16000, num_prompt_tokens=10, dropout=0.1, visual=False):
        super(PTW2V2AASIST, self).__init__()

        # Initialize XLSRWithPrompt (features extractor)
        self.wav2vec2_with_prompt = PT_XLSR(
            model_dir=model_dir,
            prompt_dim=prompt_dim,
            device=device,
            sampling_rate=sampling_rate,
            num_prompt_tokens=num_prompt_tokens,
            dropout=dropout,
            visual=visual
        )
        self.visual = visual
        # Initialize W2VAASIST (main model)
        self.w2vaasist = SSLAASIST()

    def forward(self, audio_data):
        if self.visual:
            features, attention_weights = self.wav2vec2_with_prompt.extract_features(audio_data)
            last_hidden, output = self.w2vaasist(features)
        
            return last_hidden, output, attention_weights
        else:
            features = self.wav2vec2_with_prompt.extract_features(audio_data)
        # Pass the features through W2VAASIST
            last_hidden, output = self.w2vaasist(features)
        
            return last_hidden, output

    def train(self, mode=True):
        # Set train status for both components
        if mode:
            self.wav2vec2_with_prompt.train(mode)
            self.w2vaasist.train(mode)
        else:
            self.wav2vec2_with_prompt.eval()
            self.w2vaasist.eval()

    def eval(self):
        # Set eval status for both components
        self.w2vaasist.eval()
        self.wav2vec2_with_prompt.eval()

class PTW2V2AASIST(nn.Module):
    def __init__(self, model_dir, prompt_dim=1024, device='cuda', sampling_rate=16000, num_prompt_tokens=10, dropout=0.1, visual=False):
        super(PTW2V2AASIST, self).__init__()

        # Initialize XLSRWithPrompt (features extractor)
        self.wav2vec2_with_prompt = PT_XLSR(
            model_dir=model_dir,
            prompt_dim=prompt_dim,
            device=device,
            sampling_rate=sampling_rate,
            num_prompt_tokens=num_prompt_tokens,
            dropout=dropout,
            visual=visual
        )
        self.visual = visual
        # Initialize W2VAASIST (main model)
        self.w2vaasist = SSLAASIST()

    def forward(self, audio_data):
        if self.visual:
            first_hidden, features,  attention_weights = self.wav2vec2_with_prompt.extract_features(audio_data)
            last_hidden, output = self.w2vaasist(features)
        
            return first_hidden, output, attention_weights
        else:
            features = self.wav2vec2_with_prompt.extract_features(audio_data)
        # Pass the features through W2VAASIST
            last_hidden, output = self.w2vaasist(features)
        
            return last_hidden, output

    def train(self, mode=True):
        # Set train status for both components
        if mode:
            self.wav2vec2_with_prompt.train(mode)
            self.w2vaasist.train(mode)
        else:
            self.wav2vec2_with_prompt.eval()
            self.w2vaasist.eval()

    def eval(self):
        # Set eval status for both components
        self.w2vaasist.eval()
        self.wav2vec2_with_prompt.eval()


class PTWAVLMAASIST(nn.Module):
    def __init__(self, model_dir, prompt_dim=1024, device='cuda', sampling_rate=16000, num_prompt_tokens=10, dropout=0.1, visual=False):
        super(PTWAVLMAASIST, self).__init__()

        # Initialize XLSRWithPrompt (features extractor)
        self.wav2vec2_with_prompt = PT_WAVLM(
            model_dir=model_dir,
            prompt_dim=prompt_dim,
            device=device,
            sampling_rate=sampling_rate,
            num_prompt_tokens=num_prompt_tokens,
            dropout=dropout,
            visual=visual
        )
        self.visual = visual
        # Initialize W2VAASIST (main model)
        self.w2vaasist = SSLAASIST()

    def forward(self, audio_data):
        if self.visual:
            features, attention_weights = self.wav2vec2_with_prompt.extract_features(audio_data)
            last_hidden, output = self.w2vaasist(features)
        
            return last_hidden, output, attention_weights
        else:
            features = self.wav2vec2_with_prompt.extract_features(audio_data)
        # Pass the features through W2VAASIST
            last_hidden, output = self.w2vaasist(features)
        
            return last_hidden, output

    def train(self, mode=True):
        # Set train status for both components
        if mode:
            self.wav2vec2_with_prompt.train(mode)
            self.w2vaasist.train(mode)
        else:
            self.wav2vec2_with_prompt.eval()
            self.w2vaasist.eval()

    def eval(self):
        # Set eval status for both components
        self.w2vaasist.eval()
        self.wav2vec2_with_prompt.eval()

class PTMERTAASIST(nn.Module):
    def __init__(self, model_dir, prompt_dim=1024, device='cuda', sampling_rate=16000, num_prompt_tokens=10, dropout=0.1, visual=False):
        super(PTMERTAASIST, self).__init__()

        # Initialize XLSRWithPrompt (features extractor)
        self.wav2vec2_with_prompt = PT_MERT(
            model_dir=model_dir,
            prompt_dim=prompt_dim,
            device=device,
            sampling_rate=sampling_rate,
            num_prompt_tokens=num_prompt_tokens,
            dropout=dropout,
            visual=visual
        )
        self.visual = visual
        # Initialize W2VAASIST (main model)
        self.w2vaasist = SSLAASIST()

    def forward(self, audio_data):
        if self.visual:
            features, attention_weights = self.wav2vec2_with_prompt.extract_features(audio_data)
            last_hidden, output = self.w2vaasist(features)
        
            return last_hidden, output, attention_weights
        else:
            features = self.wav2vec2_with_prompt.extract_features(audio_data)
        # Pass the features through W2VAASIST
            last_hidden, output = self.w2vaasist(features)
        
            return last_hidden, output

    def train(self, mode=True):
        # Set train status for both components
        if mode:
            self.wav2vec2_with_prompt.train(mode)
            self.w2vaasist.train(mode)
        else:
            self.wav2vec2_with_prompt.eval()
            self.w2vaasist.eval()

    def eval(self):
        # Set eval status for both components
        self.w2vaasist.eval()
        self.wav2vec2_with_prompt.eval()


            
        

class WPTW2V2AASIST(nn.Module):
    def __init__(self, model_dir, prompt_dim=1024, device='cuda', sampling_rate=16000, num_prompt_tokens=5, num_wavelet_tokens=6, dropout=0.1, visual=False):
        super(WPTW2V2AASIST, self).__init__()

        # Initialize XLSRWithPrompt (features extractor)
        self.wav2vec2_with_prompt = WPT_XLSR(
            model_dir=model_dir,
            prompt_dim=prompt_dim,
            device=device,
            sampling_rate=sampling_rate,
            num_prompt_tokens=num_prompt_tokens,
            num_wavelet_tokens= num_wavelet_tokens,
            dropout=dropout,
            visual=visual
        )
        self.visual = visual
        # Initialize W2VAASIST (main model)
        self.w2vaasist = SSLAASIST()

    def forward(self, audio_data):
        # Extract features using XLSRWithPrompt
        if self.visual:
            features, attention_weights = self.wav2vec2_with_prompt.extract_features(audio_data)
            last_hidden, output = self.w2vaasist(features)
        
            return last_hidden, output, attention_weights
        else:
            features = self.wav2vec2_with_prompt.extract_features(audio_data)
        # Pass the features through W2VAASIST
            last_hidden, output = self.w2vaasist(features)
        
            return last_hidden, output

    def train(self, mode=True):
        # Set train status for both components
        if mode:
            self.wav2vec2_with_prompt.train(mode)
            self.w2vaasist.train(mode)
        else:
            self.wav2vec2_with_prompt.eval()
            self.w2vaasist.eval()

    def eval(self):
        # Set eval status for both components
        self.w2vaasist.eval()
        self.wav2vec2_with_prompt.eval()


class WPTWAVLMAASIST(nn.Module):
    def __init__(self, model_dir, prompt_dim=1024, device='cuda', sampling_rate=16000, num_prompt_tokens=5, num_wavelet_tokens=6, dropout=0.1, visual=False):
        super(WPTWAVLMAASIST, self).__init__()

        # Initialize XLSRWithPrompt (features extractor)
        self.wav2vec2_with_prompt = WPT_WAVLM(
            model_dir=model_dir,
            prompt_dim=prompt_dim,
            device=device,
            sampling_rate=sampling_rate,
            num_prompt_tokens=num_prompt_tokens,
            num_wavelet_tokens= num_wavelet_tokens,
            dropout=dropout,
            visual=visual
        )
        self.visual = visual
        # Initialize W2VAASIST (main model)
        self.w2vaasist = SSLAASIST()

    def forward(self, audio_data):
        # Extract features using XLSRWithPrompt
        if self.visual:
            features, attention_weights = self.wav2vec2_with_prompt.extract_features(audio_data)
            last_hidden, output = self.w2vaasist(features)
        
            return last_hidden, output, attention_weights
        else:
            features = self.wav2vec2_with_prompt.extract_features(audio_data)
        # Pass the features through W2VAASIST
            last_hidden, output = self.w2vaasist(features)
        
            return last_hidden, output

    def train(self, mode=True):
        # Set train status for both components
        if mode:
            self.wav2vec2_with_prompt.train(mode)
            self.w2vaasist.train(mode)
        else:
            self.wav2vec2_with_prompt.eval()
            self.w2vaasist.eval()

    def eval(self):
        # Set eval status for both components
        self.w2vaasist.eval()
        self.wav2vec2_with_prompt.eval()


class WPTMERTAASIST(nn.Module):
    def __init__(self, model_dir, prompt_dim=1024, device='cuda', sampling_rate=16000, num_prompt_tokens=5, num_wavelet_tokens=6, dropout=0.1, visual=False):
        super(WPTMERTAASIST, self).__init__()

        # Initialize XLSRWithPrompt (features extractor)
        self.wav2vec2_with_prompt = WPT_MERT(
            model_dir=model_dir,
            prompt_dim=prompt_dim,
            device=device,
            sampling_rate=sampling_rate,
            num_prompt_tokens=num_prompt_tokens,
            num_wavelet_tokens= num_wavelet_tokens,
            dropout=dropout,
            visual=visual
        )
        self.visual = visual
        # Initialize W2VAASIST (main model)
        self.w2vaasist = SSLAASIST()

    def forward(self, audio_data):
        # Extract features using XLSRWithPrompt
        if self.visual:
            features, attention_weights = self.wav2vec2_with_prompt.extract_features(audio_data)
            last_hidden, output = self.w2vaasist(features)
        
            return last_hidden, output, attention_weights
        else:
            features = self.wav2vec2_with_prompt.extract_features(audio_data)
        # Pass the features through W2VAASIST
            last_hidden, output = self.w2vaasist(features)
        
            return last_hidden, output

    def train(self, mode=True):
        # Set train status for both components
        if mode:
            self.wav2vec2_with_prompt.train(mode)
            self.w2vaasist.train(mode)
        else:
            self.wav2vec2_with_prompt.eval()
            self.w2vaasist.eval()

    def eval(self):
        # Set eval status for both components
        self.w2vaasist.eval()
        self.wav2vec2_with_prompt.eval()


        
if __name__ == "__main__":
    os.environ["CUDA_VISIBLE_DEVICES"] = "3"
    model = XLSRAASIST(model_dir="yourpath/huggingface/wav2vec2-xls-r-300m/",freeze=True).cuda()
    feat, mu = model(feature)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable_params_in_million = trainable_params / 1e6
    print(f"Trainable parameters (in million): {trainable_params_in_million:.2f}M")

