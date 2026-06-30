"""
Nes2Net: Nested Res2Net + Bottle2neck backend for audio deepfake detection.
Adapted from: https://github.com/tianchi-liu/Nes2Net

Key modifications from original:
- Uses HuggingFace transformers (not s3prl) for SSL backbone
- Supports both XLSR (Wav2Vec2Model) and WavLM (WavLMModel)
- Output adapted to (feats: Bx160, logits: Bx2) for AT-ADD project
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import os
from transformers import Wav2Vec2Model, Wav2Vec2Config, WavLMModel, WavLMConfig
from transformers import Wav2Vec2FeatureExtractor


class ASTP(nn.Module):
    """Attentive statistics pooling, first used in ECAPA_TDNN."""

    def __init__(self, in_dim, bottleneck_dim=128, global_context_att=False):
        super(ASTP, self).__init__()
        self.global_context_att = global_context_att
        if global_context_att:
            self.linear1 = nn.Conv1d(in_dim * 3, bottleneck_dim, kernel_size=1)
        else:
            self.linear1 = nn.Conv1d(in_dim, bottleneck_dim, kernel_size=1)
        self.linear2 = nn.Conv1d(bottleneck_dim, in_dim, kernel_size=1)

    def forward(self, x):
        if len(x.shape) == 4:
            x = x.reshape(x.shape[0], x.shape[1] * x.shape[2], x.shape[3])
        assert len(x.shape) == 3

        if self.global_context_att:
            context_mean = torch.mean(x, dim=-1, keepdim=True).expand_as(x)
            context_std = torch.sqrt(
                torch.var(x, dim=-1, keepdim=True) + 1e-10).expand_as(x)
            x_in = torch.cat((x, context_mean, context_std), dim=1)
        else:
            x_in = x

        alpha = torch.tanh(self.linear1(x_in))
        alpha = torch.softmax(self.linear2(alpha), dim=2)
        mean = torch.sum(alpha * x, dim=2)
        var = torch.sum(alpha * (x ** 2), dim=2) - mean ** 2
        std = torch.sqrt(var.clamp(min=1e-10))
        return torch.cat([mean, std], dim=1)


class MultiLayerSSL(nn.Module):
    """Extracts all hidden states from HuggingFace SSL model and aggregates them.
    Supports both Wav2Vec2-based (XLSR) and WavLM models."""

    def __init__(self, model_dir, device='cuda', sampling_rate=16000, freeze=True, agg='SEA'):
        super(MultiLayerSSL, self).__init__()
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.sampling_rate = sampling_rate
        self.agg = agg
        self.n_layer = 25
        self.out_dim = 1024
        self.freeze_ssl = freeze

        # Auto-detect model type from config
        config_path = os.path.join(model_dir, 'config.json')
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                import json
                raw = json.load(f)
            architectures = raw.get('architectures', [])
            is_wavlm = any('WavLM' in a for a in architectures)
        else:
            is_wavlm = False

        self.processor = Wav2Vec2FeatureExtractor.from_pretrained(model_dir, do_normalize=False)
        if is_wavlm:
            self.model = WavLMModel.from_pretrained(model_dir).to(self.device)
        else:
            self.model = Wav2Vec2Model.from_pretrained(model_dir).to(self.device)

        self.model.config.output_hidden_states = True

        if freeze:
            self.model.eval()
            for param in self.model.parameters():
                param.requires_grad = False
        else:
            self.model.train()

        # Aggregation modules
        if self.agg == 'SEA':
            self.avg_pool = nn.AdaptiveAvgPool2d(1)
            self.fc_att_merge = nn.Sequential(
                nn.Linear(self.n_layer, int(self.n_layer // 3), bias=False),
                nn.ReLU(inplace=True),
                nn.Linear(int(self.n_layer // 3), self.n_layer, bias=False),
                nn.Sigmoid()
            )
        elif self.agg == 'WeightedSum':
            self.weight_hidd = nn.Parameter(torch.ones(self.n_layer))
        elif self.agg == 'AttM':
            self.n_feat = self.out_dim
            self.W = nn.Parameter(torch.randn(self.n_feat, 1))
            self.W1 = nn.Parameter(torch.randn(self.n_layer, int(self.n_layer // 2)))
            self.W2 = nn.Parameter(torch.randn(int(self.n_layer // 2), self.n_layer))
            self.linear_proj = nn.Linear(self.n_layer * self.n_feat, self.n_feat)
            self.SWISH = nn.SiLU()
        else:
            raise ValueError(f"Unknown aggregation: {self.agg}")

    def _weighted_sum(self, feature):
        layer_num = len(feature)
        stacked_feature = torch.stack(feature, dim=0)
        _, *origin_shape = stacked_feature.shape
        stacked_feature = stacked_feature.view(layer_num, -1)
        norm_weights = F.softmax(self.weight_hidd[:layer_num], dim=-1)
        weighted_feature = (norm_weights.unsqueeze(-1) * stacked_feature).sum(dim=0)
        return weighted_feature.view(*origin_shape)

    def _SE_merge(self, feature):
        stacked_feature = torch.stack(feature, dim=1)
        b, c, _, _ = stacked_feature.size()
        y = self.avg_pool(stacked_feature).view(b, c)
        y = self.fc_att_merge(y).view(b, c, 1, 1)
        stacked_feature = stacked_feature * y.expand_as(stacked_feature)
        return torch.sum(stacked_feature, dim=1)

    def _Att_merge(self, x):
        x = torch.stack(x, dim=1)
        x_input = x
        x = torch.mean(x, dim=2, keepdim=True)
        x = self.SWISH(torch.matmul(x, self.W))
        x = self.SWISH(torch.matmul(x.view(-1, self.n_layer), self.W1))
        x = torch.sigmoid(torch.matmul(x, self.W2))
        x = x.unsqueeze(-1).unsqueeze(-1)
        x = torch.mul(x, x_input)
        x = x.permute(0, 2, 3, 1).contiguous().view(x.size(0), x.size(2), -1)
        return self.linear_proj(x)

    def forward(self, audio_data):
        feat = self.processor(audio_data, sampling_rate=self.sampling_rate,
                              return_tensors="pt").input_values.to(self.device)
        feat = feat.squeeze(dim=0)

        if self.freeze_ssl:
            with torch.no_grad():
                outputs = self.model(feat)
        else:
            outputs = self.model(feat)

        hidden_states = outputs.hidden_states

        if self.agg == 'SEA':
            return self._SE_merge(hidden_states)
        elif self.agg == 'WeightedSum':
            return self._weighted_sum(hidden_states)
        elif self.agg == 'AttM':
            return self._Att_merge(hidden_states)
        else:
            raise ValueError(f"Unknown aggregation: {self.agg}")

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_ssl:
            self.model.eval()

    def eval(self):
        super().eval()
        self.model.eval()


class SEModule(nn.Module):
    """Squeeze-and-Excitation with bottleneck >= 2 safety check."""

    def __init__(self, channels, SE_ratio=8):
        super(SEModule, self).__init__()
        bottleneck = channels // SE_ratio
        if bottleneck < 2:
            bottleneck = 2
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(channels, bottleneck, kernel_size=1, padding=0),
            nn.ReLU(),
            nn.Conv1d(bottleneck, channels, kernel_size=1, padding=0),
            nn.Sigmoid(),
        )

    def forward(self, input):
        return input * self.se(input)


class Bottle2neck(nn.Module):
    """Res2Net bottleneck block with 2D temporal convs, weighted sum, and SE."""

    def __init__(self, inplanes, planes, kernel_size=None, dilation=None, scale=8, SE_ratio=8):
        super(Bottle2neck, self).__init__()
        width = int(math.floor(planes / scale))
        self.conv1 = nn.Conv1d(inplanes, width * scale, kernel_size=1)
        self.bn1 = nn.BatchNorm1d(width * scale)
        self.nums = scale - 1
        convs, bns, weighted_sum = [], [], []
        num_pad = math.floor(kernel_size / 2) * dilation
        for i in range(self.nums):
            convs.append(nn.Conv2d(width, width, kernel_size=(kernel_size, 1),
                                   dilation=(dilation, 1), padding=(num_pad, 0)))
            bns.append(nn.BatchNorm2d(width))
            initial_value = torch.ones(1, 1, 1, i + 2) * (1 / (i + 2))
            weighted_sum.append(nn.Parameter(initial_value, requires_grad=True))
        self.weighted_sum = nn.ParameterList(weighted_sum)
        self.convs = nn.ModuleList(convs)
        self.bns = nn.ModuleList(bns)
        self.conv3 = nn.Conv1d(width * scale, planes, kernel_size=1)
        self.bn3 = nn.BatchNorm1d(planes)
        self.SELU = nn.SELU()
        self.width = width
        self.se = SEModule(planes, SE_ratio)

    def forward(self, x):
        residual = x
        out = self.conv1(x)
        out = self.SELU(out)
        out = self.bn1(out).unsqueeze(-1)

        spx = torch.split(out, self.width, 1)
        sp = spx[self.nums]
        for i in range(self.nums):
            sp = torch.cat((sp, spx[i]), -1)
            sp = self.bns[i](self.SELU(self.convs[i](sp)))
            sp_s = sp * self.weighted_sum[i]
            sp_s = torch.sum(sp_s, dim=-1, keepdim=False)
            if i == 0:
                out = sp_s
            else:
                out = torch.cat((out, sp_s), 1)
        out = torch.cat((out, spx[self.nums].squeeze(-1)), 1)
        out = self.conv3(out)
        out = self.SELU(out)
        out = self.bn3(out)
        out = self.se(out)
        out += residual
        return out


class Nested_Res2Net_TDNN(nn.Module):
    """Nes2Net backend. Modified output: (feats: Bx160, logits: Bx2) for AT-ADD."""

    def __init__(self, Nes_ratio=(8, 8), input_channel=1024, dilation=2,
                 pool_func='mean', SE_ratio=(1,)):
        super(Nested_Res2Net_TDNN, self).__init__()
        self.Nes_ratio = Nes_ratio[0]
        assert input_channel % self.Nes_ratio == 0
        C = input_channel // self.Nes_ratio
        self.C = C
        Build_in_Res2Nets, bns = [], []
        for i in range(self.Nes_ratio - 1):
            Build_in_Res2Nets.append(Bottle2neck(
                C, C, kernel_size=3, dilation=dilation,
                scale=Nes_ratio[1], SE_ratio=SE_ratio[0]))
            bns.append(nn.BatchNorm1d(C))
        self.Build_in_Res2Nets = nn.ModuleList(Build_in_Res2Nets)
        self.bns = nn.ModuleList(bns)
        self.bn = nn.BatchNorm1d(input_channel)
        self.SELU = nn.SELU()
        self.pool_func = pool_func
        if pool_func == 'ASTP':
            self.pooling = ASTP(in_dim=input_channel, bottleneck_dim=128, global_context_att=False)
            pooled_dim = input_channel * 2
        else:
            pooled_dim = input_channel

        self.feat_proj = nn.Linear(pooled_dim, 160)
        self.out_fc = nn.Linear(160, 2)

    def forward(self, x):
        spx = torch.split(x, self.C, 1)
        for i in range(self.Nes_ratio - 1):
            if i == 0:
                sp = spx[i]
            else:
                sp = sp + spx[i]
            sp = self.Build_in_Res2Nets[i](sp)
            sp = self.SELU(sp)
            sp = self.bns[i](sp)
            if i == 0:
                out = sp
            else:
                out = torch.cat((out, sp), 1)
        out = torch.cat((out, spx[-1]), 1)
        out = self.bn(out)
        out = self.SELU(out)
        if self.pool_func == 'mean':
            out = torch.mean(out, dim=-1)
        elif self.pool_func == 'ASTP':
            out = self.pooling(out)
        feats = self.feat_proj(out)
        logits = self.out_fc(feats)
        return feats, logits


class Nes2Net(nn.Module):
    """Top-level wrapper: MultiLayerSSL + Nested_Res2Net_TDNN.
    Compatible with AT-ADD training and inference pipeline."""

    def __init__(self, model_dir, device='cuda', freeze=True, agg='SEA',
                 dilation=1, pool_func='mean', SE_ratio=(1,), Nes_ratio=(8, 8),
                 sampling_rate=16000):
        super(Nes2Net, self).__init__()
        self.freeze = freeze
        self.ssl_model = MultiLayerSSL(
            model_dir=model_dir, device=device, sampling_rate=sampling_rate,
            freeze=freeze, agg=agg)
        self.backend = Nested_Res2Net_TDNN(
            Nes_ratio=Nes_ratio, input_channel=1024, dilation=dilation,
            pool_func=pool_func, SE_ratio=SE_ratio)

    def forward(self, audio_data):
        x = self.ssl_model(audio_data)
        x = x.permute(0, 2, 1)
        feats, logits = self.backend(x)
        return feats, logits

    def train(self, mode=True):
        if mode:
            self.backend.train()
            if not self.freeze:
                self.ssl_model.train()
        else:
            self.backend.eval()

    def eval(self):
        self.backend.eval()
        self.ssl_model.eval()
