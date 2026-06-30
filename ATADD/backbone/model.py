import torch
import torch.nn as nn
import torch.nn.functional as F
from conf import aasist_conf
from .backbone import XLSR2_AASIST_Full, SSLModel, MultiChannel_CGC, AASIST_Backend

class Model(nn.Module):
    def __init__(self, device='cuda', cgc=False):
        super().__init__()
        self.cgc = cgc
        # 1. 任务 A：全局原始真伪检测
        self.aasist_original = XLSR2_AASIST_Full()

        # 2. 任务 B：特征层面的细粒度解耦检测
        self.ssl_extractor = SSLModel() # 另一个独立的 wav2vec
        self.cgc_speech = MultiChannel_CGC(input_dim=1024, output_dim=1024)
        self.cgc_env = MultiChannel_CGC(input_dim=1024, output_dim=1024)
        self.aasist_speech = AASIST_Backend(input_dim=1024)
        self.aasist_env = AASIST_Backend(input_dim=1024)

    def forward(self, egs):
        x = egs['mix']  # [B, T]
        if not self.cgc:            # 1. 全局路径
            h_original, res_original = self.aasist_original(egs['mix'])
        else:
            h_original = torch.zeros(x.size(0), 160).to(x.device)
            res_original = torch.zeros(x.size(0), 2).to(x.device)

        # 2. 特征解耦路径
        feat_shallow, feat_mid, feat_deep, feat_ave = self.ssl_extractor.extract_feat(egs['mix'])
        feat_speech = self.cgc_speech(feat_shallow, feat_mid, feat_deep)
        feat_env = self.cgc_env(feat_shallow, feat_mid, feat_deep)
        
        h_speech_, res_speech_ = self.aasist_speech(feat_speech)
        h_env_, res_env_ = self.aasist_env(feat_env)

        # 3. 参考路径 (训练阶段，给基线 Loss 用)
        with torch.no_grad():
            _, _, _, ref_s_feat = self.ssl_extractor.extract_feat(egs["ref"][0])
            _, _, _, ref_e_feat = self.ssl_extractor.extract_feat(egs["ref"][1])
            # h_speech, res_speech = self.aasist_speech(ref_s_feat)
            # h_env, res_env = self.aasist_env(ref_e_feat)

        # # 返回接口对齐：第一个和第二个 None 是为了替代原先的“分离波形”
        # return res_speech_, res_env_, res_speech, res_env, res_original, \
        #        feat_speech, feat_env, ref_s_feat, ref_e_feat
        return res_speech_, res_env_, None, None, res_original, \
               feat_speech, feat_env, ref_s_feat, ref_e_feat