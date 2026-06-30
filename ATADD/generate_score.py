import os
import json
import csv
import argparse

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from model import *
from backbone.rawaasist import *
from backbone.nes2net import Nes2Net
from eval_dataset import atadd_eval_dataset

torch.multiprocessing.set_start_method('spawn', force=True)


def init():
    parser = argparse.ArgumentParser()

    parser.add_argument('--model_path', type=str, required=True,
                        help="Path to the saved model directory")
    parser.add_argument("--gpu", type=str, default="0",
                        help="GPU index")
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Batch size for inference")
    parser.add_argument("--eval_audio", type=str, default=None,
                        help="Path to evaluation audio directory")
    parser.add_argument("--score_file", type=str, default=None,
                        help="Path to output score csv")
    parser.add_argument("--eval_task", type=str, default=None,
                        choices=["atadd-track1", "atadd-track2"],
                        help="Evaluation task, if not set will use train_task from args.json")

    temp_args, _ = parser.parse_known_args()

    json_path = os.path.join(temp_args.model_path, 'args.json')
    with open(json_path, 'r') as f:
        json_args = json.load(f)

    for key, value in json_args.items():
        if key not in vars(temp_args):
            if isinstance(value, bool):
                parser.add_argument(
                    f'--{key}',
                    action='store_true' if value else 'store_false',
                    default=value
                )
            else:
                parser.add_argument(
                    f'--{key}',
                    type=type(value),
                    default=value
                )

    args = parser.parse_args()

    if args.batch_size is None:
        args.batch_size = json_args.get('batch_size', 1)

    if args.eval_task is None:
        args.eval_task = json_args.get("train_task", "atadd-track1")

    if args.eval_audio is None:
        if args.eval_task == "atadd-track1":
            args.eval_audio = json_args.get("atadd_t1_eval_audio")
        elif args.eval_task == "atadd-track2":
            args.eval_audio = json_args.get("atadd_t2_eval_audio")

    if args.score_file is None:
        result_dir = os.path.join(args.model_path, 'result')
        os.makedirs(result_dir, exist_ok=True)
        args.score_file = os.path.join(result_dir, f'{args.eval_task}_logits.csv')

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    args.cuda = torch.cuda.is_available()
    args.device = torch.device("cuda" if args.cuda else "cpu")

    print("Using GPU:", args.gpu)
    print("Eval task:", args.eval_task)
    print("Eval audio:", args.eval_audio)
    print("Score file:", args.score_file)

    return args


def build_model(args):
    if args.model == 'aasist':
        feat_model = Rawaasist().to(args.device)
    if args.model == 'specresnet':
        feat_model = ResNet18ForAudio().to(args.device)
    if args.model == 'fr-w2v2aasist':
        feat_model = XLSRAASIST(model_dir=args.xlsr).to(args.device)
    if args.model == 'fr-wavlmaasist':
        feat_model = WAVLMAASIST(model_dir=args.wavlm).to(args.device)
    if args.model == 'fr-mertaasist':
        feat_model = MERTAASIST(model_dir=args.mert).to(args.device)
    if args.model == 'ft-w2v2aasist':
        feat_model = XLSRAASIST(model_dir=args.xlsr, freeze=False).to(args.device)
    if args.model == 'ft-wavlmaasist':
        feat_model = WAVLMAASIST(model_dir=args.wavlm, freeze=False).to(args.device)
    if args.model == 'ft-mertaasist':
        feat_model = MERTAASIST(model_dir=args.mert, freeze=False).to(args.device)
    if args.model == 'pt-w2v2aasist':
        feat_model = PTW2V2AASIST(
            model_dir=args.xlsr,
            prompt_dim=args.prompt_dim,
            num_prompt_tokens=args.num_prompt_tokens,
            dropout=args.pt_dropout
        ).to(args.device)
    if args.model == "wpt-w2v2aasist":
        feat_model = WPTW2V2AASIST(
            model_dir=args.xlsr,
            prompt_dim=args.prompt_dim,
            num_prompt_tokens=args.num_prompt_tokens,
            num_wavelet_tokens=args.num_wavelet_tokens,
            dropout=args.pt_dropout
        ).to(args.device)
    # Nes2Net
    if args.model == 'xlsr-nes2net':
        feat_model = Nes2Net(
            model_dir=args.xlsr,
            agg=args.nes2net_agg,
            dilation=args.nes2net_dilation,
            pool_func=args.nes2net_pool_func,
            SE_ratio=args.nes2net_se_ratio,
            Nes_ratio=args.nes2net_nes_ratio
        ).to(args.device)
    if args.model == 'wavlm-nes2net':
        feat_model = Nes2Net(
            model_dir=args.wavlm,
            agg=args.nes2net_agg,
            dilation=args.nes2net_dilation,
            pool_func=args.nes2net_pool_func,
            SE_ratio=args.nes2net_se_ratio,
            Nes_ratio=args.nes2net_nes_ratio
        ).to(args.device)
    # CGC-AASIST models
    if args.model == 'xlsr-cgc-aasist':
        feat_model = XLSR_CGC_AASIST(model_dir=args.xlsr).to(args.device)
    if args.model == 'wavlm-cgc-aasist':
        feat_model = WAVLM_CGC_AASIST(model_dir=args.wavlm).to(args.device)
    # CGC-Nes2Net models
    if args.model == 'xlsr-cgc-nes2net':
        feat_model = XLSR_CGC_NES2NET(
            model_dir=args.xlsr,
            agg=args.nes2net_agg,
            dilation=args.nes2net_dilation,
            pool_func=args.nes2net_pool_func,
            SE_ratio=args.nes2net_se_ratio,
            Nes_ratio=args.nes2net_nes_ratio
        ).to(args.device)
    # Dual-SSL Fusion models
    if args.model == 'dualssl-cgc-nes2net':
        feat_model = DualSSL_CGC_NES2NET(
            xlsr_dir=args.xlsr,
            wavlm_dir=args.wavlm,
            agg=args.nes2net_agg,
            dilation=args.nes2net_dilation,
            pool_func=args.nes2net_pool_func,
            SE_ratio=args.nes2net_se_ratio,
            Nes_ratio=args.nes2net_nes_ratio
        ).to(args.device)
    # SSL + Handcrafted fusion models
    if args.model == 'xlsr-lfcc-cgc-nes2net':
        feat_model = XLSR_LFCC_CGC_NES2NET(
            model_dir=args.xlsr,
            agg=args.nes2net_agg,
            dilation=args.nes2net_dilation,
            pool_func=args.nes2net_pool_func,
            SE_ratio=args.nes2net_se_ratio,
            Nes_ratio=args.nes2net_nes_ratio
        ).to(args.device)
    if args.model == 'xlsr-lfcc-mfcc-cgc-nes2net':
        feat_model = XLSR_LFCC_MFCC_CGC_NES2NET(
            model_dir=args.xlsr,
            agg=args.nes2net_agg,
            dilation=args.nes2net_dilation,
            pool_func=args.nes2net_pool_func,
            SE_ratio=args.nes2net_se_ratio,
            Nes_ratio=args.nes2net_nes_ratio
        ).to(args.device)
    if args.model == 'xlsr-lfcc-cqcc-cgc-nes2net':
        feat_model = XLSR_LFCC_CQCC_CGC_NES2NET(
            model_dir=args.xlsr,
            agg=args.nes2net_agg,
            dilation=args.nes2net_dilation,
            pool_func=args.nes2net_pool_func,
            SE_ratio=args.nes2net_se_ratio,
            Nes_ratio=args.nes2net_nes_ratio
        ).to(args.device)
    # LFCC as 4th CGC expert
    if args.model == 'xlsr-lfcc-cgc4-nes2net':
        feat_model = XLSR_LFCC_CGC4_NES2NET(
            model_dir=args.xlsr,
            agg=args.nes2net_agg,
            dilation=args.nes2net_dilation,
            pool_func=args.nes2net_pool_func,
            SE_ratio=args.nes2net_se_ratio,
            Nes_ratio=args.nes2net_nes_ratio
        ).to(args.device)
    # SSL + RawNet2 time-domain fusion
    if args.model == 'xlsr-rawnet2-cgc-nes2net':
        feat_model = XLSR_RawNet2_CGC_NES2NET(
            model_dir=args.xlsr,
            agg=args.nes2net_agg,
            dilation=args.nes2net_dilation,
            pool_func=args.nes2net_pool_func,
            SE_ratio=args.nes2net_se_ratio,
            Nes_ratio=args.nes2net_nes_ratio
        ).to(args.device)
    # SSL + RawNet3 time-domain fusion
    if args.model == 'xlsr-rawnet3-cgc-nes2net':
        feat_model = XLSR_RawNet3_CGC_NES2NET(
            model_dir=args.xlsr,
            agg=args.nes2net_agg,
            dilation=args.nes2net_dilation,
            pool_func=args.nes2net_pool_func,
            SE_ratio=args.nes2net_se_ratio,
            Nes_ratio=args.nes2net_nes_ratio
        ).to(args.device)

    return feat_model


def gen_score(model, args, aam_W=None, aam_scale=None):
    need_cqcc = (args.model == 'xlsr-lfcc-cqcc-cgc-nes2net')
    test_set = atadd_eval_dataset(
        path_to_audio=args.eval_audio,
        audio_length=args.audio_len,
        precompute_cqcc=need_cqcc,
    )

    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=args.cuda
    )

    use_aam = aam_W is not None and aam_scale is not None
    if use_aam:
        print("Using AAM head for scoring (feats + AAM)")

    with torch.no_grad():
        with open(args.score_file, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(["name", "score"])

            for data_slice in tqdm(test_loader):
                if need_cqcc:
                    waveform, cqcc, filename = data_slice[0], data_slice[1], data_slice[2]
                    cqcc = cqcc.to(args.device, non_blocking=True)
                    waveform = waveform.to(args.device, non_blocking=True)
                    model_input = (waveform, cqcc)
                else:
                    waveform, filename = data_slice[0], data_slice[1]
                    waveform = waveform.to(args.device, non_blocking=True)
                    model_input = waveform

                feats, outputs = model(model_input)
                if use_aam:
                    x_norm = F.normalize(feats, dim=1)
                    W_norm = F.normalize(aam_W, dim=0)
                    logits = aam_scale * (x_norm @ W_norm)
                    scores = F.softmax(logits, dim=1)[:, 0].detach().cpu().numpy()
                else:
                    scores = F.softmax(outputs, dim=1)[:, 0].detach().cpu().numpy()

                for fn, score in zip(filename, scores):
                    audio_fn = fn.strip()
                    writer.writerow([audio_fn, float(score)])


if __name__ == "__main__":
    args = init()

    ckpt_path = os.path.join(args.model_path, "atadd_model.pt")
    checkpoint = torch.load(ckpt_path, map_location=args.device)

    print("Model:", args.model)
    feat_model = build_model(args)
    feat_model.load_state_dict(checkpoint)
    feat_model.eval()

    aam_W = None
    aam_scale = None
    aam_head_path = os.path.join(args.model_path, "aam_head.pt")
    if os.path.exists(aam_head_path):
        aam_state = torch.load(aam_head_path, map_location=args.device)
        aam_W = aam_state['W']
        aam_scale = getattr(args, 'aam_scale', 30.0)
        print(f"Loaded AAM head from {aam_head_path} (scale={aam_scale})")

    gen_score(feat_model, args, aam_W=aam_W, aam_scale=aam_scale)
    print(f"Done. Score file saved to: {args.score_file}")
