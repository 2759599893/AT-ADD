import torch
import torch.nn as nn
import torch.nn.functional as F
import argparse
import os
import sys
import json
import shutil
import numpy as np
from sklearn.metrics import f1_score

from utils import *
from model import *
from dataset import *
from CSAM import *
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler, Sampler
import torch.utils.data.sampler as torch_sampler
from backbone.rawaasist import *
from backbone.nes2net import Nes2Net
from collections import defaultdict
from tqdm import tqdm, trange
from exp.feature_extraction_exp import *
import eval_metrics as em
from feature_extraction import *
import config

torch.set_default_tensor_type(torch.FloatTensor)
torch.multiprocessing.set_start_method('spawn', force=True)


class AAMSoftmax(nn.Module):
    """Additive Angular Margin Softmax (ArcFace variant) for anti-spoofing."""
    def __init__(self, in_dim=160, n_classes=2, margin=0.3, scale=30.0):
        super().__init__()
        self.W = nn.Parameter(torch.FloatTensor(in_dim, n_classes))
        nn.init.xavier_normal_(self.W)
        self.margin = margin
        self.scale = scale

    def forward(self, x, labels=None):
        x_norm = F.normalize(x, dim=1)
        W_norm = F.normalize(self.W, dim=0)
        logits = self.scale * (x_norm @ W_norm)

        if labels is not None:
            one_hot = torch.zeros_like(logits)
            one_hot.scatter_(1, labels.view(-1, 1), 1.0)
            logits_m = logits - one_hot * self.margin
            loss = F.cross_entropy(logits_m, labels)
            return loss, logits
        else:
            return logits


def initParams():
    parser = config.initParams()

    # Training hyperparameters
    parser.add_argument('--num_epochs', type=int, default=20, help="Number of epochs for training")
    parser.add_argument('--batch_size', type=int, default=64, help="Mini batch size for training")
    parser.add_argument('--lr', type=float, default=0.0005, help="learning rate")
    parser.add_argument('--lr_decay', type=float, default=0.5, help="decay learning rate")
    parser.add_argument('--interval', type=int, default=4, help="interval to decay lr")
    parser.add_argument('--beta_1', type=float, default=0.9, help="bata_1 for Adam")
    parser.add_argument('--beta_2', type=float, default=0.999, help="beta_2 for Adam")
    parser.add_argument('--eps', type=float, default=1e-8, help="epsilon for Adam")
    parser.add_argument("--gpu", type=str, help="GPU index", default="7")
    parser.add_argument('--num_workers', type=int, default=8, help="number of workers")

    parser.add_argument('--train_task', type=str, default="atadd-track1",
                        choices=["atadd-track1", "atadd-track2"])
    parser.add_argument('--base_loss', type=str, default="ce", choices=["ce", "bce", "aam"],
                        help="use which loss for basic training")
    parser.add_argument('--continue_training', action='store_true',
                        help="continue training with trained model")

    parser.add_argument(
        '--save_best_by',
        type=str,
        default='eer',
        choices=['loss', 'eer', 'f1'],
        help='Metric used to save the best model: loss, eer, or f1'
    )

    # early stopping
    parser.add_argument('--early_stopping_patience', type=int, default=5,
                        help='Number of epochs with no improvement before stopping')
    parser.add_argument('--early_stopping_min_delta', type=float, default=0.0001,
                        help='Minimum change to qualify as improvement')

    # generalized strategy
    parser.add_argument('--SAM', type=bool, default=False, help="use SAM")
    parser.add_argument('--ASAM', type=bool, default=False, help="use ASAM")
    parser.add_argument('--CSAM', type=bool, default=False, help="use CSAM")

    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

    # Set seeds
    setup_seed(args.seed)

    if args.continue_training:
        pass
    else:
        if not os.path.exists(args.out_fold):
            os.makedirs(args.out_fold)
        else:
            shutil.rmtree(args.out_fold)
            os.mkdir(args.out_fold)

        if not os.path.exists(os.path.join(args.out_fold, 'checkpoint')):
            os.makedirs(os.path.join(args.out_fold, 'checkpoint'))
        else:
            shutil.rmtree(os.path.join(args.out_fold, 'checkpoint'))
            os.mkdir(os.path.join(args.out_fold, 'checkpoint'))

        with open(os.path.join(args.out_fold, 'args.json'), 'w') as file:
            json.dump(vars(args), file, indent=4)

        with open(os.path.join(args.out_fold, 'train_loss.log'), 'w') as file:
            file.write("epoch\tstep\ttrain_loss\n")

        with open(os.path.join(args.out_fold, 'dev_loss.log'), 'w') as file:
            file.write("epoch\tval_loss\tval_eer\tval_f1\n")

    args.cuda = torch.cuda.is_available()
    print('Cuda device available: ', args.cuda)
    args.device = torch.device("cuda" if args.cuda else "cpu")

    return args


def adjust_learning_rate(args, lr, optimizer, epoch_num):
    lr = lr * (args.lr_decay ** (epoch_num // args.interval))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def shuffle(feat, labels):
    shuffle_index = torch.randperm(labels.shape[0])
    feat = feat[shuffle_index]
    labels = labels[shuffle_index]
    return feat, labels


def train(args):
    torch.set_default_tensor_type(torch.FloatTensor)

    # initialize model
    # Conventional CM 
    if args.model == 'aasist':
        feat_model = Rawaasist().to(args.device)
    if args.model == 'specresnet':
        feat_model = ResNet18ForAudio().to(args.device)
    #❄️ FR SSL-based CM
    if args.model == 'fr-w2v2aasist':
        feat_model = XLSRAASIST(model_dir=args.xlsr).to(args.device)
    if args.model == 'fr-wavlmaasist':
        feat_model = WAVLMAASIST(model_dir=args.wavlm).to(args.device)
    if args.model == 'fr-mertaasist':
        feat_model = MERTAASIST(model_dir=args.mert).to(args.device)
    #🔥 FT-SSL-based CM
    if args.model == 'ft-w2v2aasist':
        feat_model = XLSRAASIST(model_dir=args.xlsr, freeze=False).to(args.device)
    if args.model == 'ft-wavlmaasist':
        feat_model = WAVLMAASIST(model_dir=args.wavlm, freeze=False).to(args.device)
    if args.model == 'ft-mertaasist':
        feat_model = MERTAASIST(model_dir=args.mert, freeze=False).to(args.device)
    #🔥 WPT-SSL-based CM 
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
            freeze=True,
            agg=args.nes2net_agg,
            dilation=args.nes2net_dilation,
            pool_func=args.nes2net_pool_func,
            SE_ratio=args.nes2net_se_ratio,
            Nes_ratio=args.nes2net_nes_ratio
        ).to(args.device)
    if args.model == 'wavlm-nes2net':
        feat_model = Nes2Net(
            model_dir=args.wavlm,
            freeze=True,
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

    # Prepare loss criterion (must be created before optimizer for AAM params)
    if args.train_task == "atadd-track1":
        weight = torch.FloatTensor([4, 1]).to(args.device)
    elif args.train_task == "atadd-track2":
        weight = torch.FloatTensor([3.5, 1]).to(args.device)

    print(f"Using class weight: {weight.tolist()}")

    if args.base_loss == "ce":
        criterion = nn.CrossEntropyLoss(weight=weight)
    elif args.base_loss == "bce":
        criterion = nn.BCEWithLogitsLoss()
    elif args.base_loss == "aam":
        criterion = AAMSoftmax(
            in_dim=160,
            margin=args.aam_margin,
            scale=args.aam_scale
        ).to(args.device)

    # Collect all trainable parameters (including AAM head if used)
    model_params = list(feat_model.parameters())
    if args.base_loss == "aam":
        model_params += list(criterion.parameters())

    feat_optimizer = torch.optim.Adam(
        model_params,
        lr=args.lr,
        betas=(args.beta_1, args.beta_2),
        eps=args.eps,
        weight_decay=0.0005
    )

    if args.SAM or args.CSAM:
        base_optimizer = torch.optim.Adam
        feat_optimizer = SAM(
            model_params,
            base_optimizer,
            lr=args.lr,
            betas=(args.beta_1, args.beta_2),
            weight_decay=0.0005
        )

    need_cqcc = (args.model == 'xlsr-lfcc-cqcc-cgc-nes2net')

    if args.train_task == "atadd-track1":
        atadd_t1_trainset = atadd_dataset(
            args.atadd_t1_train_audio,
            args.atadd_t1_train_label,
            audio_length=args.audio_len,
            rawboost=args.rawboost,
            precompute_cqcc=need_cqcc,
        )
        atadd_t1_devset = atadd_dataset(
            args.atadd_t1_dev_audio,
            args.atadd_t1_dev_label,
            audio_length=args.audio_len,
            precompute_cqcc=need_cqcc,
        )
        train_set = [atadd_t1_trainset]
        dev_set = [atadd_t1_devset]

    if args.train_task == "atadd-track2":
        atadd_t2_trainset = atadd_dataset(
            args.atadd_t2_train_audio,
            args.atadd_t2_train_label,
            audio_length=args.audio_len,
            rawboost=args.rawboost
        )
        atadd_t2_devset = atadd_dataset(
            args.atadd_t2_dev_audio,
            args.atadd_t2_dev_label,
            audio_length=args.audio_len
        )
        train_set = [atadd_t2_trainset]
        dev_set = [atadd_t2_devset]

    for dataset in train_set:
        print(len(dataset), f"Dataset {dataset} length")
        assert len(dataset) > 0, f"Dataset {dataset} is empty. Please check the dataset loading process."
    for dataset in dev_set:
        print(len(dataset), f"Dataset {dataset} length")
        assert len(dataset) > 0, f"Dataset {dataset} is empty. Please check the dataset loading process."

    training_set = ConcatDataset(train_set)
    validation_set = ConcatDataset(dev_set)

    trainOriDataLoader = DataLoader(
        training_set,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=args.num_workers,
        sampler=torch_sampler.SubsetRandomSampler(range(len(training_set))),
        pin_memory=args.cuda
    )

    valOriDataLoader = DataLoader(
        validation_set,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=args.num_workers,
        sampler=torch_sampler.SubsetRandomSampler(range(len(validation_set))),
        pin_memory=args.cuda
    )

    trainOri_flow = iter(trainOriDataLoader)
    valOri_flow = iter(valOriDataLoader)

    print(f"Best model will be saved by: {args.save_best_by}")

    prev_loss = float("inf")
    prev_eer = float("inf")
    prev_f1 = -float("inf")
    monitor_loss = 'base_loss'
    current_lr = args.lr
    epochs_without_improvement = 0

    epoch_bar = tqdm(
        range(args.num_epochs),
        desc=f"{args.model}",
        bar_format='{desc} |{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}] {postfix}',
        ncols=120,
        miniters=1,
        file=sys.stdout,
    )

    for epoch_num in epoch_bar:
        feat_model.train()
        trainlossDict = defaultdict(list)
        devlossDict = defaultdict(list)

        adjust_learning_rate(args, args.lr, feat_optimizer, epoch_num)
        current_lr = feat_optimizer.param_groups[0]['lr']
        epoch_bar.set_postfix({
            'lr': f'{current_lr:.2e}',
            'best': f'{prev_loss:.4f}' if args.save_best_by == 'loss' else
                    f'{prev_eer:.4f}' if args.save_best_by == 'eer' else
                    f'{prev_f1:.4f}'
        })

        train_bar = trange(
            0, len(trainOriDataLoader),
            total=len(trainOriDataLoader), initial=0,
            desc='Train', leave=False,
            ncols=100, miniters=10,
            file=sys.stdout,
        )

        for i in train_bar:
            try:
                batch = next(trainOri_flow)
            except StopIteration:
                trainOri_flow = iter(trainOriDataLoader)
                batch = next(trainOri_flow)

            if need_cqcc:
                feat, cqcc, audio_fn, labels = batch
                cqcc = cqcc.to(args.device, non_blocking=True)
                model_input = (feat.to(args.device, non_blocking=True), cqcc)
            else:
                feat, audio_fn, labels = batch
                model_input = feat.to(args.device, non_blocking=True)

            labels = labels.to(args.device, non_blocking=True)

            if args.SAM or args.ASAM or args.CSAM:
                enable_running_stats(feat_model)
                feats, feat_outputs = feat_model(model_input)
                if args.base_loss == "aam":
                    feat_loss, _ = criterion(feats, labels)
                else:
                    feat_loss = criterion(feat_outputs, labels)
                feat_loss.mean().backward()
                feat_optimizer.first_step(zero_grad=True)

                disable_running_stats(feat_model)
                feats, feat_outputs = feat_model(model_input)
                if args.base_loss == "aam":
                    feat_loss, _ = criterion(feats, labels)
                else:
                    feat_loss = criterion(feat_outputs, labels)
                feat_loss.mean().backward()
                feat_optimizer.second_step(zero_grad=True)

            else:
                feat_optimizer.zero_grad()
                feats, feat_outputs = feat_model(model_input)
                if args.base_loss == "aam":
                    feat_loss, _ = criterion(feats, labels)
                else:
                    feat_loss = criterion(feat_outputs, labels)
                feat_loss.backward()
                feat_optimizer.step()

            trainlossDict['base_loss'].append(feat_loss.item())
            train_bar.set_postfix(loss=f'{feat_loss.item():.5f}')

            with open(os.path.join(args.out_fold, "train_loss.log"), "a") as log:
                log.write(
                    str(epoch_num) + "\t" +
                    str(i) + "\t" +
                    str(trainlossDict[monitor_loss][-1]) + "\n"
                )

        feat_model.eval()
        with torch.no_grad():
            ip1_loader, tag_loader, idx_loader, score_loader, pred_loader = [], [], [], [], []

            val_bar = trange(
                0, len(valOriDataLoader),
                total=len(valOriDataLoader), initial=0,
                desc='Val  ', leave=False,
                ncols=100, miniters=10,
                file=sys.stdout,
            )

            for i in val_bar:
                try:
                    v_batch = next(valOri_flow)
                except StopIteration:
                    valOri_flow = iter(valOriDataLoader)
                    v_batch = next(valOri_flow)

                if need_cqcc:
                    feat, cqcc, audio_fn, labels = v_batch
                    cqcc = cqcc.to(args.device, non_blocking=True)
                    v_input = (feat.to(args.device, non_blocking=True), cqcc)
                else:
                    feat, audio_fn, labels = v_batch
                    v_input = feat.to(args.device, non_blocking=True)

                labels = labels.to(args.device, non_blocking=True)

                feats, feat_outputs = feat_model(v_input)

                if args.base_loss == "bce":
                    feat_loss = criterion(feat_outputs, labels.unsqueeze(1).float())
                    score = torch.sigmoid(feat_outputs[:, 0])
                    pred = torch.where(score >= 0.5,
                                       torch.zeros_like(labels),
                                       torch.ones_like(labels))
                elif args.base_loss == "aam":
                    feat_loss, logits = criterion(feats, labels)
                    prob = F.softmax(logits, dim=1)
                    score = prob[:, 0]
                    pred = torch.where(score >= 0.5,
                                       torch.zeros_like(labels),
                                       torch.ones_like(labels))
                else:
                    feat_loss = criterion(feat_outputs, labels)
                    prob = F.softmax(feat_outputs, dim=1)
                    score = prob[:, 0]
                    pred = torch.where(score >= 0.5,
                                       torch.zeros_like(labels),
                                       torch.ones_like(labels))

                ip1_loader.append(feats)
                idx_loader.append(labels)
                pred_loader.append(pred)
                devlossDict["base_loss"].append(feat_loss.item())
                score_loader.append(score)

                val_bar.set_postfix(loss=f'{feat_loss.item():.5f}')


            valLoss = np.nanmean(devlossDict[monitor_loss])
            scores = torch.cat(score_loader, 0).data.cpu().numpy()
            labels = torch.cat(idx_loader, 0).data.cpu().numpy()
            preds = torch.cat(pred_loader, 0).data.cpu().numpy()

            val_eer = em.compute_eer(scores[labels == 0], scores[labels == 1])[0]
            val_f1 = f1_score(labels, preds, average='macro')

            with open(os.path.join(args.out_fold, "dev_loss.log"), "a") as log:
                log.write(
                    str(epoch_num) + "\t" +
                    str(valLoss) + "\t" +
                    str(val_eer) + "\t" +
                    str(val_f1) + "\n"
                )

            epoch_bar.set_postfix({
                'lr': f'{current_lr:.2e}',
                'tr_loss': f'{np.mean(trainlossDict[monitor_loss]):.4f}',
                'val_loss': f'{valLoss:.4f}',
                'EER': f'{val_eer:.4f}',
                'F1': f'{val_f1:.4f}',
                'best': f'{prev_loss:.4f}' if args.save_best_by == 'loss' else
                        f'{prev_eer:.4f}' if args.save_best_by == 'eer' else
                        f'{prev_f1:.4f}'
            })

        if (epoch_num + 1) % 5 == 0:
            torch.save(
                feat_model.state_dict(),
                os.path.join(args.out_fold, 'checkpoint', 'atadd_model_%d.pt' % (epoch_num + 1))
            )
            if args.base_loss == "aam":
                torch.save(
                    criterion.state_dict(),
                    os.path.join(args.out_fold, 'checkpoint', 'aam_head_%d.pt' % (epoch_num + 1))
                )

        save_flag = False

        if args.save_best_by == "loss":
            if valLoss < prev_loss - args.early_stopping_min_delta:
                prev_loss = valLoss
                save_flag = True

        elif args.save_best_by == "eer":
            if val_eer < prev_eer - args.early_stopping_min_delta:
                prev_eer = val_eer
                save_flag = True

        elif args.save_best_by == "f1":
            if val_f1 > prev_f1 + args.early_stopping_min_delta:
                prev_f1 = val_f1
                save_flag = True

        if save_flag:
            epochs_without_improvement = 0
            torch.save(
                feat_model.state_dict(),
                os.path.join(args.out_fold, 'atadd_model.pt')
            )
            if args.base_loss == "aam":
                torch.save(
                    criterion.state_dict(),
                    os.path.join(args.out_fold, 'aam_head.pt')
                )
            tqdm.write(
                f"  [Best] {args.save_best_by}: "
                f"{'loss=' + f'{valLoss:.4f}' if args.save_best_by == 'loss' else ''}"
                f"{'EER=' + f'{val_eer:.4f}' if args.save_best_by == 'eer' else ''}"
                f"{'F1=' + f'{val_f1:.4f}' if args.save_best_by == 'f1' else ''}"
                f" @ epoch {epoch_num}"
            )
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= args.early_stopping_patience:
            epoch_bar.close()
            tqdm.write(
                f"  Early stopping triggered after {epoch_num + 1} epochs "
                f"({args.early_stopping_patience} epochs without improvement)"
            )
            break

    return feat_model


if __name__ == "__main__":
    args = initParams()
    train(args)
