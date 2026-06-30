import argparse

def initParams():
    parser = argparse.ArgumentParser(description="Configuration for the project")

    parser.add_argument('--seed', type=int, help="Random number seed for reproducibility", default=688)

    # Train & Dev Data folder prepare
    parser.add_argument("--atadd_t1_train_audio", type=str, help="Path to the training audio for ATADD T1 dataset",
                        default='/root/autodl-tmp/atadd/T1/train')
    parser.add_argument("--atadd_t1_train_label", type=str, help="Path to the training label for ATADD T1 dataset",
                        default="/root/autodl-tmp/atadd/T1/label/train.csv")
    parser.add_argument("--atadd_t1_dev_audio", type=str, help="Path to the development audio for ATADD T1 dataset",
                        default='/root/autodl-tmp/atadd/T1/dev')
    parser.add_argument("--atadd_t1_dev_label", type=str, help="Path to the development label for ATADD T1 dataset",
                        default="/root/autodl-tmp/atadd/T1/label/dev.csv")
    parser.add_argument("--atadd_t1_eval_audio", type=str, help="Path to the evaluation audio for ATADD T1 dataset",
                        default='/root/autodl-tmp/atadd/T1/eval_progress')


    parser.add_argument("--atadd_t2_train_audio", type=str, help="Path to the training audio for ATADD T2 dataset",
                        default='/root/autodl-tmp/atadd/T2/train')
    parser.add_argument("--atadd_t2_train_label", type=str, help="Path to the training label for ATADD T2 dataset",
                        default="/root/autodl-tmp/atadd/T2/label/train.csv")
    parser.add_argument("--atadd_t2_dev_audio", type=str, help="Path to the development audio for ATADD T2 dataset",
                        default='/root/autodl-tmp/atadd/T2/dev')
    parser.add_argument("--atadd_t2_dev_label", type=str, help="Path to the development label for ATADD T2 dataset",
                        default="/root/autodl-tmp/atadd/T2/label/dev.csv")
    parser.add_argument("--atadd_t2_eval_audio", type=str, help="Path to the evaluation audio for ATADD T2 dataset",
                        default='/root/autodl-tmp/atadd/T2/eval_progress')


    # SSL folder prepare
    parser.add_argument("--xlsr", default="/root/autodl-tmp/wav2vec2-xls-r-300m")
    parser.add_argument("--wavlm", default="/root/autodl-tmp/wavlm-large/")
    parser.add_argument("--mert", default="/root/autodl-tmp/MERT-300M/")

    parser.add_argument("-o", "--out_fold", type=str, help="output folder", required=False, default='./models/try/')

    # countermeasure
    parser.add_argument("--audio_len", type=int, help="raw waveform length", default=64600)
    parser.add_argument('-m', '--model', help='Model arch', default='pt-w2v2aasist',
                        choices=['specresnet', 'aasist', 'ft-w2v2aasist', 'fr-wavlmaasist', 'fr-mertaasist',
                                 'fr-w2v2aasist', 'ft-wavlmaasist', 'ft-mertaasist',
                                 'pt-w2v2aasist', 'wpt-w2v2aasist',
                                 'pt-wavlmaasist', 'wpt-wavlmaasist',
                                 'pt-mertaasist', 'wpt-mertaasist',
                                 'xlsr-nes2net', 'wavlm-nes2net',
                                 'xlsr-cgc-aasist', 'wavlm-cgc-aasist',
                                 'xlsr-cgc-nes2net', 'dualssl-cgc-nes2net',
                                 'xlsr-lfcc-cgc-nes2net',
                                 'xlsr-lfcc-mfcc-cgc-nes2net',
                                 'xlsr-lfcc-cqcc-cgc-nes2net',
                                 'xlsr-rawnet2-cgc-nes2net',
                                 'xlsr-rawnet3-cgc-nes2net',
                                 'xlsr-lfcc-cgc4-nes2net'])

    # pt
    parser.add_argument("--prompt_dim", type=int, help="prompt dim", default=1024)
    parser.add_argument("--num_prompt_tokens", type=int, help="audio dim", default=10)
    parser.add_argument("--pt_dropout", type=float, help="dropout", default=0.1)

    # wpt
    parser.add_argument("--num_wavelet_tokens", type=int, help="wavelet token", default=4)

    # Nes2Net arguments
    parser.add_argument('--nes2net_agg', type=str, default='SEA',
                        choices=['SEA', 'AttM', 'WeightedSum'],
                        help="Hidden state aggregation method for Nes2Net")
    parser.add_argument('--nes2net_dilation', type=int, default=1,
                        help="Dilation rate for Nes2Net Res2Net blocks")
    parser.add_argument('--nes2net_pool_func', type=str, default='mean',
                        choices=['mean', 'ASTP'],
                        help="Pooling function for Nes2Net backend")
    parser.add_argument('--nes2net_se_ratio', type=int, nargs='+', default=[1],
                        help="SE downsampling ratio in Nes2Net bottlenecks")
    parser.add_argument('--nes2net_nes_ratio', type=int, nargs='+', default=[8, 8],
                        help="Nes_ratio for Nes2Net, from outer to inner")

    # RawBoost augmentation
    parser.add_argument('--rawboost', action='store_true', default=False,
                        help="Enable RawBoost augmentation for better generalization")

    # AAM-Softmax loss
    parser.add_argument('--aam_margin', type=float, default=0.3,
                        help="Margin for AAM-Softmax loss")
    parser.add_argument('--aam_scale', type=float, default=30.0,
                        help="Scale for AAM-Softmax loss")

    return parser
