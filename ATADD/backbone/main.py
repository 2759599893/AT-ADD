import pprint
import argparse
from trainer import Trainer_All
from libs.dataset import make_dataloader
from libs.utils import dump_json, get_logger
from model.model import Model

from conf import trainer_conf, train_data, dev_data, eval_data, checkpoint, epochs, batch_size, start_joint, test_data, \
    num_workers

logger = get_logger(__name__)


def run(args):
    gpuids = tuple(map(int, args.gpus.split(",")))

    nnet = Model(cgc=args.cgc)
    # nnet = ConvTasNet(**nnet_conf)
    trainer = Trainer_All(nnet,
                          gpuid=gpuids,
                          checkpoint=checkpoint,
                          resume=args.resume,
                          eval = args.eval,
                          test=args.test,
                          cgc=args.cgc,
                          **trainer_conf,
                          start_joint=start_joint)

    data_conf = {
        "train": train_data,
        "dev": dev_data,
        "eval": eval_data,
        "test": test_data
    }
    for conf, fname in zip([trainer_conf, data_conf],
                           ["mdl.json", "trainer.json", "data.json"]):
        dump_json(conf, checkpoint, fname)

    # 修改点：这里改为获取 dataset 对象，而不是 dataloader
    train_dataset = make_dataloader(train=True,
                                   data_kwargs=train_data,
                                   batch_size=batch_size,
                                   num_workers=num_workers,
                                   return_dataset=True,
                                   cgc=args.cgc)

    dev_loader = make_dataloader(train=False,
                                 data_kwargs=dev_data,
                                 batch_size=batch_size,
                                 num_workers=num_workers,
                                 cgc=args.cgc)

    eval_loader = make_dataloader(train=False,
                                 data_kwargs=eval_data,
                                 batch_size=batch_size,
                                 num_workers=num_workers,
                                 cgc=args.cgc)

    if test_data is not None:
        try:
            test_loader = make_dataloader(train=False,
                                        data_kwargs=test_data,
                                        batch_size=batch_size,
                                        num_workers=num_workers,
                                        cgc=args.cgc)
        except FileNotFoundError:
            logger.warning(f"Test set not found: {test_data}. Skip test.")
            test_loader = None
            
    # 修改点：传入 train_dataset，并额外传入 batch_size 和 num_workers
    trainer.run(train_dataset, dev_loader, eval_loader, test_loader, 
                num_epochs=epochs, 
                batch_size=batch_size, 
                num_workers=num_workers,
                cgc=args.cgc)


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=
        "Command to start ConvTasNet training, configured from conf.py",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--gpus",
                        type=str,
                        default="0",
                        help="Training on which GPUs "
                        "(one or more, egs: 0, \"0,1\")")

    parser.add_argument("--resume",
                        type=str,
                        default="",
                        help="Exist model to resume training from")
    parser.add_argument("--eval",
                        type=str,
                        default=None,
                        help="just eval best model")
    parser.add_argument("--test",
                        type=str,
                        default=None,
                        help="just eval best model")
    parser.add_argument("--cgc",
                        action="store_true",
                        help="just train cgc model")


    args = parser.parse_args()
    logger.info("Arguments in command:\n{}".format(pprint.pformat(vars(args))))

    run(args)
