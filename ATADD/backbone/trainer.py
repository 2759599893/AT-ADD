import time
import numpy as np
import torch.optim as optim
import torch as th
import torch.nn.functional as F
from torch.optim.lr_scheduler import ReduceLROnPlateau

from conf import work_root, align_margin, align_weight, ortho_weight
from libs.eval_metrics import compute_eers, compute_eer
from libs.utils import get_logger
import torch.nn as nn
import os
from tqdm import tqdm
from sklearn.metrics import recall_score, f1_score, precision_score
from torch.utils.data import DataLoader, Subset # 新增导入

def load_obj(obj, device): #将数据从内存搬到显存
    """
    Offload tensor object in obj to cuda device
    """

    def cuda(obj):
        return obj.to(device) if isinstance(obj, th.Tensor) else obj

    if isinstance(obj, dict):
        return {key: load_obj(obj[key], device) for key in obj}
    elif isinstance(obj, list):
        return [load_obj(val, device) for val in obj]
    else:
        return cuda(obj)


class SimpleTimer(object):
    """
    A simple timer
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.start = time.time()

    def elapsed(self):
        return (time.time() - self.start) / 60


class Trainer(object):
    def __init__(self,
                 nnet,                # 模型对象 (神经网络)
                 checkpoint="checkpoint", # 模型保存的文件夹路径
                 gpuid=0,             # 使用哪个 GPU
                 optimizer_kwargs=None, # 优化器的超参数（如学习率等）
                 min_lr=0,            # 学习率下降的下限
                 patience=0,          # 学习率调度器的耐心值
                 factor=0.5,          # 学习率下降的倍数
                 resume=None,         # 断点续传的文件路径（.pt文件）
                 eval=None,           # 是否只进行验证模式的路径
                 test=None,           # 是否只进行测试模式的路径
                 cgc=False,           # 是否开启 CGC 训练模式
                 no_impr=5,           # 容忍多少个 epoch 没有提升
                 start_joint= 0):      # 从第几个 epoch 开始进入联合训练阶段
        if not th.cuda.is_available():
            raise RuntimeError("CUDA device unavailable...exist")
        if not isinstance(gpuid, tuple):
            gpuid = (gpuid, )

        self.device = f"cuda:{gpuid[0]}"
        self.eval = eval
        self.test = test
        self.cgc = cgc
        self.optimizer_kwargs = optimizer_kwargs
        self.gpuid = gpuid
        if checkpoint and not os.path.exists(checkpoint):
            os.makedirs(checkpoint)
        self.checkpoint = checkpoint
        self.logger = get_logger(
            os.path.join(checkpoint, "trainer.log"), file=True)


        self.cur_epoch = 0  # zero based
        self.no_impr = no_impr
        self.start_joint = start_joint
        # 下面是关于继续训练的代码，如果 resume 参数不为 None，就会尝试加载指定路径的模型权重和优化器状态，以继续之前的训练过程。
        if resume:
            if not os.path.exists(resume):
                raise FileNotFoundError(
                    f"Could not find resume checkpoint: {resume}"
                )

            self.logger.info(f"Loading checkpoint from {resume}")
            cpt = th.load(resume, map_location="cpu")
            self.cur_epoch = cpt["epoch"] + 1
            self.logger.info(f"Resume training from epoch {self.cur_epoch}")

            nnet.load_state_dict(cpt["model_state_dict"])
            self.nnet = nnet.to(self.device)

            # ===== optimizer =====
            self.optimizer = self.make_optimizer(self.nnet)
            if "optim_state_dict" in cpt:
                self.optimizer.load_state_dict(cpt["optim_state_dict"])
                self.logger.info("Optimizer state resumed.")
            else:
                self.logger.warning("No optimizer state found in checkpoint.")

        else:
            self.nnet = nnet.to(self.device)
            self.optimizer = self.make_optimizer(self.nnet)

        # 使用ReduceLROnPlateau，当监控指标不再提升时，自动降低学习率
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode="max",
            factor=factor,
            patience=patience,
            min_lr=min_lr)
        # 计算模型总参数量 (单位：百万 M)
        self.num_params = sum(
            [param.nelement() for param in nnet.parameters()]) / 10.0**6

        # logging
        self.logger.info("Model summary:\n{}".format(nnet))
        self.logger.info("Loading model to GPUs:{}, #param: {:.2f}M".format(
            gpuid, self.num_params))


    def make_optimizer(self, model):
        lr = self.optimizer_kwargs['lr_anti']
        params_groups = []

        # 1. 核心判断：如果不是 CGC 模式，才加入 aasist_original
        if not self.cgc:
            params_groups.append({"params": model.aasist_original.parameters(), "lr": lr})
        else:
            self.logger.info("检测到 CGC 模式：已从优化器中剔除 aasist_original 模块。")
        params_groups.extend([
            {"params": model.ssl_extractor.parameters(), "lr": lr},
            {"params": model.cgc_speech.parameters(), "lr": lr},
            {"params": model.cgc_env.parameters(), "lr": lr},
            {"params": model.aasist_speech.parameters(), "lr": lr},
            {"params": model.aasist_env.parameters(), "lr": lr},
        ])
        optimizer = optim.Adam(params_groups)
        return optimizer

    def save_checkpoint(self, best=True):
        cpt = {
            "epoch": self.cur_epoch,
            "model_state_dict": self.nnet.state_dict(),
            "optim_state_dict": self.optimizer.state_dict()
        }
        th.save(
            cpt,
            os.path.join(self.checkpoint,
                         "{0}.pt.tar".format("best_epoch"+str(self.cur_epoch) if best else "last")))


    def compute_loss(self, egs, jointed=False):
        raise NotImplementedError

    def only_eval(self, model_path, eval_loader):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model {model_path} not found")
        cpt = th.load(model_path, map_location="cpu")
        self.nnet.load_state_dict(cpt["model_state_dict"])
        self.logger.info(f"Loaded model from {model_path}, epoch {cpt['epoch']}")
        self.nnet.to(self.device)
        self.eval_fn(eval_loader, mode="eval")



    def train(self, data_loader, jointed, epoch, part_idx=None): # 增加 part_idx 用于显示
        self.logger.info("Set train mode...")
        self.nnet.train()

        all_stats = {}
        total_loss = 0.0
        i = 0
        desc = f"Train Epoch {epoch}"
        if part_idx is not None:
            desc += f" [Part {part_idx}/5]"

        for egs in tqdm(data_loader, desc=desc):
            egs = load_obj(egs, self.device)
            self.optimizer.zero_grad()
            loss, loss_dict = self.compute_loss(egs, jointed)
            loss.backward()
            self.optimizer.step()
            total_loss += loss.item()
            for key, value in loss_dict.items():
                if key not in all_stats:
                    all_stats[key] = 0.0
                all_stats[key] += value
            i += 1
        if i > 0:
            avg_stats = {k: v / i for k, v in all_stats.items()}
            avg_stats["total_loss"] = total_loss / i   # 平均总损失
        else:
            avg_stats = {"total_loss": 0.0}
        # 打印详细的 Log
        log_str = f"Epoch {epoch} " + (f"[Part {part_idx}] " if part_idx is not None else "")
        log_items = [f"{k}: {v:.4f}" for k, v in avg_stats.items()]
        self.logger.info(log_str + " | ".join(log_items))
        return avg_stats["total_loss"] # 返回总损失，供外部使用


    def eval_fn(self, data_loader, mode):
        self.logger.info(f"Mode start...")
        self.nnet.eval()

        label_map = {
          # (speech score, env score, original score)
            (-1,-1,-1):-1,
            (0, 0, 1): 0,
            (0, 1, 1): 0,
            (1, 0, 1): 0,
            (1, 1, 1): 0,
            (1, 1, 0): 1,
            (0, 1, 0): 2,
            (1, 0, 0): 3,
            (0, 0, 0): 4,
        }

        all_labels, all_preds, file = [], [], []
        original_scores, speech_scores, env_scores, all_labels_list = [], [], [], []

        with th.no_grad():
            for egs in tqdm(data_loader, desc=f"{mode}:"):
                egs = load_obj(egs, self.device)

                labels = egs["label"].cpu().numpy().tolist()
                true_labels = [label_map[tuple(lbl)] for lbl in labels]

                res = th.nn.parallel.data_parallel(self.nnet, egs, device_ids=self.gpuid)
                res_speech_score, res_env_score, res_speech, res_env, res_original_score, h_speech_, h_env_, h_speech, h_env = res

                speech_scores.append(res_speech_score.detach().cpu().numpy())
                env_scores.append(res_env_score.detach().cpu().numpy())
                original_scores.append(res_original_score.detach().cpu().numpy())
                all_labels_list.extend(labels)

                res_original = res_original_score.argmax(dim=1).cpu().numpy()
                res_speech_ = res_speech_score.argmax(dim=1).cpu().numpy()
                res_env_ = res_env_score.argmax(dim=1).cpu().numpy()

                pred_labels = [
                    label_map[( int(s), int(e), int(o))]
                    for s, e, o in zip( res_speech_, res_env_, res_original)
                ]

                file.extend(egs["file"])
                all_labels.extend(true_labels)
                all_preds.extend(pred_labels)


        speech_scores = np.vstack(speech_scores)
        env_scores = np.vstack(env_scores)
        original_scores = np.vstack(original_scores)
        speech_scores = speech_scores[:, 1]
        env_scores = env_scores[:, 1]
        original_scores = original_scores[:, 1]

        if all_labels[0] == -1:
            self.logger.info("==========Evaluation==========")
            res_path = f"{work_root}submission/"
            os.makedirs(res_path, exist_ok=True)
            with open(f"{res_path}prediction.txt", "w", encoding="utf-8") as f:
                for fname,speech_score, env_score, original_score, pred in zip(file,speech_scores, env_scores, original_scores,all_preds):
                    fname_only = os.path.basename(fname)
                    f.write(f"{fname_only}|{pred}|{original_score}|{speech_score}|{env_score}\n")
            import zipfile

            with zipfile.ZipFile(f"{res_path}prediction.txt.zip", "w", zipfile.ZIP_DEFLATED) as zf:
                zf.write(f"{res_path}prediction.txt", arcname="prediction.txt")

            self.logger.info(f"{res_path}prediction.txt and prediction.txt.zip saved, please upload prediction.txt.zip to codabench for scoring!")
            return


        # self.logger.info("==========test data===========")
        # for i1, i2, i3, i4, i5 in zip(all_res_original, all_res_speech, all_res_env, all_res_label, all_labels_logger):
        #     self.logger.info(f"original: {i1}, speech: {i2}, env: {i3}, pred_label: {i4}, true_label: {i5}")


        tmp = np.asarray(all_labels_list)
        speech_labels = tmp[:, 0]
        env_labels = tmp[:, 1]
        original_labels = tmp[:, 2]
        eer_speech = compute_eer(speech_scores, speech_labels)
        eer_env = compute_eer(env_scores, env_labels)
        if not self.cgc:
            eer_original = compute_eer(original_scores, original_labels)
            self.logger.info(f"{mode} Results - original_eer: {eer_original:.4f}, speech_eer: {eer_speech:.4f}, env_eer: {eer_env:.4f}")
        else:
            self.logger.info(f"{mode} Results - speech_eer: {eer_speech:.4f}, env_eer: {eer_env:.4f}")
        
        

        precision = precision_score(all_labels, all_preds, average='macro')
        recall = recall_score(all_labels, all_preds, average="macro")
        f1 = f1_score(all_labels, all_preds, average="macro")

        recall_per_class = recall_score(all_labels, all_preds, average=None)
        f1_per_class = f1_score(all_labels, all_preds, average=None)


        all_labels_arr = np.array(all_labels)
        all_preds_arr = np.array(all_preds)

        precision_per_class = []
        for cls in np.unique(all_labels_arr):
            pred_mask = (all_preds_arr == cls)
            if pred_mask.sum() == 0:
                precision_cls = 0.0
            else:
                precision_cls = (all_labels_arr[pred_mask] == cls).mean()
            precision_per_class.append(precision_cls)

        self.logger.info(f"{mode} Results - Precision: {precision:.4f}, Recall: {recall:.4f}, F1: {f1:.4f}")
        for i, (p, r, f) in enumerate(zip(precision_per_class, recall_per_class, f1_per_class)):
            self.logger.info(f"Class {i}: Precision={p:.4f}, Recall={r:.4f}, F1={f:.4f}")
        return precision,recall, f1



    def run(self, train_dataset, dev_loader, eval_loader, test_loader, num_epochs=50, 
            batch_size=16, num_workers=8, cgc=False):
        if self.eval is not None:
            self.logger.info("Set eval mode.")
            self.only_eval(self.eval, eval_loader)
            return

        if self.test is not None:
            self.logger.info("Set test mode.")
            self.only_eval(self.test, test_loader)
            return
        
        best_dev_f1 = 0.
        self.scheduler.best = best_dev_f1
        dataset_size = len(train_dataset)
        indices = np.arange(dataset_size)
        
        while self.cur_epoch < num_epochs:
            self.cur_epoch += 1
            # 1. 每一大轮开始前，重新全局打乱
            np.random.shuffle(indices)
            
            cur_lr = self.optimizer.param_groups[0]["lr"]
            self.logger.info(f"--- Epoch {self.cur_epoch} Start (LR: {cur_lr:.3e}) ---")

            # 2. “五分法”训练循环
            num_splits = 5
            split_size = dataset_size // num_splits
            
            epoch_total_loss = 0

            for part in range(num_splits):
                start_idx = part * split_size
                end_idx = (part + 1) * split_size if part < num_splits - 1 else dataset_size
                
                # 创建当前分片的 DataLoader
                subset_indices = indices[start_idx:end_idx]
                current_subset = Subset(train_dataset, subset_indices)
                current_loader = DataLoader(
                    current_subset, 
                    batch_size=batch_size, 
                    num_workers=num_workers, 
                    shuffle=True, 
                    pin_memory=True
                )

                # 执行训练，去掉中间验证
                loss = self.train(current_loader, self.cur_epoch >= self.start_joint, 
                                       epoch=self.cur_epoch, part_idx=part+1)
                
                epoch_total_loss += loss
                self.logger.info(f"Epoch {self.cur_epoch} | Part {part+1}/{num_splits} | Loss: {loss:.4f}")

            # 3. [关键修改]：在大轮次结束后，进行统一验证
            avg_epoch_loss = epoch_total_loss / num_splits
            self.logger.info(f"Finished Epoch {self.cur_epoch}. Average Loss: {avg_epoch_loss:.4f}")
            
            # 进行验证
            dev_res = self.eval_fn(dev_loader, mode='dev')
            # dev_res[2] 通常是 F1 Score 或 EER 相关指标
            self.scheduler.step(dev_res[2])
            # 4. 保存模型逻辑
            if dev_res[2] > best_dev_f1:
                best_dev_f1 = dev_res[2]
                self.logger.info(f"New Best Performance: {best_dev_f1:.4f}! Saving best model...")
                self.save_checkpoint(best=True)
            
            self.save_checkpoint(best=False) # 每一大轮存一个 last 模型
            self.logger.info(f"--- Epoch {self.cur_epoch} End ---\n")

        # 训练结束后进行最终评估
        self.eval_fn(eval_loader, mode='eval')
def compute_orthogonality_loss(h_speech, h_env):
    """
    h_speech: (B, T, D) or (B, D)
    h_env:    (B, T, D) or (B, D)

    return:
        scalar tensor
    """
    # 如果是时序特征，先沿时间维平均池化到 (B, D)
    if h_speech.dim() == 3:
        h_speech = h_speech.mean(dim=1)
    if h_env.dim() == 3:
        h_env = h_env.mean(dim=1)

    # L2 normalize
    h_speech = F.normalize(h_speech, p=2, dim=-1)
    h_env = F.normalize(h_env, p=2, dim=-1)

    # 每个样本的余弦相似度
    cos_sim = th.sum(h_speech * h_env, dim=-1)   # (B,)

    # 希望越接近 0 越好，所以平方
    loss = th.mean(cos_sim ** 2)
    return loss

class Trainer_All(Trainer):
    def __init__(self, *args, **kwargs):
        super(Trainer_All, self).__init__(*args, **kwargs)
        self.criterion = nn.MSELoss()

    def compute_loss(self, egs, jointed=False):
        # spks x n x S
        res = th.nn.parallel.data_parallel(self.nnet, egs, device_ids=self.gpuid)
        res_speech_, res_env_, res_speech, res_env, res_original, h_speech_, h_env_, h_speech, h_env = res
        # 2. 准备标签
        label_speech = egs['label'].T[0]
        label_env = egs['label'].T[1]
        label_original = egs['label'].T[2]

        device = label_original.device
        zero = th.tensor(0.0, device=device)

        # 3. 全局分类损失 (判断原始音频是 Real 还是 Fake)
        if not self.cgc:
            weights = th.tensor([0.2, 0.8], device=res_original.device, dtype=th.float32)
            L_cls_original = F.cross_entropy(res_original, label_original.long(), weight=weights)
        else:
            L_cls_original = th.tensor(0.0, device=label_original.device)
        
        # 4. 掩码处理 (只对虚假混合音频进行细粒度解耦检测，或者根据比赛设置处理)
        mask = (label_original == 0)
        mask_count = mask.sum().item()

        # -------------------------------------------------------
        # 分支 A：联合训练阶段 (Jointed = True)
        # 此时模型同时学习“全局检测”和“解耦后的子任务检测”
        # -------------------------------------------------------
        L_cls_speech_ = th.tensor(0.0, device=device)
        L_cls_env_ = th.tensor(0.0, device=device)
        L_cons_speech = th.tensor(0.0, device=device)
        L_cons_env = th.tensor(0.0, device=device)
        L_cons = th.tensor(0.0, device=device)
        L_ortho = th.tensor(0.0, device=device)

        L_cls_speech = th.tensor(0.0, device=device)
        L_cls_env = th.tensor(0.0, device=device)
        if jointed:
            if mask_count > 0:
                # [Class Loss] 判断解耦出来的“人声特征”和“环境特征”的真伪
                L_cls_speech_ = F.cross_entropy(res_speech_[mask], label_speech[mask].long())
                L_cls_env_ = F.cross_entropy(res_env_[mask], label_env[mask].long())

                # [ Hinged Feature Alignment Loss ] 使用余弦距离替代 MSE，并引入 Margin 防止过拟合教师
                s_s_norm = F.normalize(h_speech_[mask], p=2, dim=-1)
                t_s_norm = F.normalize(h_speech[mask].detach(), p=2, dim=-1)
                L_feat_speech = F.relu(1.0 - (s_s_norm * t_s_norm).sum(dim=-1) - align_margin).mean()
                
                s_e_norm = F.normalize(h_env_[mask], p=2, dim=-1)
                t_e_norm = F.normalize(h_env[mask].detach(), p=2, dim=-1)
                L_feat_env = F.relu(1.0 - (s_e_norm * t_e_norm).sum(dim=-1) - align_margin).mean()
                L_feat_align = L_feat_speech + L_feat_env

                # [Orthogonality Loss] 正交损失，余弦相似度的绝对值均值
                L_ortho = th.abs(F.cosine_similarity(h_speech_, h_env_, dim=-1)).mean()

                # 总 Loss 组合
                total_loss = L_cls_original + L_cls_speech_ + L_cls_env_ + align_weight * L_feat_align + ortho_weight * L_ortho
                loss_dict = {
                    "total": total_loss.item(),
                    "cls_original": L_cls_original.item(),
                    "cls_speech_decoupled": L_cls_speech_.item(),
                    "cls_env_decoupled": L_cls_env_.item(),
                    "align_speech": L_feat_speech.item(),
                    "align_env": L_feat_env.item(),
                    "align_total": L_feat_align.item(),
                    "ortho": L_ortho.item()
                }
            else:
                total_loss = L_cls_original
                loss_dict = {
                    "total": total_loss.item(),
                    "cls_original": L_cls_original.item(),
                    "cls_speech_decoupled": 0.0,
                    "cls_env_decoupled": 0.0,
                    "align_speech": 0.0,
                    "align_env": 0.0,
                    "align_total": 0.0,
                    "ortho": 0.0
                }
            return total_loss, loss_dict

        # -------------------------------------------------------
        # 分支 B：非联合训练阶段 (通常是热身阶段，只练参考音频路径)
        # -------------------------------------------------------
        else:
            if mask_count > 0:
                L_cls_speech = F.cross_entropy(res_speech[mask], label_speech[mask].long())
                L_cls_env = F.cross_entropy(res_env[mask], label_env[mask].long())
            total_loss = L_cls_original + L_cls_speech + L_cls_env
            loss_dict = {
                "total": total_loss.item(),
                "cls_original": L_cls_original.item(),
                "cls_speech_ref": L_cls_speech.item(),
                "cls_env_ref": L_cls_env.item()
            }
            return total_loss, loss_dict