# The code is modified from domainbed.scripts.train

import argparse
from argparse import Namespace
import collections
import json
import math
import os
import random
import sys
import time
import uuid
from itertools import chain
import itertools
import copy

import numpy as np
import PIL
import torch
import torchvision
import torch.utils.data

from domainbed import datasets
from domainbed import hparams_registry
from domainbed import algorithms
from domainbed.lib import misc
from domainbed.lib.fast_data_loader import InfiniteDataLoader, FastDataLoader, DataParallelPassthrough
from domainbed import model_selection
from domainbed.lib.query import Q
from domainbed import adapt_algorithms
import itertools

import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, roc_auc_score, f1_score, recall_score, roc_curve, accuracy_score


class Dataset:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        
    def __len__(self):
        return len(self.x)
    
    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]
    

def generate_featurelized_loader(loader, network, classifier, batch_size=32):
    """
    The classifier adaptation does not need to repeat the heavy forward path, 
    We speeded up the experiments by converting the observations into representations. 
    """
    z_list = []
    y_list = []
    p_list = []
    network.eval()
    classifier.eval()
    for x, y in loader:
        x = x.to(device)
        z = network(x)
        p = classifier(z)
        
        z_list.append(z.detach().cpu())
        y_list.append(y.detach().cpu())
        p_list.append(p.detach().cpu())
        # p_list.append(p.argmax(1).float().cpu().detach())
    network.train()
    classifier.train()
    z = torch.cat(z_list)
    y = torch.cat(y_list)
    p = torch.cat(p_list)
    ent = softmax_entropy(p)
    py = p.argmax(1).float().cpu().detach()
    dataset1, dataset2 = Dataset(z, y), Dataset(z, py)
    loader1 = torch.utils.data.DataLoader(dataset1, batch_size=batch_size, shuffle=False, drop_last=True)
    loader2 = torch.utils.data.DataLoader(dataset2, batch_size=batch_size, shuffle=False, drop_last=True)
    return loader1, loader2, ent, z, y


def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


def accuracy_ent(network, loader, weights, device, adapt=False):
    correct = 0
    total = 0
    weights_offset = 0
    ent = 0

    network.eval()
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            if adapt is None:
                p = network(x)
            else:
                p = network(x, adapt)
            if weights is None:
                batch_weights = torch.ones(len(x))
            else:
                batch_weights = weights[weights_offset: weights_offset + len(x)]
                weights_offset += len(x)
            batch_weights = batch_weights.to(device)
            if p.size(1) == 1:
                correct += (p.gt(0).eq(y).float() * batch_weights.view(-1, 1)).sum().item()
            else:
                correct += (p.argmax(1).eq(y).float() * batch_weights).sum().item()
            total += batch_weights.sum().item()
            ent += softmax_entropy(p).sum().item()
    network.train()

    return correct / total, ent / total

def evaluate_metrics(network, loader, weights, device, adapt=False, sp_target=0.75):
    network.eval()
    y_true, y_prob = [], []
    total_ent = 0.0
    total_samples = 0
    weights_offset = 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = network(x, adapt) if adapt is not None else network(x)

            # 计算 entropy
            ent_batch = softmax_entropy(logits)
            if weights is None:
                batch_w = torch.ones_like(ent_batch)
            else:
                batch_w = weights[weights_offset: weights_offset + x.size(0)].to(device)
                weights_offset += x.size(0)

            total_ent += (ent_batch * batch_w).sum().item()
            total_samples += batch_w.sum().item()

            # 收集概率与标签（计算其余指标用）
            probs = F.softmax(logits, dim=1)[:, 1].cpu().numpy()
            y_true.extend(y.cpu().numpy())
            y_prob.extend(probs)

    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    # ---------- 指标 ----------
    auc = roc_auc_score(y_true, y_prob)

    # 找阈值使 SP ≤ 0.75 且最接近 0.75
    # 预测标签
    # Compute ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    # Determine fpr target
    fpr_target = 1 - sp_target
    # Find indices where fpr >= fpr_target
    valid_idxs = np.where(fpr >= fpr_target)[0]
    if valid_idxs.size > 0:
        # pick the minimum fpr among these
        idx = valid_idxs[np.argmin(fpr[valid_idxs])]
    else:
        # fallback to closest fpr
        idx = np.argmin(np.abs(fpr - fpr_target))

    thr = thresholds[idx]
    # Make predictions with chosen threshold
    y_pred = (y_prob >= thr).astype(int)
    acc = accuracy_score(y_true, y_pred)
    f1  = f1_score(y_true, y_pred)
    
    # 计算 SE（灵敏度）和 SP（特异度）
    cm = confusion_matrix(y_true, y_pred, labels=[0,1])
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        se = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # Sensitivity
        sp = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # Specificity
    else:
        se, sp = 0.0, 0.0  # 保险处理，避免报错

    network.train()
    return {
        'acc': 100*acc,
        'se': 100*se,
        'sp': 100*sp,
        'f1': 100*f1,
        'auc': 100*auc,
        'ent': total_ent / total_samples,   # 仅保留 entropy
        'y_prob': y_prob,
        'y_true': y_true,
        'threshold': thr
    }

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Domain generalization')
    parser.add_argument('--input_dir', type=str, default='sweep_drm/880c3514b40d0a15759a09b3741697b0')
    parser.add_argument('--adapt_algorithm', type=str, default="DRM")
    parser.add_argument('--test_valid', type=str, default='0')
    args_in = parser.parse_args()

    epochs_path = os.path.join(args_in.input_dir, 'results.jsonl')
    records = []
    with open(epochs_path, 'r') as f:
        for line in f:
            records.append(json.loads(line[:-1]))
    records = Q(records)
    r = records[0]
    args = Namespace(**r['args'])
    args.input_dir = args_in.input_dir

    if '-' in args_in.adapt_algorithm:
        args.adapt_algorithm, test_batch_size = args_in.adapt_algorithm.split('-')
        args.test_batch_size = int(test_batch_size)
    else:
        args.adapt_algorithm = args_in.adapt_algorithm
        args.test_batch_size = 32  # default

    args.output_dir = args.input_dir
    
    alg_name = args_in.adapt_algorithm
    
    valid = "test" if int(args_in.test_valid) > 0 else "train"
    ckpt_name = "OOD_best.pkl" if int(args_in.test_valid) > 0 else "IID_best.pkl"
    print(valid, ckpt_name)

    if args.adapt_algorithm in['T3A', 'TentPreBN', 'TentClf', 'PLClf', 'DRM', 'AdaNPC', 'AdaNPCBN', "AdaNPCPLATA", 'AdaNPCOri', 'TAST']:
        use_featurer_cache = True
    else:
        use_featurer_cache = False
    if os.path.exists(os.path.join(args.output_dir, 'done_{}'.format(alg_name))):
        print("{} has already excecuted".format(alg_name))

    # If we ever want to implement checkpointing, just persist these values
    # every once in a while, and then load them from disk here.
    algorithm_dict = None
    # os.makedirs(args.output_dir, exist_ok=True)
    sys.stdout = misc.Tee(os.path.join(args.output_dir, 'out_{}.txt'.format(alg_name)))
    sys.stderr = misc.Tee(os.path.join(args.output_dir, 'err_{}.txt'.format(alg_name)))

    print("Environment:")
    print("\tPython: {}".format(sys.version.split(" ")[0]))
    print("\tPyTorch: {}".format(torch.__version__))
    print("\tTorchvision: {}".format(torchvision.__version__))
    print("\tCUDA: {}".format(torch.version.cuda))
    print("\tCUDNN: {}".format(torch.backends.cudnn.version()))
    print("\tNumPy: {}".format(np.__version__))
    print("\tPIL: {}".format(PIL.__version__))

    print('Args:')
    for k, v in sorted(vars(args).items()):
        print('\t{}: {}'.format(k, v))

    if args.hparams_seed == 0:
        hparams = hparams_registry.default_hparams(args.algorithm, args.dataset)
    else:
        hparams = hparams_registry.random_hparams(args.algorithm, args.dataset,
            misc.seed_hash(args.hparams_seed, args.trial_seed))
    if args.hparams:
        hparams.update(json.loads(args.hparams))

    print('HParams:')
    for k, v in sorted(hparams.items()):
        print('\t{}: {}'.format(k, v))

    assert os.path.exists(os.path.join(args.output_dir, 'done'))
    assert os.path.exists(os.path.join(args.output_dir, 'IID_best.pkl'))  # IID_best is produced by train.py

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    if torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    if args.dataset in vars(datasets):
        dataset = vars(datasets)[args.dataset](args.data_dir,
            args.test_envs, hparams)
    else:
        raise NotImplementedError

    # Split each env into an 'in-split' and an 'out-split'. We'll train on
    # each in-split except the test envs, and evaluate on all splits.
    
    # To allow unsupervised domain adaptation experiments, we split each test
    # env into 'in-split', 'uda-split' and 'out-split'. The 'in-split' is used
    # by collect_results.py to compute classification accuracies.  The
    # 'out-split' is used by the Oracle model selectino method. The unlabeled
    # samples in 'uda-split' are passed to the algorithm at training time if
    # args.task == "domain_adaptation". If we are interested in comparing
    # domain generalization and domain adaptation results, then domain
    # generalization algorithms should create the same 'uda-splits', which will
    # be discared at training.
    in_splits = []
    out_splits = []
    uda_splits = []
    for env_i, env in enumerate(dataset):
        uda = []
        out, in_ = misc.split_dataset(env,
            int(len(env)*args.holdout_fraction),
            misc.seed_hash(args.trial_seed, env_i))

        if env_i in args.test_envs:
            uda, in_ = misc.split_dataset(in_,
                int(len(in_)*args.uda_holdout_fraction),
                misc.seed_hash(args.trial_seed, env_i))

        if hparams['class_balanced']:
            in_weights = misc.make_weights_for_balanced_classes(in_)
            out_weights = misc.make_weights_for_balanced_classes(out)
            if uda is not None:
                uda_weights = misc.make_weights_for_balanced_classes(uda)
        else:
            in_weights, out_weights, uda_weights = None, None, None
        in_splits.append((in_, in_weights))
        out_splits.append((out, out_weights))
        if len(uda):
            uda_splits.append((uda, uda_weights))

    # Use out splits as training data (to fair comparison with train.py)
    train_loaders = [FastDataLoader(
        dataset=env,
        batch_size=hparams['batch_size'],
        num_workers=dataset.N_WORKERS)
        for i, (env, env_weights) in enumerate(out_splits)
        if i in args.test_envs]
    
    uda_loaders = [InfiniteDataLoader(
        dataset=env,
        weights=env_weights,
        batch_size=hparams['batch_size'],
        num_workers=dataset.N_WORKERS)
        for i, (env, env_weights) in enumerate(uda_splits)
        if i in args.test_envs]

    eval_loaders = [FastDataLoader(
        dataset=env,
        batch_size=args.test_batch_size,
        num_workers=dataset.N_WORKERS)
        for env, _ in (in_splits + out_splits + uda_splits)]
    eval_weights = [None for _, weights in (in_splits + out_splits + uda_splits)]
    eval_loader_names = ['env{}_in'.format(i)
        for i in range(len(in_splits))]
    eval_loader_names += ['env{}_out'.format(i)
        for i in range(len(out_splits))]
    eval_loader_names += ['env{}_uda'.format(i)
        for i in range(len(uda_splits))]

    algorithm_class = algorithms.get_algorithm_class(args.algorithm)
    algorithm = algorithm_class(dataset.input_shape, dataset.num_classes,
        len(dataset) - len(args.test_envs), hparams)

    # print("🔍 Model structure:")
    # for name, module in algorithm.named_modules():
    #     print(f"  {name}: {module.__class__.__name__}")

    if algorithm_dict is not None:
        algorithm.load_state_dict(algorithm_dict)

    algorithm.to(device)
    if hasattr(algorithm, 'network'):
        algorithm.network = DataParallelPassthrough(algorithm.network)
    else:
        for m in algorithm.children():
            m = DataParallelPassthrough(m)

    train_minibatches_iterator = zip(*train_loaders)
    uda_minibatches_iterator = zip(*uda_loaders)
    checkpoint_vals = collections.defaultdict(lambda: [])

    # load trained model
    ckpt = torch.load(os.path.join(args.output_dir, 'IID_best.pkl'))
    algorithm_dict = ckpt['model_dict']
    if algorithm_dict is not None:
        algorithm.load_state_dict(algorithm_dict)

    last_results_keys = None
    adapt_algorithm_class = adapt_algorithms.get_algorithm_class(
        args.adapt_algorithm)
    if 'AdaNPC' in args.adapt_algorithm:
        adapt_hparams = {
            'beta': 0.1,
            'k': 10,
            # 'eps': 0.9,
            'temperature': 0.1,
        }
        adapted_algorithm = adapt_algorithm_class(dataset.input_shape, dataset.num_classes,
            len(dataset) - len(args.test_envs), adapt_hparams, algorithm
        )
        adapted_algorithm.to(device)
    # # Evaluate base model
    print("Base model's results")
    results = {}
    evals = zip(eval_loader_names, eval_loaders, eval_weights)
    for name, loader, weights in evals:
        # acc, ent = accuracy_ent(algorithm, loader, weights, device, adapt=None)
        # results[name+'_acc'] = acc  
        # results[name+'_ent'] = ent
        metrics = evaluate_metrics(algorithm, loader, weights, device, adapt=None)

        results[name + '_acc']  = metrics['acc']
        results[name + '_se']   = metrics['se']
        results[name + '_sp']   = metrics['sp']
        results[name + '_f1']   = metrics['f1']
        results[name + '_auc']  = metrics['auc']
        results[name + '_ent']  = metrics['ent']   # 只保留 entropy

    results_keys = sorted(results.keys())
    misc.print_row(results_keys, colwidth=12)
    misc.print_row([results[key] for key in results_keys], colwidth=12)
    # exit()
    print("\nAfter {}".format(alg_name))
    # Cache the inference results
    if use_featurer_cache:
        original_evals = zip(eval_loader_names, eval_loaders, eval_weights)
        loaders = []
        for name, loader, weights in original_evals:
            if args.algorithm == 'DRM':
                algorithm.classifier = algorithm.classifier_list[-1]
            # loloader1 Dataset(z, y), loader2 Dataset(z, py)
            loader1, loader2, ent, z, y = generate_featurelized_loader(loader, network=algorithm.featurizer, classifier=algorithm.classifier, batch_size=32)
            if 'AdaNPC' in args.adapt_algorithm and str(args.test_envs[0]) not in name:
                adapted_algorithm.classifier.extend_test(z.to(device), y.to(device))
            loaders.append((name, loader1, weights))
        if 'AdaNPC' in args.adapt_algorithm:
            adapted_algorithm.classifier.queue_size = adapted_algorithm.classifier.memory.shape[0]
    else:
        loaders = zip(eval_loader_names, eval_loaders, eval_weights)
    
    evals = []
    for name, loader, weights in loaders:
        if name in ['env{}_in'.format(i) for i in args.test_envs]:
            train_loader = (name, loader, weights)
        elif name in ['env{}_out'.format(i) for i in args.test_envs]:
            evals.append((name, loader, weights))
    
    if args.adapt_algorithm in ['T3A']:
        adapt_hparams_dict = {
            'filter_K': [1, 5, 20, 50, 100, -1], 
        }
    elif args.adapt_algorithm == 'ReCAP':
        adapt_hparams_dict = {
            'alpha': [0.1, 1.0],   
            "lr": [1e-4, 5e-4, 1e-3],                # 学习率不宜过大
            "weight_decay": [0.0, 1e-4],             # 可选加权正则
            "batch_size": [1, 32],               # 小 batch 提高稳定性
            "adapt_steps": [1, 2, 3],                   # 少步数快速适应
            "plpd_threshold": [0.1, 0.2, 0.3, 0.5],     # PLPD 选择阈值
            "weight_reg": [0.1, 0.5, 1.0],           # 权重正则项
            "reweight_threshold": [2.0, 3.0, 4.0],   # 重加权 σ 限制
            "weight_tau": [1.0, 1.2, 1.5]            # 温度调节项
        }
    elif args.adapt_algorithm == 'EATA':
        adapt_hparams_dict = {
            "lr": [1e-3, 5e-4],  # 学习率适中，太大会扰乱 BN 参数，太小收敛慢
            "weight_decay": [0.0, 1e-4],  # EATA 不太依赖正则，但在部分数据集中有益
            "batch_size": [32],  # 尽量和训练时一致
            "adapt_steps": [1, 3],  # 1 步收敛快，3 步适应能力强
            "e_margin": [0.5, 1.0],  # 熵边界，越小越严格地过滤异常样本
            "d_margin": [0.01, 0.05],  # 动量距离门限，越小越敏感
            "fisher_alpha": [1000.0, 2000.0, 5000.0],  # FIM 缩放因子，越大越稳重，越小越灵活
            "episodic": [True],  # 建议默认 True，便于 reset（可适配任务切换）
        }
    elif args.adapt_algorithm in ['TentFull', 'TentPreBN', 'TentClf', 'TentNorm']:
        adapt_hparams_dict = {
            'alpha': [0.1, 1.0, 10.0],
            'gamma': [1, 3]
        }
    elif args.adapt_algorithm in ['PseudoLabel', 'PLClf']:
        adapt_hparams_dict = {
            'alpha': [0.1, 1.0, 10.0],
            'gamma': [1, 3], 
            'beta': [0.9]
        }
    elif args.adapt_algorithm in ['DRM', 'DRMFull']:
        adapt_hparams_dict = {
            'alpha': [0.1, 1.0, 10.0],
            'step': [1, 3], 
            'beta': [0.1, 0.25, 0.75, 1.1],
            'gamma': [-1, 0., 0.5, 1.0, 5.0],
            'label': ['own', 'last', 'uniform', 'drm'] #['own', 'last', 'uniform', 'drm']
            #'gamma': [-1, 0., 0.5, 1.0, 5.0, 10.0, 50.0]
        }
    elif args.adapt_algorithm in ['AdaNPC']:
        adapt_hparams_dict = {
            'beta': [0.0, 0.25, 0.75, 1.1],
            'k': [1, 5, 10, 50, 100],
            'temperature': [0.01, 0.1, 0.5]
        }
    elif args.adapt_algorithm == 'AdaNPCPLATA':
        adapt_hparams_dict = {
            # confidence threshold for high-confidence memory update
            'beta': [0.0, 0.25, 0.5, 0.75, 1.0, 1.1],  
            # number of neighbors in KNN
            'k': [1, 5, 10, 50, 100, 200],  
            # temperature for similarity weighting in KNN
            'temperature': [0.01, 0.05, 0.1, 0.25, 0.5],  
            # optional: weight for fusion of KNN and linear classifier
            'knn_weight': [0.3, 0.5, 0.7]  
        }
    elif args.adapt_algorithm in ['AdaNPCBN', 'AdaNPCOri']:
        adapt_hparams_dict = {
            'beta': [0.0, 0.25, 0.75,  1.1],
            'k': [1, 5],
            'gamma': [1, 3], 
            'alpha': [0.1, 1.0, 10.0],
            'temperature': [0.01, 0.05, 0.1, 0.25, 0.5]
        }
    elif args.adapt_algorithm in ['SHOT', 'SHOTIM']:
        adapt_hparams_dict = {
            'alpha': [0.1, 1.0, 10.0],
            'gamma': [1, 3], 
            'beta': [0.9], 
            'theta': [0.1], 
        }
    elif args.adapt_algorithm in ['TAST_BN']:
        adapt_hparams_dict = {
            'filter_K': [1, 5, 20],
            'gamma': [1, 3],
            'lr': [1e-3],
            'tau': [10],
            'k': [1, 2, 4, 8],
        }
    elif args.adapt_algorithm in ['TAST']:
        adapt_hparams_dict = {
            'num_ensemble': [1, 5, 10, 20],
            'filter_K': [1, 5, 20, 50, 100, -1],
            'gamma': [1, 3],
            'lr': [1e-3],
            'tau': [10],
            'k': [1, 2, 4, 8],
            'init_mode': ['kaiming_normal']
        }
    elif args.adapt_algorithm == "SAR":
        adapt_hparams_dict = {
            "lr": [5e-4, 1e-3, 2e-3],               # 学习率，默认 1e-3，过大不稳定
            "sar_steps": [1, 3, 5],                 # 每个 batch 的自适应步数，论文中主要为 1 或 3
            "sar_episodic": [True],                 # 是否每个 batch 都 reset；SAR 默认是 True
            "sar_reset_threshold": [0.1, 0.2, 0.3], # EMA confidence 下降阈值（论文图7提到 0.2 较佳）
        }
    elif args.adapt_algorithm == 'DeYO':
        adapt_hparams_dict = {
            'alpha': [0.1, 1.0],              # 学习率缩放因子，用于调节 TTA 中的 lr
            'gamma': [1, 3],                  # 每个测试样本的适应步数（steps）
            'aug_type': ['patch', 'pixel'],   # 增强类型（也可加 'occ'）
            'patch_len': [2, 4, 8],           # patch mask 的大小
            'occlusion_size': [4, 8],         # occlusion 大小
            'row_start': [4, 8],              # occlusion 起始位置
            'column_start': [4, 8],
            'reweight_ent': [0.1, 1.0],       # 熵损失的权重
            'reweight_plpd': [0.1, 1.0],      # PLPD 损失的权重
            'filter_ent': [True],      # 是否过滤 entropy 高的样本
            'filter_plpd': [True],     # 是否过滤 PLPD 高的样本
            'plpd_threshold': [0.01, 0.05],   # PLPD 过滤的阈值
            'episodic': [True]         # 是否每个样本重置模型（如 Tent 中的 episodic）
        }
    else:
        raise Exception("Not Implemented Error")
    product = [x for x in itertools.product(*adapt_hparams_dict.values())]
    adapt_hparams_list = [dict(zip(adapt_hparams_dict.keys(), r)) for r in product]
    results_on_test, ent_on_test, step = [], [], 0
    clean_algorithm = copy.deepcopy(algorithm)
    for adapt_hparams in adapt_hparams_list:
        fresh_algorithm = copy.deepcopy(clean_algorithm)
        
        adapt_hparams['cached_loader'] = use_featurer_cache
        adapt_hparams['step'] = step+1; step += 1
        if 'AdaNPC' not in args.adapt_algorithm:
            adapted_algorithm = adapt_algorithm_class(dataset.input_shape, dataset.num_classes,
                len(dataset) - len(args.test_envs), adapt_hparams, fresh_algorithm
            )
            # adapted_algorithm = DataParallelPassthrough(adapted_algorithm)
            adapted_algorithm.to(device)
        else:
            adapted_algorithm.reset_params(adapt_hparams)
        
        results = adapt_hparams

        for key, val in checkpoint_vals.items():
            results[key] = np.mean(val)

        # ## Usual evaluation
        for name, loader, weights in evals: #env0_out
            # acc, ent = accuracy_ent(adapted_algorithm, loader, weights, device, adapt=True)
            # results[name+'_acc'] = acc
            # results[name+'_ent'] = ent
            metrics = evaluate_metrics(adapted_algorithm, loader, weights, device, adapt=True)
            acc = metrics['acc']
            ent = metrics['ent']
            results[name + '_acc']  = metrics['acc']
            results[name + '_se']   = metrics['se']
            results[name + '_sp']   = metrics['sp']
            results[name + '_f1']   = metrics['f1']
            results[name + '_auc']  = metrics['auc']
            results[name + '_ent']  = metrics['ent']   # 只保留 entropy
            if 'out' in name and str(args.test_envs[0]) in name:
                results_on_test.append(acc)
                ent_on_test.append(ent)
            adapted_algorithm.reset()

        name, loader, weights = train_loader #env0_in
        # acc, ent = accuracy_ent(adapted_algorithm, loader, weights, device, adapt=True)
        # results[name+'_acc'] = acc
        # results[name+'_ent'] = ent
        metrics = evaluate_metrics(adapted_algorithm, loader, weights, device, adapt=True)
        adapted_algorithm.reset()

        results[name + '_acc']  = metrics['acc']
        results[name + '_se']   = metrics['se']
        results[name + '_sp']   = metrics['sp']
        results[name + '_f1']   = metrics['f1']
        results[name + '_auc']  = metrics['auc']
        results[name + '_ent']  = metrics['ent']   # 只保留 entropy

        del adapt_hparams['cached_loader']
        results_keys = sorted(results.keys())

        if results_keys != last_results_keys:
            misc.print_row(results_keys, colwidth=12)
            last_results_keys = results_keys
        misc.print_row([results[key] for key in results_keys],
            colwidth=12)

        results.update({
            'hparams': hparams,
            'args': vars(args)    
        })
        # save file
        epochs_path = os.path.join(args.output_dir, 'results_{}_{}.jsonl'.format(alg_name, valid))
        with open(epochs_path, 'a') as f:
            f.write(json.dumps(results, sort_keys=True) + "\n")

    results_on_test, ent_on_test = np.array(results_on_test), np.array(ent_on_test)
    idx = np.argmax(results_on_test)
    print("best acc on test {:.2f}".format(results_on_test[idx]))
    print("best acc with ent {:.2f}".format(ent_on_test[idx]))
    # create done file
    with open(os.path.join(args.output_dir, 'done_{}_{}'.format(alg_name, valid)), 'w') as f:
        f.write('done')
