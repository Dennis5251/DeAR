# The code is modified from domainbed.scripts.train

import argparse
from argparse import Namespace
import collections
import json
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

    if args.adapt_algorithm in['T3A', 'TentPreBN', 'TentClf', 'PLClf', 'DRM', 'AdaNPC', 'AdaNPCBN', 'AdaNPCOri', 
                               'AdaNPC_DualFusion', 'AgreementAdaNPC', 'AdaNPC_CORAL', 'AdaNPC_Soft', 'ImprovedAdaNPC']:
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
    assert os.path.exists(os.path.join(args.output_dir, 'OOD_best.pkl'))  # IID_best is produced by train.py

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

    if algorithm_dict is not None:
        algorithm.load_state_dict(algorithm_dict)

    algorithm.to(device)
    # if hasattr(algorithm, 'network'):
    #     algorithm.network = DataParallelPassthrough(algorithm.network)
    # else:
    #     for m in algorithm.children():
    #         m = DataParallelPassthrough(m)

    # 单 GPU 场景，不再包 DataParallel
    if hasattr(algorithm, 'network'):
        algorithm.network = algorithm.network.to(device)
    else:
        for m in algorithm.children():
            m.to(device)

    train_minibatches_iterator = zip(*train_loaders)
    uda_minibatches_iterator = zip(*uda_loaders)
    checkpoint_vals = collections.defaultdict(lambda: [])

    # load trained model
    ckpt = torch.load(os.path.join(args.output_dir, 'OOD_best.pkl'))
    algorithm_dict = ckpt['model_dict']
    if algorithm_dict is not None:
        algorithm.load_state_dict(algorithm_dict)

    last_results_keys = None
    adapt_algorithm_class = adapt_algorithms.get_algorithm_class(
        args.adapt_algorithm)
    if 'AdaNPC' in args.adapt_algorithm:
        adapt_hparams = {
            'beta': 0.1,
            'k': 100,
            # 'eps': 0.9,
            'temperature': 0.1,
            # DualFusion 专属（有默认值也行）
            'alpha_min': 0.2,
            'alpha_max': 0.8,
            'tau': 0.1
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
        acc, ent = accuracy_ent(algorithm, loader, weights, device, adapt=None)
        results[name+'_acc'] = acc
        results[name+'_ent'] = ent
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
            loader1, loader2, ent, z, y = generate_featurelized_loader(loader, network=algorithm.featurizer, classifier=algorithm.classifier, batch_size=32)
            
            if args.adapt_algorithm == 'AdaNPC_Soft' and str(args.test_envs[0]) not in name:
                        z_dev = z.to(device)
                        y_dev = y.to(device)
                        
                        # 将源域硬标签转为概率分布 (Soft Label)
                        y_soft = torch.zeros(len(y_dev), dataset.num_classes, device=device)
                        y_soft.scatter_(1, y_dev.unsqueeze(1), 1.0)
                        
                        # 源域权重设为 1.0 (完全可信)
                        y_weights = torch.ones(len(y_dev), device=device)
                        
                        # 调用我们重构后的接口
                        adapted_algorithm.classifier.extend_test(z_dev, y_soft, y_weights)
            
            elif 'AdaNPC' in args.adapt_algorithm and str(args.test_envs[0]) not in name:
                if hasattr(adapted_algorithm, 'npc_classifier'):
                    adapted_algorithm.npc_classifier.extend_test(z.to(device), y.to(device))
                else:
                    adapted_algorithm.classifier.extend_test(z.to(device), y.to(device))
            loaders.append((name, loader1, weights))
        
        # --- 新增：在源域特征收集完成后进行 Source Stats 初始化 ---

        # 注意：此段代码应放在遍历完所有源域 DataLoader 的循环之后
        if args.adapt_algorithm == 'AdaNPC_CORAL':
            print("Initializing Source Statistics for CORAL...")
            
            # 1. 获取算法对象（确保是指向正确的实例）
            # 2. 从记忆库中提取所有已经存入的源域特征
            # 假设特征存储在 classifier.memory 中
            source_features = adapted_algorithm.classifier.memory.detach().float() # [N, Dim]
            
            if source_features.shape[0] > 1:
                # 3. 计算全局均值 (mu_s)
                mu_s = source_features.mean(0) # [Dim]
                
                # 4. 计算全局协方差 (cov_s)
                n_samples = source_features.size(0)
                centered_features = source_features - mu_s
                # 使用矩阵乘法计算协方差: (X^T * X) / (n-1)
                cov_s = (centered_features.T @ centered_features) / (n_samples - 1)
                
                # 5. 调用之前类中定义的 set_source_stats 方法
                # 如果没有定义该方法，也可以直接赋值：
                # adapted_algorithm.source_mu.copy_(mu_s)
                # adapted_algorithm.source_cov.copy_(cov_s)
                if hasattr(adapted_algorithm, 'set_source_stats'):
                    adapted_algorithm.set_source_stats(mu_s, cov_s)
                    
                print(f"Source stats initialized with {n_samples} samples.")
            else:
                print("Warning: Not enough source samples to initialize CORAL stats.")

        if 'AdaNPC' in args.adapt_algorithm:
            if hasattr(adapted_algorithm, 'npc_classifier'):
                adapted_algorithm.npc_classifier.queue_size = adapted_algorithm.npc_classifier.memory.shape[0]
            else:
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
            'k': [1, 5, 10, 25, 50],
            'beta': [0.1, 0.15, 0.2, 0.25, 0.3, 0.4],
            'temperature': [0.05]
        }

    elif args.adapt_algorithm in ['ImprovedAdaNPC']:
        adapt_hparams_dict = {
            'beta': [0.5, 0.75, 0.8, 0.9, 0.99],
            'k': [25],
            'temperature': [0.01, 0.1, 0.5, 1.0]
        }   

    elif args.adapt_algorithm in ['AdaNPC_Soft']:
        adapt_hparams_dict = {
            

            # k: 参与软标签加权投票的近邻数量。
            # PACS 类别较少（7类），较大的 K 通常能提供更稳定的分布估计。
            'k': [10, 25, 50], 

            # temperature: 极度关键。
            # 较小的值（如 0.01）会让权重集中在极少数近邻，行为接近硬标签。
            # 较大的值（如 0.5）会让分布更平滑，充分利用软标签的优势。
            'temperature': [0.1, 0.5],

            # beta: 决定哪些测试样本有资格进入记忆库。
            # 0.0 表示全部进入，1.1 表示不更新记忆库（仅推理）。
            'beta': [0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.75], 
            

            # 'alpha': [0.1, 0.3, 0.5, 0.7],  # soft label 与模型预测的融合权重
        }
        
    elif args.adapt_algorithm in ['AdaNPC_CORAL']:
        adapt_hparams_dict = {
            'beta': [0.0, 0.25, 0.75, 1.1],
            'k': [1, 5, 10, 25, 50, 75, 100, 150, 200],
            'temperature': [0.01, 0.05, 0.1, 0.25, 0.5]
        }
    elif args.adapt_algorithm in ['AdaNPC_DualFusion']:
        adapt_hparams_dict = {
            'beta': [0.0, 0.25, 0.75, 1.1],
            'k': [1, 5, 10, 25, 50, 75, 100, 150, 200],
            'temperature': [0.01, 0.05, 0.1, 0.25, 0.5],
            'alpha_min': [0.2, 0.4],
            'alpha_max': [0.6, 0.8],
        }
    elif args.adapt_algorithm in ['AgreementAdaNPC']:
        adapt_hparams_dict = {
            # KNN prediction confidence threshold
            'beta': [0.0, 0.25, 0.5, 0.75, 0.9, 1.1],

            # KNN neighborhood size
            'k': [1, 5, 10, 25, 50, 75, 100, 150, 200],

            # Softmax temperature for similarity weighting
            'temperature': [0.01, 0.05, 0.1, 0.25, 0.5],

            # Agreement threshold between KNN and linear classifier
            'tau': [0.3, 0.5, 0.6, 0.7, 0.8, 0.9],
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
    elif args.adapt_algorithm == 'EATA':
        adapt_hparams_dict = {
            "lr": [1e-3, 5e-4],  # 学习率适中，太大会扰乱 BN 参数，太小收敛慢
            "weight_decay": [0.0, 1e-4],  # EATA 不太依赖正则，但在部分数据集中有益
            "batch_size": [32],  # 尽量和训练时一致
            "adapt_steps": [1, 3],  # 1 步收敛快，3 步适应能力强
            "e_margin": [0.5],  # 熵边界，越小越严格地过滤异常样本
            "d_margin": [0.05],  # 动量距离门限，越小越敏感
            "fisher_alpha": [1000.0],  # FIM 缩放因子，越大越稳重，越小越灵活
            "episodic": [True],  # 建议默认 True，便于 reset（可适配任务切换）
        }
    else:
        raise Exception("Not Implemented Error")
    product = [x for x in itertools.product(*adapt_hparams_dict.values())]
    adapt_hparams_list = [dict(zip(adapt_hparams_dict.keys(), r)) for r in product]
    results_on_test_in, ent_on_test_in, step = [], [], 0
    for adapt_hparams in adapt_hparams_list:
        adapt_hparams['cached_loader'] = use_featurer_cache
        adapt_hparams['step'] = step+1; step += 1
        if 'AdaNPC' not in args.adapt_algorithm:
            adapted_algorithm = adapt_algorithm_class(dataset.input_shape, dataset.num_classes,
                len(dataset) - len(args.test_envs), adapt_hparams, algorithm
            )
            # adapted_algorithm = DataParallelPassthrough(adapted_algorithm)
            adapted_algorithm.to(device)
        else:
            adapted_algorithm.reset_params(adapt_hparams)
        
        results = adapt_hparams

        for key, val in checkpoint_vals.items():
            results[key] = np.mean(val)

        # ## Usual evaluation
        for name, loader, weights in evals:
            if hasattr(adapted_algorithm, 'reset_filter_stats'):
                adapted_algorithm.reset_filter_stats()
            acc, ent = accuracy_ent(adapted_algorithm, loader, weights, device, adapt=True)
            results[name+'_acc'] = acc
            results[name+'_ent'] = ent

            if hasattr(adapted_algorithm, 'get_filtering_stats'):
                f_rate = adapted_algorithm.get_filtering_stats()
                # 4. 将结果存入字典，这样在日志里就能看到了
                results[name+'_filter_rate'] = f_rate
            
            if hasattr(adapted_algorithm, 'get_detailed_stats'):
                detailed_stats = adapted_algorithm.get_detailed_stats()
                results[name+'_total_samples'] = detailed_stats.get('total_samples', 0)
                results[name+'_rejected_beta'] = detailed_stats.get('rejected_beta', 0)

            # if 'out' in name and str(args.test_envs[0]) in name:
            #     results_on_test.append(acc)
            #     ent_on_test.append(ent)
            adapted_algorithm.reset()

        name, loader, weights = train_loader
        acc, ent = accuracy_ent(adapted_algorithm, loader, weights, device, adapt=True)
        results[name+'_acc'] = acc
        results[name+'_ent'] = ent

        if 'in' in name and str(args.test_envs[0]) in name:
            results_on_test_in.append(acc)
            ent_on_test_in.append(ent)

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

    results_on_test_in, ent_on_test_in = np.array(results_on_test_in), np.array(ent_on_test_in)
    idx = np.argmax(results_on_test_in)
    print("best acc on test_in {:.2f}".format(results_on_test_in[idx]*100))
    print("best acc with ent_in {:.2f}".format(ent_on_test_in[idx]))
    # create done file
    with open(os.path.join(args.output_dir, 'done_{}_{}'.format(alg_name, valid)), 'w') as f:
        f.write('done')
