# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved

import argparse
import collections
import json
import os
import random
import sys
import time
import uuid
from itertools import chain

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Domain generalization')
    parser.add_argument('--data_dir', type=str, default='/data2/yifan.zhang/datasets/DGdata/')
    parser.add_argument('--dataset', type=str, default="PACS")
    parser.add_argument('--algorithm', type=str, default="ERM")
    parser.add_argument('--task', type=str, default="domain_generalization",
        help='domain_generalization | domain_adaptation')
    parser.add_argument('--hparams', type=str,
        help='JSON-serialized hparams dict')
    parser.add_argument('--hparams_seed', type=int, default=0,
        help='Seed for random hparams (0 means "default hparams")')
    parser.add_argument('--trial_seed', type=int, default=0,
        help='Trial number (used for seeding split_dataset and '
        'random_hparams).')
    parser.add_argument('--seed', type=int, default=0,
        help='Seed for everything else')
    parser.add_argument('--steps', type=int, default=None,
        help='Number of steps. Default is dataset-dependent.')
    parser.add_argument('--checkpoint_freq', type=int, default=None,
        help='Checkpoint every N steps. Default is dataset-dependent.')
    parser.add_argument('--test_envs', type=int, nargs='+', default=[1])
    parser.add_argument('--output_dir', type=str, default="train_output")
    parser.add_argument('--holdout_fraction', type=float, default=0.2)
    parser.add_argument('--uda_holdout_fraction', type=float, default=0)
    parser.add_argument('--skip_model_save', action='store_true')
    parser.add_argument('--save_model_every_checkpoint', action='store_true')
    args = parser.parse_args()

    # If we ever want to implement checkpointing, just persist these values
    # every once in a while, and then load them from disk here.
    start_step = 0
    algorithm_dict = None

    os.makedirs(args.output_dir, exist_ok=True)
    sys.stdout = misc.Tee(os.path.join(args.output_dir, 'out.txt'))
    sys.stderr = misc.Tee(os.path.join(args.output_dir, 'err.txt'))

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
        print(f"Env {env_i}: {len(env)} samples")
        uda = []

        out, in_ = misc.split_dataset(env,
            int(len(env)*args.holdout_fraction),
            misc.seed_hash(args.trial_seed, env_i))
        
        print(f"Env {env_i} in: {len(in_)} samples, out: {len(out)} samples")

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

    print(f"Total in-splits: {len(in_splits)}, out-splits: {len(out_splits)}, uda-splits: {len(uda_splits)}")

    hparams['batch_size'] = 32

    # --- 核心修改：从多域平衡采样改为全域混合随机采样 ---
    
    # 1. 收集所有非测试域的 dataset 实例
    train_datasets = [env for i, (env, env_weights) in enumerate(in_splits) 
                      if i not in args.test_envs]
    
    # 2. 使用 ConcatDataset 拼接
    from torch.utils.data import ConcatDataset
    mixed_train_dataset = ConcatDataset(train_datasets)

    # 3. 创建统一的 InfiniteDataLoader (或者普通的 DataLoader 配合 itertools.cycle)
    # 注意：这里 batch_size 直接使用 hparams['batch_size']，不再乘以领域数
    train_loaders = [InfiniteDataLoader(
        dataset=mixed_train_dataset,
        weights=None, # 混合后通常不再使用原始的 class_balance 权重，除非重新计算
        batch_size=hparams['batch_size'],
        num_workers=dataset.N_WORKERS)]
    

    # train_loaders = [InfiniteDataLoader(
    #     dataset=env,
    #     weights=env_weights,
    #     batch_size=hparams['batch_size'],
    #     num_workers=dataset.N_WORKERS)
    #     for i, (env, env_weights) in enumerate(in_splits)
    #     if i not in args.test_envs]
    
    uda_loaders = [InfiniteDataLoader(
        dataset=env,
        weights=env_weights,
        batch_size=hparams['batch_size'],
        num_workers=dataset.N_WORKERS)
        for i, (env, env_weights) in enumerate(uda_splits)
        if i in args.test_envs]
    
    train_loaders_eval = [FastDataLoader(
            dataset=env,
            batch_size=64,
            num_workers=dataset.N_WORKERS)
            for i, (env, env_weights) in enumerate(in_splits)
            if i not in args.test_envs]

    eval_loaders = [FastDataLoader(
        dataset=env,
        batch_size=64,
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

    if args.algorithm == 'ResNet_MoE_LoRA' and hparams.get('use_sam', False):
        print('use SAM')
        from domainbed.networks import SAM
        # 这里直接使用 AdamW 作为基优化器
        base_opt = torch.optim.AdamW
        # 针对 MoE 的参数进行外部优化逻辑
        ext_optimizer = SAM(algorithm.parameters(), base_opt, 
                            lr=hparams['lr'], 
                            rho=0.05)
    else:
        ext_optimizer = None

    # if hasattr(algorithm, 'network'):
    #     algorithm.network = DataParallelPassthrough(algorithm.network.to(device))
    # else:
    #     for m in algorithm.children():
    #         m = DataParallelPassthrough(m.to(device))

    # 单 GPU 场景：无需任何并行包装，直接将模型移到目标设备即可
    if hasattr(algorithm, 'network'):
        algorithm.network = algorithm.network.to(device)  # 模型移到指定 GPU
    else:
        for m in algorithm.children():
            m = m.to(device)  # 子模块移到指定 GPU
    
    if args.algorithm == 'KNN': 
        from domainbed.knn import MomentumQueue
        algorithm.eval_knn = MomentumQueue(algorithm.featurizer.n_outputs, sum([len(loader) for loader in train_loaders_eval]) * 64, 0.1, hparams['k'], dataset.num_classes).cuda() 

    # train_minibatches_iterator = zip(*train_loaders)
    train_minibatches_iterator = iter(train_loaders[0])

    uda_minibatches_iterator = zip(*uda_loaders)
    checkpoint_vals = collections.defaultdict(lambda: [])

    steps_per_epoch = min([len(env)/hparams['batch_size'] for env,_ in in_splits])
    # print(f"Steps per epoch: {steps_per_epoch}")

    # if args.algorithm == 'ResNet_MoE_LoRA':
    #     args.steps = args.steps or dataset.N_STEPS * 2
    n_steps = args.steps or dataset.N_STEPS

    # args.checkpoint_freq = 40
    checkpoint_freq = args.checkpoint_freq or dataset.CHECKPOINT_FREQ

    def save_checkpoint(filename):
        if args.skip_model_save:
            return
        save_dict = {
            "args": vars(args),
            "model_input_shape": dataset.input_shape,
            "model_num_classes": dataset.num_classes,
            "model_num_domains": len(dataset) - len(args.test_envs),
            "model_hparams": hparams,
            "model_dict": algorithm.cpu().state_dict()
        }
        torch.save(save_dict, os.path.join(args.output_dir, filename))


    last_results_keys, best_test_acc = None, 0

    trainable_params = [p for p in algorithm.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in trainable_params)
    print(f'Training {total_params} parameters')

    for step in range(start_step, n_steps):
        step_start_time = time.time()
        # minibatches_device = [(x.to(device), y.to(device))
        #     for x,y in next(train_minibatches_iterator)]

        x, y = next(train_minibatches_iterator)
        minibatches_device = [(x.to(device), y.to(device))]

        if args.task == "domain_adaptation":
            uda_device = [x.to(device)
                for x,_ in next(uda_minibatches_iterator)]
        else:
            uda_device = None

        # --- 情况 A: 使用 SAM 且为 MoE 算法 ---
        if ext_optimizer is not None:
            # 第一步：计算 Loss 并求原始梯度，执行 SAM 扰动
            step_vals = algorithm.update(minibatches_device, uda_device)
            loss = step_vals['loss'] # 此时是 Tensor
            
            ext_optimizer.zero_grad()
            loss.backward()
            ext_optimizer.first_step(zero_grad=True)
            
            # 第二步：在扰动点计算梯度并真正更新参数
            step_vals_adv = algorithm.update(minibatches_device, uda_device)
            loss_adv = step_vals_adv['loss']
            loss_adv.backward()
            ext_optimizer.second_step(zero_grad=True)

            # 清理残留梯度
            algorithm.zero_grad()
            
            # --- 统一转换所有指标为数值 (解决报错的关键) ---
            for key, val in step_vals.items():
                if torch.is_tensor(val):
                    # detach() 切断计算图，cpu() 移回内存，item() 转为 Python 标量
                    step_vals[key] = val.detach().cpu().item()
                # 如果已经是 float/int (比如 cls_loss)，保持不变即可
            
        else:
        # --- 情况 B: 其他原生算法 (ERM, KNN 等) ---
            step_vals = algorithm.update(minibatches_device, uda_device)
            
            for key, val in step_vals.items():
                # --- 核心修改：确保存入列表的每一项都是 Python float ---
                if torch.is_tensor(val):
                    val = val.detach().cpu().item()
                # ---------------------------------------------------
                checkpoint_vals[key].append(val)

        checkpoint_vals['step_time'].append(time.time() - step_start_time)

        if (step % checkpoint_freq == 0) or (step == n_steps - 1):
            results = {
                'step': step,
                'epoch': step / steps_per_epoch,
            }

            for key, val in checkpoint_vals.items():
                results[key] = np.mean(val)
                
            evals = zip(eval_loader_names, eval_loaders, eval_weights)

            if args.algorithm == 'KNN':
                for loader in train_loaders_eval:
                    for x,y in loader:
                        algorithm.eval_knn.update_queue(algorithm.featurizer(x.to(device)), y.to(device))
                if step == 0:
                    algorithm.eval_knn.queue_size = algorithm.eval_knn.memory.shape[0]

            for name, loader, weights in evals:
                if args.algorithm == 'KNN':
                    algorithm.eval_knn.memory = algorithm.eval_knn.memory[:algorithm.eval_knn.queue_size,:]# drop last
                    algorithm.eval_knn.memory_label = algorithm.eval_knn.memory_label[:algorithm.eval_knn.queue_size]
                    acc = misc.accuracy(algorithm, loader, weights, device)
                else:
                    acc = misc.accuracy(algorithm, loader, weights, device)
                results[name+'_acc'] = acc
                if 'in' in name and str(args.test_envs[0]) in name and acc > best_test_acc:
                    best_test_acc = acc 
                    save_checkpoint("OOD_best.pkl")
                    algorithm.to(device)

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

            epochs_path = os.path.join(args.output_dir, 'results.jsonl')
            with open(epochs_path, 'a') as f:
                f.write(json.dumps(results, sort_keys=True) + "\n")

            algorithm_dict = algorithm.state_dict()
            start_step = step + 1
            checkpoint_vals = collections.defaultdict(lambda: [])

            records = []
            with open(epochs_path, 'r') as f:
                for line in f:
                    records.append(json.loads(line[:-1]))
            records = Q(records)
            scores = records.map(model_selection.IIDAccuracySelectionMethod._step_acc)
            if scores[-1] == scores.argmax('val_acc'):
                save_checkpoint('IID_best.pkl')
                algorithm.to(device)
            
            if args.save_model_every_checkpoint:
                save_checkpoint(f'model_step{step}.pkl')          
    save_checkpoint('model.pkl')

    with open(os.path.join(args.output_dir, 'done'), 'w') as f:
        f.write('done')
