# The code is modified from domainbed.algorithms
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd as autograd
from torch.distributed import ReduceOp

import torchvision
import torchvision.transforms as T
import torchvision.transforms.functional as TF

import copy
from copy import deepcopy
import numpy as np
import contextlib
from einops import rearrange

from domainbed.algorithms import Algorithm
from typing import List

from domainbed.dataloaders.aug import augmentation_strong_style, augmentation_weak_style
from domainbed.lib.mmd import MMDLoss
from domainbed.recap import ReCAPCore, EATAModel, generate_mask_patch, generate_mask_pixel, generate_mask_occ, compute_plpd
from domainbed.sam import SAM
ALGORITHMS = [
    'DRM',
    'DRMFull',
    'T3A', 
    'TentFull', 
    'TentNorm',  
    'TentPreBN',  # Tent-BN in the paper
    'TentClf',  # Tent-C in the paper
    'PseudoLabel', 
    'PLClf', 
    'SHOT', 
    'SHOTIM',
    'AdaNPC',
    'AdaNPCBN',
    'AdaNPCPLATA',
    'PLATA',
    'TAST',
    'TAST_BN',
    'ReCAP',
    'EATA',
    'SAR',
    'DeYO',
    'MMAdapt',
    'AdaNPC_DualFusion',
    'AgreementAdaNPC',
    'AdaNPC_CORAL',
    'AdaNPC_Soft',
    'ImprovedAdaNPC'
]


def get_algorithm_class(algorithm_name):
    """Return the algorithm class with the given name."""
    if algorithm_name not in globals():
        raise NotImplementedError("Algorithm not found: {}".format(algorithm_name))
    return globals()[algorithm_name]


class T3A(Algorithm):
    """
    Test Time Template Adjustments (T3A)
    """
    def __init__(self, input_shape, num_classes, num_domains, hparams, algorithm):
        super().__init__(input_shape, num_classes, num_domains, hparams)
        self.featurizer = algorithm.featurizer
        self.classifier = algorithm.classifier

        warmup_supports = self.classifier.weight.data
        self.warmup_supports = warmup_supports
        warmup_prob = self.classifier(self.warmup_supports)
        self.warmup_ent = softmax_entropy(warmup_prob)
        self.warmup_labels = torch.nn.functional.one_hot(warmup_prob.argmax(1), num_classes=num_classes).float()

        self.supports = self.warmup_supports.data
        self.labels = self.warmup_labels.data
        self.ent = self.warmup_ent.data

        self.filter_K = hparams['filter_K']
        self.num_classes = num_classes
        self.softmax = torch.nn.Softmax(-1)

    def forward(self, x, adapt=False):
        if not self.hparams['cached_loader']:
            z = self.featurizer(x)
        else:
            z = x
        if adapt:
            # online adaptation
            p = self.classifier(z)
            yhat = torch.nn.functional.one_hot(p.argmax(1), num_classes=self.num_classes).float()
            ent = softmax_entropy(p)

            # prediction
            self.supports = self.supports.to(z.device)
            self.labels = self.labels.to(z.device)
            self.ent = self.ent.to(z.device)
            self.supports = torch.cat([self.supports, z])
            self.labels = torch.cat([self.labels, yhat])
            self.ent = torch.cat([self.ent, ent])
        
        supports, labels = self.select_supports()
        supports = torch.nn.functional.normalize(supports, dim=1)
        weights = (supports.T @ (labels))
        return z @ torch.nn.functional.normalize(weights, dim=0)

    def select_supports(self):
        ent_s = self.ent
        y_hat = self.labels.argmax(dim=1).long()
        filter_K = self.filter_K
        
        if filter_K == -1:
            indices = torch.LongTensor(list(range(len(ent_s)))).to(self.supports.device)  # 确保 indices 在正确的设备上
        else:
            indices = []
            indices1 = torch.LongTensor(list(range(len(ent_s)))).to(self.supports.device)  # 确保 indices1 在正确的设备上
            for i in range(self.num_classes):
                _, indices2 = torch.sort(ent_s[y_hat == i])
                indices.append(indices1[y_hat == i][indices2][:filter_K])
        
            indices = torch.cat(indices)

        # 确保在切片时所有张量都在同一设备上
        self.supports = self.supports[indices]
        self.labels = self.labels[indices]
        self.ent = self.ent[indices]
        
        return self.supports, self.labels

    def predict(self, x, adapt=False):
        return self(x, adapt)

    def reset(self):
        self.supports = self.warmup_supports.data
        self.labels = self.warmup_labels.data
        self.ent = self.warmup_ent.data

class GraTa(Algorithm, torch.optim.Optimizer):
    @staticmethod
    def collect_params(model):
        """
        Collect BatchNorm affine parameters (weight and bias) from model.
        """
        print("🔍 Model structure:")
        for name, module in model.named_modules():
            print(f"  {name}: {module.__class__.__name__}")
        params = []
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                if hasattr(m, 'weight') and m.weight is not None:
                    params.append(m.weight)
                if hasattr(m, 'bias') and m.bias is not None:
                    params.append(m.bias)
        return params

    def __init__(self, input_shape, num_classes, num_domains, hparams, algorithm=None):
        # Algorithm init
        super().__init__(input_shape, num_classes, num_domains, hparams)
        # Use existing network
        self.network = algorithm.network if algorithm else self.network
        # Collect batchnorm params using internal method
        params = GraTa.collect_params(self.network)
        # Base optimizer from hparams
        base_opt = torch.optim.SGD(params, lr=hparams.get('lr', 1e-3), momentum=hparams.get('momentum', 0.9))
        # Initialize Optimizer base
        torch.optim.Optimizer.__init__(self, params, hparams)
        self.base_optimizer = base_opt
        self.param_groups = base_opt.param_groups
        self.device = hparams.get('device', 'cuda')
        self.init_lr = base_opt.param_groups[0]['lr']
        self.perturb_eps = hparams.get('perturb_eps', 1e-12)
        self.grad_reduce = ReduceOp.AVG if hasattr(ReduceOp, 'AVG') else ReduceOp.SUM
        self.manual_average = not hasattr(ReduceOp, 'AVG')
        # Loss selection
        self.aux = hparams.get('aux_loss', 'ent')
        self.pse = hparams.get('pse_loss', 'consis')

    def predict(self, x, adapt=False):
        if adapt:
            data = {'data': x.detach().cpu().numpy()}
            self.base_optimizer.zero_grad()
            self.step(data, aux=self.aux, pse=self.pse)
        return self.network(x)

class TentFull(Algorithm):
    def __init__(self, input_shape, num_classes, num_domains, hparams, algorithm):
        super().__init__(input_shape, num_classes, num_domains, hparams)
        self.model, self.optimizer = self.configure_model_optimizer(algorithm, alpha=hparams['alpha'])
        self.steps = hparams['gamma']
        assert self.steps > 0, "tent requires >= 1 step(s) to forward and update"
        self.episodic = False
    
        # note: if the model is never reset, like for continual adaptation,
        # then skipping the state copy would save memory
        self.model_state, self.optimizer_state = \
            copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x, adapt=False):
        if adapt:
            if self.episodic:
                self.reset()

            for _ in range(self.steps):
                if self.hparams['cached_loader']:
                    outputs = self.forward_and_adapt(x, self.model.classifier, self.optimizer)
                else:
                    self.model.featurizer.eval()
                    outputs = self.forward_and_adapt(x, self.model, self.optimizer)
                    self.model.featurizer.train()
        else:
            if self.hparams['cached_loader']:
                outputs = self.model.classifier(x)
            else:
                outputs = self.model(x)
        return outputs

    @torch.enable_grad()  # ensure grads in possible no grad context for testing
    def forward_and_adapt(self, x, model, optimizer):
        """Forward and adapt model on batch of data.
        Measure entropy of the model prediction, take gradients, and update params.
        """
        # forward
        optimizer.zero_grad()
        outputs = model(x)
        # adapt
        loss = softmax_entropy(outputs).mean(0)
        loss.backward()
        optimizer.step()
        return outputs

    def configure_model_optimizer(self, algorithm, alpha):
        adapted_algorithm = copy.deepcopy(algorithm)
        adapted_algorithm.featurizer = configure_model(adapted_algorithm.featurizer)
        params, param_names = collect_params(adapted_algorithm.featurizer)
        optimizer = torch.optim.Adam(
            params, 
            lr=algorithm.hparams["lr"]*alpha,
            weight_decay=algorithm.hparams['weight_decay']
        )
        # adapted_algorithm.classifier.predict = lambda self, x: self(x)
        return adapted_algorithm, optimizer

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer,
                                 self.model_state, self.optimizer_state)


class TentNorm(TentFull):
    def forward(self, x, adapt=False):
        if self.hparams['cached_loader']:
            outputs = self.model.classifier(x)
        else:
            outputs = self.model(x)
        return outputs


class TentPreBN(TentFull):
    def configure_model_optimizer(self, algorithm, alpha):
        adapted_algorithm = copy.deepcopy(algorithm)
        adapted_algorithm.classifier = PreBN(adapted_algorithm.classifier, adapted_algorithm.featurizer.n_outputs)
        adapted_algorithm.network = torch.nn.Sequential(adapted_algorithm.featurizer, adapted_algorithm.classifier)
        optimizer = torch.optim.Adam(
            adapted_algorithm.classifier.bn.parameters(), 
            lr=algorithm.hparams["lr"] * alpha,
            weight_decay=algorithm.hparams['weight_decay']
        )
        return adapted_algorithm, optimizer


class TentClf(TentFull):
    def configure_model_optimizer(self, algorithm, alpha):
        adapted_algorithm = copy.deepcopy(algorithm)
        optimizer = torch.optim.Adam(
            adapted_algorithm.classifier.parameters(), 
            lr=algorithm.hparams["lr"]  * alpha,
            weight_decay=algorithm.hparams['weight_decay']
        )
        adapted_algorithm.classifier.predict = lambda self, x: self(x)
        return adapted_algorithm, optimizer


def configure_model(model):

    # print("========== MODEL STRUCTURE ==========")
    # print(model)
    # print("====================================")

    """Configure model for use with tent."""
    # train mode, because tent optimizes the model to minimize entropy
    model.train()
    # disable grad, to (re-)enable only what tent updates
    model.requires_grad_(False)
    # configure norm for tent updates: enable grad + force batch statisics
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.requires_grad_(True)
            # force use of batch stats in train and eval modes
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None   
    return model


def copy_model_and_optimizer(model, optimizer):
    """Copy the model and optimizer states for resetting after adaptation."""
    model_state = copy.deepcopy(model.state_dict())
    optimizer_state = copy.deepcopy(optimizer.state_dict())
    return model_state, optimizer_state


def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    """Restore the model and optimizer states from copies."""
    model.load_state_dict(model_state, strict=False)
    optimizer.load_state_dict(optimizer_state)


@torch.jit.script
def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    """Entropy of softmax distribution from logits."""
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


class PreBN(torch.nn.Module):
    def __init__(self, m, num_features, **kwargs):
        super().__init__()
        self.m = m
        self.bn = torch.nn.BatchNorm1d(num_features, **kwargs)
        self.bn.requires_grad_(True)
        self.bn.track_running_stats = False
        self.bn.running_mean = None
        self.bn.running_var = None
        
    def forward(self, x):
        x = self.bn(x)
        return self.m(x)

    def predict(self, x):
        return self(x)


def collect_params(model):
    """Collect the affine scale + shift parameters from batch norms.
    Walk the model's modules and collect all batch normalization parameters.
    Return the parameters and their names.
    Note: other choices of parameterization are possible!
    """
    params = []
    names = []
    for nm, m in model.named_modules():
        if isinstance(m, nn.BatchNorm2d):
            for np, p in m.named_parameters():
                if np in ['weight', 'bias']:  # weight is scale, bias is shift
                    params.append(p)
                    names.append(f"{nm}.{np}")
    return params, names


class PseudoLabel(Algorithm):
    def __init__(self, input_shape, num_classes, num_domains, hparams, algorithm):
        """
        Hparams
        -------
        alpha (float) : learning rate coefficient
        beta (float) : threshold
        gamma (int) : number of updates
        """
        super().__init__(input_shape, num_classes, num_domains, hparams)
        self.model, self.optimizer = self.configure_model_optimizer(algorithm, alpha=hparams['alpha'])
        self.beta = hparams['beta']
        self.steps = hparams['gamma']
        assert self.steps > 0, "tent requires >= 1 step(s) to forward and update"
        self.episodic = False
    
        # note: if the model is never reset, like for continual adaptation,
        # then skipping the state copy would save memory
        self.model_state, self.optimizer_state = \
            copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x, adapt=False):
        if adapt:
            if self.episodic:
                self.reset()

            for _ in range(self.steps):
                if self.hparams['cached_loader']:
                    outputs = self.forward_and_adapt(x, self.model.classifier, self.optimizer)
                else:
                    self.model.featurizer.eval()
                    outputs = self.forward_and_adapt(x, self.model, self.optimizer)
                    self.model.featurizer.train()
        else:
            if self.hparams['cached_loader']:
                outputs = self.model.classifier(x)
            else:
                outputs = self.model(x)
        return outputs

    @torch.enable_grad()  # ensure grads in possible no grad context for testing
    def forward_and_adapt(self, x, model, optimizer):
        """Forward and adapt model on batch of data.
        Measure entropy of the model prediction, take gradients, and update params.
        """
        # forward
        optimizer.zero_grad()
        outputs = model(x)
        # adapt
        py, y_prime = F.softmax(outputs, dim=-1).max(1)
        flag = py > self.beta
        
        loss = F.cross_entropy(outputs[flag], y_prime[flag])
        loss.backward()
        optimizer.step()
        return outputs

    def configure_model_optimizer(self, algorithm, alpha):
        adapted_algorithm = copy.deepcopy(algorithm)
        optimizer = torch.optim.Adam(
            adapted_algorithm.parameters(), 
            lr=algorithm.hparams["lr"]  * alpha,
            weight_decay=algorithm.hparams['weight_decay']
        )
        return adapted_algorithm, optimizer

    def predict(self, x, adapt=False):
        return self(x, adapt)

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer,
                                 self.model_state, self.optimizer_state)


class PLClf(PseudoLabel):
    def configure_model_optimizer(self, algorithm, alpha):
        adapted_algorithm = copy.deepcopy(algorithm)
        optimizer = torch.optim.Adam(
            adapted_algorithm.classifier.parameters(), 
            lr=algorithm.hparams["lr"]  * alpha,
            weight_decay=algorithm.hparams['weight_decay']
        )
        return adapted_algorithm, optimizer

    def predict(self, x, adapt=False):
        return self(x, adapt)

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer,
                                 self.model_state, self.optimizer_state)


class SHOT(Algorithm):
    """
    "Do We Really Need to Access the Source Data? Source Hypothesis Transfer for Unsupervised Domain Adaptation"
    """
    def __init__(self, input_shape, num_classes, num_domains, hparams, algorithm):
        """
        Hparams
        -------
        alpha (float) : learning rate coefficient
        beta (float) : threshold
        theta (float) : clf coefficient
        gamma (int) : number of updates
        """
        super().__init__(input_shape, num_classes, num_domains, hparams)
        self.model, self.optimizer = self.configure_model_optimizer(algorithm, alpha=hparams['alpha'])
        self.beta = hparams['beta']
        self.theta = hparams['theta']
        self.steps = hparams['gamma']
        assert self.steps > 0, "tent requires >= 1 step(s) to forward and update"
        self.episodic = False
    
        # note: if the model is never reset, like for continual adaptation,
        # then skipping the state copy would save memory
        self.model_state, self.optimizer_state = \
            copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x, adapt=False):
        if adapt:
            if self.episodic:
                self.reset()

            for _ in range(self.steps):
                if self.hparams['cached_loader']:
                    outputs = self.forward_and_adapt(x, self.model.classifier, self.optimizer)
                else:
                    self.model.featurizer.eval()
                    outputs = self.forward_and_adapt(x, self.model, self.optimizer)
                    self.model.featurizer.train()
        else:
            if self.hparams['cached_loader']:
                outputs = self.model.classifier(x)
            else:
                outputs = self.model(x)
        return outputs

    @torch.enable_grad()  # ensure grads in possible no grad context for testing
    def forward_and_adapt(self, x, model, optimizer):
        """Forward and adapt model on batch of data.
        Measure entropy of the model prediction, take gradients, and update params.
        """
        # forward
        optimizer.zero_grad()
        outputs = model(x)
        
        loss = self.loss(outputs)
        loss.backward()
        optimizer.step()
        return outputs
    
    def loss(self, outputs):
        # (1) entropy
        ent_loss = softmax_entropy(outputs).mean(0)

        # (2) diversity
        softmax_out = F.softmax(outputs, dim=-1)
        msoftmax = softmax_out.mean(dim=0)
        ent_loss += torch.sum(msoftmax * torch.log(msoftmax + 1e-5))

        # (3) pseudo label
        # adapt
        py, y_prime = F.softmax(outputs, dim=-1).max(1)
        flag = py > self.beta
        clf_loss = F.cross_entropy(outputs[flag], y_prime[flag])

        loss = ent_loss + self.theta * clf_loss
        return loss

    def configure_model_optimizer(self, algorithm, alpha):
        adapted_algorithm = copy.deepcopy(algorithm)
        optimizer = torch.optim.Adam(
            adapted_algorithm.featurizer.parameters(), 
            # adapted_algorithm.classifier.parameters(), 
            lr=algorithm.hparams["lr"]  * alpha,
            weight_decay=algorithm.hparams['weight_decay']
        )
        return adapted_algorithm, optimizer

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer,
                                 self.model_state, self.optimizer_state)


class SHOTIM(SHOT):    
    def loss(self, outputs):
        # (1) entropy
        ent_loss = softmax_entropy(outputs).mean(0)

        # (2) diversity
        softmax_out = F.softmax(outputs, dim=-1)
        msoftmax = softmax_out.mean(dim=0)
        ent_loss += torch.sum(msoftmax * torch.log(msoftmax + 1e-5))

        return ent_loss

class AdaNPC(Algorithm):
    def __init__(self, input_shape, num_classes, num_domains, hparams, algorithm):
        """
        Hparams
        -------
        alpha (float) : learning rate coefficient
        beta (float) : threshold
        gamma (int) : number of updates
        """
        super().__init__(input_shape, num_classes, num_domains, hparams)
        from domainbed.knn import MomentumQueue

        self.beta = hparams['beta']
        self.model = algorithm
        self.classifier = MomentumQueue(self.model.featurizer.n_outputs, 1, temperature=hparams['temperature'], k=self.hparams['k'], classes=num_classes)

        # --- 细化统计计数器 ---
        self.total_samples = 0       # 遭遇的总样本数
        self.rejected_beta = 0       # 因置信度不足(conf < beta)被过滤的个数
        self.actually_stored = 0     # 最终成功进入记忆库的个数

    def forward(self, x, adapt=False):
        if adapt:
            outputs = self.forward_and_adapt(x)
        else:
            outputs = self.model.classifier(x)

        return outputs

    @torch.enable_grad()  # ensure grads in possible no grad context for testing
    def forward_and_adapt(self, x):
        """Forward and adapt model on batch of data.
        Measure entropy of the model prediction, take gradients, and update params.
        """
        # forward
        batch_size = x.size(0)
        self.total_samples += batch_size

        p = self.classifier(x)
        confidences, predict = p.softmax(1).max(1)
        mask_beta = (confidences >= self.beta)
        self.actually_stored += mask_beta.sum().item()
        self.rejected_beta += (batch_size - mask_beta.sum().item())
        predict = predict[mask_beta]

        if predict.shape[0] > 0:
            self.classifier.extend_test(x[mask_beta], predict)
        return p

    def predict(self, x, adapt=False):
        return self(x, adapt)

    def reset(self):
        self.classifier.memory = self.classifier.memory[:self.classifier.queue_size,:]
        self.classifier.memory_label = self.classifier.memory_label[:self.classifier.queue_size]
        self.total_samples = 0
        self.rejected_beta = 0
        self.actually_stored = 0

    def reset_params(self, hparams):
        self.beta = hparams['beta']
        self.classifier.k = hparams['k']
        self.classifier.temperature = hparams['temperature']
        self.reset()
    
    def get_detailed_stats(self):
        """获取当前过滤统计数据"""
        if self.total_samples == 0:
            return {
                'total_samples': 0,
                'rejected_beta': 0,
                'actually_stored': 0
            }
        return {
            'total_samples': self.total_samples,
            'rejected_beta': self.rejected_beta,
            'actually_stored': self.actually_stored,
        }
    


    

class ImprovedAdaNPC(AdaNPC):
    def __init__(self, input_shape, num_classes, num_domains, hparams, algorithm):
        super().__init__(input_shape, num_classes, num_domains, hparams, algorithm)
        # 使用改进后的 Queue
        from domainbed.knn import OptimizedMomentumQueue
        self.classifier = OptimizedMomentumQueue(
            self.model.featurizer.n_outputs, 
            1, 
            temperature=hparams['temperature'], 
            k=self.hparams['k'], 
            classes=num_classes,
            max_test_capacity=hparams.get('max_cap', 2000),
            dist_threshold=hparams.get('dist_th', 0.95)
        )

        # --- 新增统计变量 ---
        self.count_confident = 0  # 满足 beta 阈值的样本总数 (AdaNPC 原本想存的)
        self.count_consistent = 0 # 同时满足一致性校验的样本总数 (你实际存入的)
        self.count_total = 0      # 遭遇的总样本数
        # ------------------

    def forward_and_adapt(self, x):
        p_npc = self.classifier(x)
        conf_npc, pred_npc = p_npc.softmax(1).max(1)

        with torch.no_grad():
            p_param = self.model.classifier(x)
            _, pred_param = p_param.softmax(1).max(1)

        # 逻辑拆分以便统计
        mask_beta = (conf_npc >= self.beta)
        mask_consistency = (pred_npc == pred_param)
        
        # --- 更新统计计数 ---
        self.count_total += x.size(0)
        self.count_confident += mask_beta.sum().item()
        self.count_consistent += (mask_beta & mask_consistency).sum().item()
        # ------------------

        final_mask = mask_beta & mask_consistency
        if final_mask.any():
            self.classifier.extend_test_optimized(x[final_mask], pred_npc[final_mask])
        
        return p_npc
    
    # 新增一个方法：在测试结束或每个 Epoch 结束时调用
    def get_filtering_stats(self):
        if self.count_confident == 0:
            return 0.0
        # 过滤率 = (1 - 存入数/候选数)
        filter_rate = 1.0 - (self.count_consistent / self.count_confident)
        # print(f"\n[Diagnostic Stats]")
        # print(f"Total processed: {self.count_total}")
        # print(f"Confident candidates (Beta={self.beta}): {self.count_confident}")
        # print(f"Actually accepted (Consistent): {self.count_consistent}")
        # print(f"Filtering Rate: {filter_rate:.2%}")
        return filter_rate

    def reset_filter_stats(self):
        """重置统计数据，以便对下一个 domain 进行独立统计"""
        self.count_confident = 0
        self.count_consistent = 0
        self.count_total = 0

    # 原始方法
    # @torch.enable_grad()
    # def forward_and_adapt(self, x):
    #     """
    #     核心改进：使用软标签更新和熵权计算
    #     """
    #     # 1. 获取当前记忆库支持下的软预测结果 [B, C]
    #     p_soft = self.classifier(x) 
        
    #     # 获取置信度用于阈值过滤
    #     confidences, _ = p_soft.max(1)
        
    #     # 2. 计算熵权重 (Entropy-based Weighting)
    #     # 衡量当前预测的可靠性，PACS 的 Sketch 域通常熵较高
    #     with torch.no_grad():
    #         # 加上 1e-6 防止 log(0)
    #         entropy = -(p_soft * torch.log(p_soft + 1e-6)).sum(1)
    #         # 归一化权重：1.0 表示分布极度集中（可靠），0.0 表示均匀分布（不可靠）
    #         entropy_weight = 1.0 - (entropy / math.log(self.num_classes))
        
    #     # 3. 动态更新记忆库
    #     mask = confidences >= self.beta
    #     if mask.any():
    #         # 存储：特征、完整的概率分布、以及该样本的可靠性权重
    #         self.classifier.extend_test(
    #             x[mask], 
    #             p_soft[mask], 
    #             entropy_weight[mask]
    #         )
            
    #     return p_soft

    # 对“准入机制”进行 Margin 化改造
    
class AdaNPC_Soft(Algorithm):
    def __init__(self, input_shape, num_classes, num_domains, hparams, algorithm):
        super().__init__(input_shape, num_classes, num_domains, hparams)
        from domainbed.knn import SoftMomentumQueue  # 确保你已经更新了 knn.py

        self.beta = hparams['beta']
        self.model = algorithm
        self.num_classes = num_classes
        self.alpha_base = hparams.get('alpha', 0.5) # 新增：融合比例基准 (Base fusion weight)
        
        # 初始化我们重构后的软标签记忆库
        self.classifier = SoftMomentumQueue(
            self.model.featurizer.n_outputs, 
            1, 
            temperature=hparams['temperature'], 
            k=hparams['k'], 
            classes=num_classes
        )

        # --- 细化统计计数器 ---
        self.total_samples = 0       # 遭遇的总样本数
        self.rejected_beta = 0       # 因置信度不足(conf < beta)被过滤的个数
        self.actually_stored = 0     # 最终成功进入记忆库的个数

    def forward(self, x, adapt=False):
        # 保持与原始逻辑一致的路由
        if adapt:
            outputs = self.forward_and_adapt(x)
        else:
            # 基准模型推理
            outputs = self.model.classifier(x)
        return outputs

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        """
        存储与更新机制优化：仅引入 Margin 准入逻辑
        """
        # 1. 获取当前记忆库支持下的软预测结果 [B, C]
        batch_size = x.size(0)
        self.total_samples += batch_size
        p_soft = self.classifier(x) 
        
        # 2. 计算熵权重 (保持第一版逻辑)
        with torch.no_grad():
            # 加上 1e-6 防止 log(0)
            entropy = -(p_soft * torch.log(p_soft + 1e-6)).sum(1)
            # 归一化权重：1.0 表示分布极度集中（可靠），0.0 表示均匀分布（不可靠）
            entropy_weight = 1.0 - (entropy / math.log(self.num_classes))
            
            # --- 核心修改：计算 Margin (Top1 - Top2) ---
            # 衡量第一候选类和第二候选类的概率差距
            top_probs, _ = torch.topk(p_soft, k=2, dim=1)
            margin = top_probs[:, 0] - top_probs[:, 1]
        
        # 3. 动态更新记忆库
        # 注意：这里的 self.beta 现在代表 Margin 的门槛
        # 如果 self.beta = 0.3，意味着 Top1 必须比 Top2 高出 0.3 的概率才允许入库
        mask = margin >= self.beta 
        self.rejected_beta += (batch_size - mask.sum()).item()
        self.actually_stored += mask.sum().item()
        
        if mask.any():
            # 存储逻辑保持第一版完全一致，仅 mask 发生了变化
            self.classifier.extend_test(
                x[mask], 
                p_soft[mask], 
                entropy_weight[mask]
            )
            
        return p_soft

    def predict(self, x, adapt=False):
        # 保持不变，调用 forward
        return self(x, adapt)

    def reset(self):
        """
        重置逻辑需要适配 SoftMomentumQueue 的多个 Buffer
        """
        q_size = self.classifier.queue_size
        self.classifier.memory = self.classifier.memory[:q_size, :]
        self.classifier.memory_softmax = self.classifier.memory_softmax[:q_size, :]
        self.classifier.memory_weights = self.classifier.memory_weights[:q_size]
        # 重置索引到源域结束的位置
        self.classifier.index = 0 

        self.total_samples = 0   
        self.rejected_beta = 0      
        self.actually_stored = 0     


    def reset_params(self, hparams):
        """
        在超参数搜索（Sweep）时会被频繁调用
        """
        self.beta = hparams['beta']
        self.alpha_base = hparams.get('alpha', 0.5)
        self.classifier.k = hparams['k']
        self.classifier.temperature = hparams['temperature']
        self.reset()


    def get_detailed_stats(self):
        """获取当前过滤统计数据"""
        if self.total_samples == 0:
            return {
                'total_samples': 0,
                'rejected_beta': 0,
                'actually_stored': 0
            }
        return {
            'total_samples': self.total_samples,
            'rejected_beta': self.rejected_beta,
            'actually_stored': self.actually_stored,
        }

class AdaNPCBN(AdaNPC):
    def __init__(self, input_shape, num_classes, num_domains, hparams, algorithm):
        """
        Hparams
        -------
        alpha (float) : learning rate coefficient
        beta (float) : threshold
        gamma (int) : number of updates
        """
        super().__init__(input_shape, num_classes, num_domains, hparams, algorithm)
        from domainbed.knn import MomentumQueue

        self.beta = 0.1
        self.model = algorithm
        self.bn, self.optimizer = self.configure_model_optimizer(algorithm, alpha=0.01)
        self.steps = 3
        self.classifier = MomentumQueue(self.model.featurizer.n_outputs, 1, temperature=0.01, k=self.hparams['k'], classes=num_classes, eps_ball=1.1)
        self.model_state, self.optimizer_state =  copy_model_and_optimizer(self.model, self.optimizer)

    def reset_params(self, hparams):
        self.beta = hparams['beta']
        self.classifier.k = hparams['k']
        self.classifier.temperature = hparams['temperature']
        self.steps = hparams['gamma']
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer,
                                 self.model_state, self.optimizer_state)
        self.bn, self.optimizer = self.configure_model_optimizer(self.model, alpha=hparams['alpha'])
        self.reset()

    def forward(self, x, adapt=False):
        if adapt:
            for _ in range(self.steps):
                outputs = self.forward_and_adapt(x)
        else:
            outputs = self.model.classifier(x)
        return outputs

    @torch.enable_grad()  # ensure grads in possible no grad context for testing
    def forward_and_adapt(self, x):
        """Forward and adapt model on batch of data.
        Measure entropy of the model prediction, take gradients, and update params.
        """
        # forward
        x = self.bn(x)
        p = self.classifier(x)
        confidences, predict = p.softmax(1).max(1)
        predict = predict[confidences >= self.beta]
        if predict.shape[0] > 0:
            self.classifier.extend_test(x[confidences >= self.beta], predict)
        self.optimizer.zero_grad()
        loss = softmax_entropy(p).mean(0)
        loss.backward()
        self.optimizer.step()
        return p

    def configure_model_optimizer(self, algorithm, alpha):
        bn = nn.BatchNorm1d(algorithm.featurizer.n_outputs).cuda()
        optimizer = torch.optim.Adam(
            bn.parameters(), 
            lr=algorithm.hparams["lr"]*alpha,
            weight_decay=algorithm.hparams['weight_decay']
        )
        # adapted_algorithm.classifier.predict = lambda self, x: self(x)
        return bn, optimizer

class AdaNPC_CORAL(Algorithm):
    def __init__(self, input_shape, num_classes, num_domains, hparams, algorithm):
        super().__init__(input_shape, num_classes, num_domains, hparams)
        from domainbed.knn import MomentumQueue

        self.beta = hparams['beta']
        self.model = algorithm
        self.num_classes = num_classes
        
        # 记忆队列
        self.classifier = MomentumQueue(
            self.model.featurizer.n_outputs, 
            1, 
            temperature=hparams['temperature'], 
            k=self.hparams['k'], 
            classes=num_classes
        )

        # 注册源域统计量 (建议在训练结束时通过 set_source_stats 方法更新)
        feature_dim = self.model.featurizer.n_outputs
        self.register_buffer('source_mu', torch.zeros(feature_dim))
        self.register_buffer('source_cov', torch.eye(feature_dim))
        self.eps = 1e-5

    def set_source_stats(self, mu, cov):
        """用于初始化源域统计量"""
        self.source_mu.copy_(mu)
        self.source_cov.copy_(cov)

    def _coral_align(self, target_feat):
        """执行白化-着色变换 (CORAL)"""
        n = target_feat.shape[0]
        if n <= 1: return target_feat # Batch 太小无法计算协方差

        # 1. 计算目标域统计量
        target_mu = target_feat.mean(0, keepdim=True)
        target_centered = target_feat - target_mu
        target_cov = (target_centered.T @ target_centered) / (n - 1) + self.eps * torch.eye(target_feat.size(1)).to(target_feat.device)

        # 2. 白化 (Whitening) 目标域特征
        # 使用 SVD 计算协方差矩阵的幂: Sigma^(-1/2)
        u_t, s_t, v_t = torch.svd(target_cov)
        target_whitening_mat = u_t @ torch.diag(s_t.pow(-0.5)) @ v_t.T
        whitened_feat = target_centered @ target_whitening_mat

        # 3. 着色 (Coloring) 到源域分布
        # 使用 SVD 计算源域协方差矩阵的幂: Sigma^(1/2)
        u_s, s_s, v_s = torch.svd(self.source_cov)
        source_coloring_mat = u_s @ torch.diag(s_s.pow(0.5)) @ v_s.T
        
        # 4. 重新组合：着色并平移回源域中心
        aligned_feat = (whitened_feat @ source_coloring_mat) + self.source_mu
        return aligned_feat

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        """前向传播并进行特征对齐自适应"""
        # 1. 提取原始特征
        # 假设 self.model.featurizer(x) 获得 latent features
        z = x
        
        # 2. 特征漂移补偿 (CORAL 对齐)
        z_aligned = self._coral_align(z)
        
        # 3. 通过记忆队列分类 (注意：这里 classifier 接收的是对齐后的特征)
        # 此时计算的相似度是基于“被强行拉回到源域风格”后的特征
        p = self.classifier(z_aligned) 
        
        confidences, predict = p.softmax(1).max(1)
        
        # 4. 伪标签过滤与更新
        mask = confidences >= self.beta
        if mask.any():
            # 存入记忆库的也是对齐后的特征，保持空间一致性
            self.classifier.extend_test(z_aligned[mask], predict[mask])
            
        return p

    def forward(self, x, adapt=False):
        if adapt:
            return self.forward_and_adapt(x)
        else:
            # 非自适应模式下直接使用原分类器
            return self.model.classifier(x)

    def predict(self, x, adapt=False):
        return self(x, adapt)

    def reset(self):
        self.classifier.memory = self.classifier.memory[:self.classifier.queue_size,:]
        self.classifier.memory_label = self.classifier.memory_label[:self.classifier.queue_size]

    def reset_params(self, hparams):
        self.beta = hparams['beta']
        self.classifier.k = hparams['k']
        self.classifier.temperature = hparams['temperature']
        self.reset()

class AgreementAdaNPC(Algorithm):
    """
    Agreement-Guided AdaNPC

    Key idea:
        Use agreement (cosine similarity) between
        non-parametric KNN prediction and parametric
        linear classifier prediction as a gating signal
        for test-time memory update.
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams, algorithm):
        super().__init__(input_shape, num_classes, num_domains, hparams)
        from domainbed.knn import MomentumQueue

        self.beta = hparams['beta']          # confidence threshold
        self.tau = hparams['tau']            # agreement threshold

        self.model = algorithm               # frozen backbone + linear head

        self.classifier = MomentumQueue(
            self.model.featurizer.n_outputs,
            1,
            temperature=hparams['temperature'],
            k=hparams['k'],
            classes=num_classes
        )

    def forward(self, x, adapt=False):
        if adapt:
            return self.forward_and_adapt(x)
        else:
            return self.model.classifier(x)

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        """
        Forward and adapt with agreement-gated memory update.
        """

        # --------------------------------------------------
        # 1. Parametric classifier prediction (linear head)
        # --------------------------------------------------
        with torch.no_grad():
            p_lin = self.model.classifier(x)          # [B, C]
            p_lin = F.softmax(p_lin, dim=1)

        # --------------------------------------------------
        # 2. Non-parametric KNN prediction
        # --------------------------------------------------
        p_knn = self.classifier(x)                     # [B, C]
        p_knn_soft = F.softmax(p_knn, dim=1)

        # --------------------------------------------------
        # 3. Confidence from KNN
        # --------------------------------------------------
        conf, pred = p_knn_soft.max(dim=1)             # [B]

        # --------------------------------------------------
        # 4. Agreement: cosine similarity
        # --------------------------------------------------
        agreement = F.cosine_similarity(
            p_knn_soft, p_lin, dim=1
        )                                              # [B]

        # --------------------------------------------------
        # 5. Dual gating: confidence + agreement
        # --------------------------------------------------
        mask = (conf >= self.beta) & (agreement >= self.tau)

        if mask.any():
            self.classifier.extend_test(
                x[mask],
                pred[mask]
            )

        return p_knn

    def predict(self, x, adapt=False):
        return self(x, adapt)

    def reset(self):
        """
        Reset test-time memory to source initialization.
        """
        self.classifier.memory = self.classifier.memory[
            :self.classifier.queue_size, :
        ]
        self.classifier.memory_label = self.classifier.memory_label[
            :self.classifier.queue_size
        ]

    def reset_params(self, hparams):
        self.beta = hparams['beta']
        self.tau = hparams['tau']
        self.classifier.k = hparams['k']
        self.classifier.temperature = hparams['temperature']
        self.reset()

class AdaNPCPLATA(Algorithm):
    def __init__(self, input_shape, num_classes, num_domains, hparams, algorithm):
        """
        Hparams
        -------
        alpha (float) : learning rate coefficient
        beta (float) : confidence threshold
        gamma (int) : number of updates
        """
        super().__init__(input_shape, num_classes, num_domains, hparams)
        from domainbed.knn import MomentumQueue

        self.beta = hparams['beta']
        self.model = algorithm
        self.classifier = MomentumQueue(
            self.model.featurizer.n_outputs,
            1,
            temperature=hparams['temperature'],
            k=self.hparams['k'],
            classes=num_classes
        )
        # 平衡机制参数
        self.max_per_class = hparams.get('max_per_class', 100)  # 每类最大样本数
        # KNN权重列表，可用于实验
        # self.knn_weight = hparams.get('knn_weight', 0.5)

    def forward(self, x, adapt=False):
        if adapt:
            return self.forward_and_adapt(x)
        else:
            # 原始线性分类器输出
            return self.model.classifier(x)

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        """
        Forward + Adapt: supervised voting fusion
        Linear classifier supervises KNN.
        """
        # --------------------- 1. KNN logits ---------------------
        knn_logits = self.classifier(x)
        knn_prob = F.softmax(knn_logits, dim=1)
        knn_conf, knn_pred = knn_prob.max(1)

        # --------------------- 2. Linear logits ---------------------
        linear_logits = self.model.classifier(x)
        linear_prob = F.softmax(linear_logits, dim=1)
        _, lin_pred = linear_prob.max(1)

        # --------------------- 3. Memory bank update ---------------------
        # mask = (knn_conf >= self.beta) | (knn_pred == lin_pred)
        mask = (knn_conf >= self.beta) & (knn_pred == lin_pred)
        selected_x = x[mask]
        selected_y = knn_pred[mask]

        if selected_x.shape[0] > 0:
            for cls in torch.unique(selected_y):
                cls_mask = (selected_y == cls)
                cls_count = (self.classifier.memory_label == cls).sum()
                allowed = max(self.max_per_class - cls_count, 0)

                if allowed > 0:
                    add_x = selected_x[cls_mask][:allowed]
                    add_y = selected_y[cls_mask][:allowed]
                    self.classifier.extend_test(add_x, add_y)

        # --------------------- 4. Supervised Voting Fusion ---------------------
        # α: linear classifier 的权重（监督者）
        # β: knn 的权重（投票者）
        alpha = 0.5   # supervisor
        beta = 0.5    # voter

        # --------------------- 4. New Fusion Logic ---------------------
        # agreement = (knn_pred == lin_pred)

        # # 普通融合（用于一致样本）
        # fused_logits_normal = alpha * linear_prob + beta * knn_prob
        # fused_prob_normal = fused_logits_normal / (fused_logits_normal.sum(dim=1, keepdim=True) + 1e-12)

        # # 重新 KNN（用于不一致样本）
        # original_k = self.classifier.k
        # self.classifier.k = 2 * original_k
        # knn_logits2 = self.classifier(x)
        # self.classifier.k = original_k

        # knn_prob2 = F.softmax(knn_logits2, dim=1)

        # # 置信度比较
        # conf1 = knn_prob.max(1)[0]
        # conf2 = knn_prob2.max(1)[0]

        # # 选择更自信的 knn 结果
        # choose_knn2 = conf2 > conf1

        # # 初始化 final
        # final_prob = fused_prob_normal.clone()  # 一致样本直接用融合

        # # 对不一致样本按置信度选择 knn1 或 knn2
        # idx = ~agreement  # 只处理不一致样本

        # # 选择 knn1
        # final_prob[idx & (~choose_knn2)] = knn_prob[idx & (~choose_knn2)]

        # # 选择 knn2
        # final_prob[idx & choose_knn2] = knn_prob2[idx & choose_knn2]

        # return final_prob

        supervised_knn_logits = linear_prob * knn_logits
        supervised_prob = torch.softmax(supervised_knn_logits, dim=1)
        return supervised_prob

    def predict(self, x, adapt=False):
        return self(x, adapt)

    def reset(self):
        self.classifier.memory = self.classifier.memory[:self.classifier.queue_size, :]
        self.classifier.memory_label = self.classifier.memory_label[:self.classifier.queue_size]

    def reset_params(self, hparams):
        self.beta = hparams['beta']
        self.classifier.k = hparams['k']
        self.classifier.temperature = hparams['temperature']
        self.max_per_class = hparams.get('max_per_class', 100)
        self.reset()


class AdaNPC_DualFusion(Algorithm):
    """
    Dual-head Test-Time Adaptation with
    NPC-Linear Adaptive Fusion (Neighborhood Consistency)

    Compatible with use_featurer_cache = True
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams, algorithm):
        super().__init__(input_shape, num_classes, num_domains, hparams)

        self.beta = hparams['beta']
        self.alpha_min = hparams.get('alpha_min', 0.2)
        self.alpha_max = hparams.get('alpha_max', 0.8)

        # frozen source model (only keep classifier)
        self.model = algorithm
        self.linear_classifier = algorithm.classifier

        from domainbed.knn import MomentumQueueNew
        self.npc_classifier = MomentumQueueNew(
            feature_dim=algorithm.featurizer.n_outputs,
            queue_size=1,
            temperature=hparams['temperature'],
            k=hparams['k'],
            classes=num_classes
        )

    def forward(self, x, adapt=False):
        """
        x: feature tensor [B, D] (from feature cache)
        """
        if adapt:
            return self.forward_and_adapt(x)
        else:
            with torch.no_grad():
                return self.linear_classifier(x)

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        """
        x: feature tensor [B, D]
        """
        assert x.dim() == 2, f"Expected feature [B, D], got {x.shape}"
        f = x   # ⭐ 核心：x already is feature

        # ------------------------------------------
        # Dual-head prediction
        # ------------------------------------------
        p_npc = self.npc_classifier(f)                 # [B, C]
        npc_conf = self.npc_classifier.last_npc_conf   # [B]

        logits_lin = self.linear_classifier(f)
        p_lin = F.softmax(logits_lin, dim=1)

        # ------------------------------------------
        # Linear confidence (global)
        # ------------------------------------------
        lin_conf, _ = p_lin.max(dim=1)   # [B]
        # 或 entropy 版本（二选一即可）
        # lin_conf = 1.0 - softmax_entropy(p_lin) / math.log(p_lin.size(1))

        # ------------------------------------------
        # Dual-confidence adaptive weight
        # alpha = NPC consistency × (1 - linear confidence)
        # ------------------------------------------
        alpha = npc_conf * (1.0 - lin_conf)
        alpha = alpha.clamp(self.alpha_min, self.alpha_max)

        # ------------------------------------------
        # Adaptive fusion
        # ------------------------------------------
        p_fused = (
            alpha.unsqueeze(1) * p_npc
            + (1.0 - alpha.unsqueeze(1)) * p_lin
        )
        
        # ------------------------------------------
        # Update NPC memory
        # ------------------------------------------
        conf, pred = p_fused.max(dim=1)
        mask = (conf >= self.beta) & (alpha > self.alpha_min)
        if mask.any():
            self.npc_classifier.extend_test(f[mask], pred[mask])

        return p_fused
    

    def predict(self, x, adapt=False):
        return self(x, adapt)

    def reset(self):
        self.npc_classifier.memory = \
            self.npc_classifier.memory[:self.npc_classifier.queue_size]
        self.npc_classifier.memory_label = \
            self.npc_classifier.memory_label[:self.npc_classifier.queue_size]

    def reset_params(self, hparams):
        self.beta = hparams['beta']
        self.alpha_min = hparams.get('alpha_min', self.alpha_min)
        self.alpha_max = hparams.get('alpha_max', self.alpha_max)
        self.npc_classifier.k = hparams['k']
        self.npc_classifier.temperature = hparams['temperature']
        self.reset()


class DRMFull(Algorithm):
    def __init__(self, input_shape, num_classes, num_domains, hparams, algorithm):
        """
        Hparams
        -------
        alpha (float) : learning rate coefficient
        beta (float) : threshold
        gamma (int) : number of updates
        """
        super().__init__(input_shape, num_classes, num_domains, hparams)
        self.model, self.optimizer = self.configure_model_optimizer(algorithm, alpha=hparams['alpha'])
        self.beta = hparams['beta']
        self.steps = hparams['step']
        self.gamma = hparams['gamma']
        self.label = hparams['label']
        assert self.steps > 0, "tent requires >= 1 step(s) to forward and update"
        self.episodic = False
    
        # note: if the model is never reset, like for continual adaptation,
        # then skipping the state copy would save memory
        self.model_state, self.optimizer_state = \
            copy_model_and_optimizer(self.model, self.optimizer)

    def forward(self, x, adapt=False):
        if adapt:
            if self.episodic:
                self.reset()

            for _ in range(self.steps):
                if self.hparams['cached_loader']:
                    self.model.featurizer.eval()
                    outputs = self.forward_and_adapt(x, self.model, self.optimizer, cached_loader=self.hparams['cached_loader'])
                    self.model.featurizer.train()
                else:
                    outputs = self.forward_and_adapt(x, self.model, self.optimizer, cached_loader=self.hparams['cached_loader'])
                    
        else:
            if self.hparams['cached_loader']:
                outputs = self.model.classifier(x)
            else:
                outputs = self.model(x)
        return outputs

    @torch.enable_grad()  # ensure grads in possible no grad context for testing
    def forward_and_adapt(self, x, model, optimizer, cached_loader=False):
        """Forward and adapt model on batch of data.
        Measure entropy of the model prediction, take gradients, and update params.
        """
        # forward
        if not cached_loader:
            x = model.featurizer(x)
        if self.label == 'own':
            outputs = self.entropy_predict_label_individual_entropy(x, model, optimizer)
        elif self.label == 'last':
            outputs = self.entropy_predict_label_by_final(x, model, optimizer)
        elif self.label == 'uniform':
            outputs = self.entropy_predict_label_uniform(x, model, optimizer)
        elif self.label == 'drm':
            outputs = self.entropy_predict_label_drm(x, model, optimizer)
        else:
            raise NotImplementedError

        return outputs

    def entropy_predict(self, logits, model, optimizer):
        entropy = torch.tensor(1e10)
        result = None
        ents, y_hats = [], []
        loss = torch.zeros(1)
        for i in range(model.num_domains + 1):
            y_hat = model.classifier_list[i](logits)
            confidences, predict = y_hat.softmax(1).max(1)
            predict = predict[confidences >= self.beta]
            if predict.shape[0] > 0:
                if loss == 0:
                    loss = F.cross_entropy(y_hat[confidences >= self.beta], predict)
                else:
                    loss += F.cross_entropy(y_hat[confidences >= self.beta], predict)
            ent = model.softmax_entropy(y_hat).mean()
            ents.append(ent.item())

            y_hats.append(torch.nn.functional.normalize(y_hat, dim=0))
            if  ent < entropy:
                entropy = ent
                result = y_hat

        if loss > 0:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if self.gamma >=0 :
            com_result = torch.zeros(y_hat.shape[0], y_hat.shape[1]).cuda()
            weight = 1.0 / ( np.array(ents) ** self.gamma)
            weight /= np.sum(weight)
            
            for i in range(model.num_domains):
                com_result += weight[i] * y_hats[i]
            return com_result

        return result

    def entropy_predict_label_drm(self, logits, model, optimizer):
        result = None
        entropy, y_hats, y_hats_pre = torch.zeros((model.num_domains + 1, logits.shape[0])).cuda(), torch.zeros(model.num_domains + 1, logits.shape[0], model.num_class).cuda(), []
        loss = torch.zeros(1)
        for i in range(model.num_domains + 1):
            y_hat = model.classifier_list[i](logits)
            
            y_hats[i] = torch.nn.functional.softmax(y_hat, dim=1)
            y_hats_pre.append(y_hat)
            entropy[i] = model.softmax_entropy(y_hat)

        com_result = torch.zeros(y_hat.shape[0], y_hat.shape[1]).cuda()
        if self.gamma >=0 :
            weight = 1.0 / ( entropy ** self.gamma)
            weight = torch.nn.functional.normalize(weight, p=1, dim=0)
            for i in range(model.num_domains):
                com_result += torch.mul( y_hats[i].T, weight[i]).T
        else:
            for i in range(y_hats.shape[1]):
                idx = entropy[:,i].argmin()
                com_result[i] = y_hats[idx, i]

        confidences, predict = com_result.softmax(1).max(1)
        predict = predict[confidences >= self.beta]
        for i in range(model.num_domains + 1):
            if predict.shape[0] > 0:
                if loss == 0:
                    loss = F.cross_entropy(y_hats_pre[i][confidences >= self.beta], predict)
                else:
                    loss += F.cross_entropy(y_hats_pre[i][confidences >= self.beta], predict)
        if loss > 0:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    
        return com_result

    def entropy_predict_label_uniform(self, logits, model, optimizer):
        result = None
        entropy, y_hats, y_hats_pre = torch.zeros((model.num_domains + 1, logits.shape[0])).cuda(), torch.zeros(model.num_domains + 1, logits.shape[0], model.num_class).cuda(), []
        loss = torch.zeros(1)
        for i in range(model.num_domains + 1):
            y_hat = model.classifier_list[i](logits)
            
            y_hats[i] = torch.nn.functional.softmax(y_hat, dim=1)
            y_hats_pre.append(y_hat)
            entropy[i] = model.softmax_entropy(y_hat)
    
        y = y_hats.mean(dim=0)
        for i in range(model.num_domains + 1):
            confidences, predict = y.softmax(1).max(1)
            predict = predict[confidences >= self.beta]
            if predict.shape[0] > 0:
                if loss == 0:
                    loss = F.cross_entropy(y_hats_pre[i][confidences >= self.beta], predict)
                else:
                    loss += F.cross_entropy(y_hats_pre[i][confidences >= self.beta], predict)
        if loss > 0:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        com_result = torch.zeros(y_hat.shape[0], y_hat.shape[1]).cuda()
        if self.gamma >=0 :
            weight = 1.0 / ( entropy ** self.gamma)
            weight = torch.nn.functional.normalize(weight, p=1, dim=0)
            for i in range(model.num_domains):
                com_result += torch.mul( y_hats[i].T, weight[i]).T
        else:
            for i in range(y_hats.shape[1]):
                idx = entropy[:,i].argmin()
                com_result[i] = y_hats[idx, i]
        
        return com_result

    def entropy_predict_label_by_final(self, logits, model, optimizer):
        result = None
        entropy, y_hats = torch.zeros((model.num_domains + 1, logits.shape[0])).cuda(), torch.zeros(model.num_domains + 1, logits.shape[0], model.num_class).cuda()
        loss = torch.zeros(1)
        for i in range(model.num_domains + 1):
            y_hat = model.classifier_list[i](logits)
            y = model.classifier_list[-1](logits)
            confidences, predict = y.softmax(1).max(1)
            predict = predict[confidences >= self.beta]
            if predict.shape[0] > 0:
                if loss == 0:
                    loss = F.cross_entropy(y_hat[confidences >= self.beta], predict)
                else:
                    loss += F.cross_entropy(y_hat[confidences >= self.beta], predict)
            y_hats[i] = torch.nn.functional.softmax(y_hat, dim=1)
            entropy[i] = model.softmax_entropy(y_hat)

        if loss > 0:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        com_result = torch.zeros(y_hat.shape[0], y_hat.shape[1]).cuda()
        if self.gamma >=0 :
            weight = 1.0 / ( entropy ** self.gamma)
            weight = torch.nn.functional.normalize(weight, p=1, dim=0)
            for i in range(model.num_domains):
                com_result += torch.mul( y_hats[i].T, weight[i]).T
        else:
            for i in range(y_hats.shape[1]):
                idx = entropy[:,i].argmin()
                com_result[i] = y_hats[idx, i]
        
        return com_result

    def entropy_predict_label_individual_entropy(self, logits, model, optimizer):
        result = None
        entropy, y_hats = torch.zeros((model.num_domains + 1, logits.shape[0])).cuda(), torch.zeros(model.num_domains + 1, logits.shape[0], model.num_class).cuda()
        loss = torch.zeros(1)
        for i in range(model.num_domains + 1):
            y_hat = model.classifier_list[i](logits)
            confidences, predict = y_hat.softmax(1).max(1)
            predict = predict[confidences >= self.beta]
            if predict.shape[0] > 0:
                if loss == 0:
                    loss = F.cross_entropy(y_hat[confidences >= self.beta], predict)
                else:
                    loss += F.cross_entropy(y_hat[confidences >= self.beta], predict)
            y_hats[i] = torch.nn.functional.softmax(y_hat, dim=1)
            entropy[i] = model.softmax_entropy(y_hat)

        if loss > 0:
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        com_result = torch.zeros(y_hat.shape[0], y_hat.shape[1]).cuda()
        if self.gamma >=0 :
            weight = 1.0 / ( entropy ** self.gamma)
            weight = torch.nn.functional.normalize(weight, p=1, dim=0)
            for i in range(model.num_domains):
                com_result += torch.mul( y_hats[i].T, weight[i]).T
        else:
            for i in range(y_hats.shape[1]):
                idx = entropy[:,i].argmin()
                com_result[i] = y_hats[idx, i]
        
        return com_result

    def configure_model_optimizer(self, algorithm, alpha):
        adapted_algorithm = copy.deepcopy(algorithm)
        optimizer = torch.optim.Adam(
            adapted_algorithm.parameters(), 
            lr=algorithm.hparams["lr"]  * alpha,
            weight_decay=algorithm.hparams['weight_decay']
        )
        return adapted_algorithm, optimizer

    def predict(self, x, adapt=False):
        return self(x, adapt)

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer,
                                 self.model_state, self.optimizer_state)

class DRM(DRMFull):
    def configure_model_optimizer(self, algorithm, alpha):
        adapted_algorithm = copy.deepcopy(algorithm)
        optimizer = torch.optim.Adam(
            adapted_algorithm.classifier_list.parameters(), 
            lr=algorithm.hparams["lr"]  * alpha,
            weight_decay=algorithm.hparams['weight_decay']
        )
        return adapted_algorithm, optimizer

    def forward(self, x, adapt=False):
        if adapt:
            if self.episodic:
                self.reset()
            for _ in range(self.steps):
                self.model.featurizer.eval()
                outputs = self.forward_and_adapt(x, self.model, self.optimizer, cached_loader=self.hparams['cached_loader'])
                self.model.featurizer.train()
                    
        else:
            outputs = self.model.classifier(x)
        return outputs

class BatchEnsemble(nn.Module):
    def __init__(self, indim, outdim, ensemble_size, init_mode):
        super().__init__()
        self.ensemble_size = ensemble_size

        self.in_features = indim
        self.out_features = outdim

        # register parameters
        self.register_parameter(
            "weight", nn.Parameter(
                torch.Tensor(self.out_features, self.in_features)
            )
        )
        self.register_parameter(
            "bias", nn.Parameter(
                torch.Tensor(self.out_features)
            )
        )

        self.register_parameter(
            "alpha_be", nn.Parameter(
                torch.Tensor(self.ensemble_size, self.in_features)
            )
        )
        self.register_parameter(
            "gamma_be", nn.Parameter(
                torch.Tensor(self.ensemble_size, self.out_features)
            )
        )

        use_ensemble_bias = True
        if use_ensemble_bias and self.bias is not None:
            delattr(self, "bias")
            self.register_parameter("bias", None)
            self.register_parameter(
                "ensemble_bias", nn.Parameter(
                    torch.Tensor(self.ensemble_size, self.out_features)
                )
            )
        else:
            self.register_parameter("ensemble_bias", None)

        # initialize parameters
        self.init_mode = init_mode
        self.reset()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, D1 = x.size()
        r_x = x.unsqueeze(0).expand(self.ensemble_size, B, D1) #
        r_x = r_x.view(self.ensemble_size, -1, D1)
        r_x = r_x * self.alpha_be.view(self.ensemble_size, 1, D1)
        r_x = r_x.view(-1, D1)

        w_r_x = nn.functional.linear(r_x, self.weight, self.bias)

        _, D2 = w_r_x.size()
        s_w_r_x = w_r_x.view(self.ensemble_size, -1, D2)
        s_w_r_x = s_w_r_x * self.gamma_be.view(self.ensemble_size, 1, D2)
        if self.ensemble_bias is not None:
            s_w_r_x = s_w_r_x + self.ensemble_bias.view(self.ensemble_size, 1, D2)
        s_w_r_x = s_w_r_x.view(-1, D2)

        return s_w_r_x

    def reset(self):
        init_details = [0,1]
        initialize_tensor(self.weight, self.init_mode, init_details)
        initialize_tensor(self.alpha_be, self.init_mode, init_details)
        initialize_tensor(self.gamma_be, self.init_mode, init_details)
        if self.ensemble_bias is not None:
            initialize_tensor(self.ensemble_bias, "zeros")
        if self.bias is not None:
            initialize_tensor(self.bias, "zeros")

def initialize_tensor(
        tensor: torch.Tensor,
        initializer: str,
        init_values: List[float] = [],
    ) -> None:

    if initializer == "zeros":
        nn.init.zeros_(tensor)

    elif initializer == "ones":
        nn.init.ones_(tensor)

    elif initializer == "uniform":
        nn.init.uniform_(tensor, init_values[0], init_values[1])

    elif initializer == "normal":
        nn.init.normal_(tensor, init_values[0], init_values[1])

    elif initializer == "random_sign":
        with torch.no_grad():
            tensor.data.copy_(
                2.0 * init_values[1] * torch.bernoulli(
                    torch.zeros_like(tensor) + init_values[0]
                ) - init_values[1]
            )
    elif initializer == 'xavier_normal':
        torch.nn.init.xavier_normal_(tensor)

    elif initializer == 'kaiming_normal':
        torch.nn.init.kaiming_normal_(tensor)
    else:
        raise NotImplementedError(
            f"Unknown initializer: {initializer}"
        )

class TAST(Algorithm):
    def __init__(self, input_shape, num_classes, num_domains, hparams, algorithm):
        super().__init__(input_shape, num_classes, num_domains, hparams)
        # trained feature extractor and last linear classifier
        self.featurizer = algorithm.featurizer
        self.classifier = algorithm.classifier

        # store supports and corresponding labels
        warmup_supports = self.classifier.weight.data
        self.warmup_supports = warmup_supports
        warmup_prob = self.classifier(self.warmup_supports)
        self.warmup_labels = F.one_hot(warmup_prob.argmax(1), num_classes=num_classes).float()
        self.warmup_ent = softmax_entropy(warmup_prob)
        self.ent = self.warmup_ent.data

        self.supports = self.warmup_supports.data
        self.labels = self.warmup_labels.data

        # hparams
        self.filter_K = hparams['filter_K']
        self.steps = hparams['gamma']
        self.num_ensemble = hparams['num_ensemble']
        self.lr = hparams['lr']
        self.tau = hparams['tau']
        self.init_mode = hparams['init_mode']
        self.num_classes = num_classes
        self.k = hparams['k']

        # multiple projection heads and its optimizer
        self.mlps = BatchEnsemble(self.featurizer.n_outputs, self.featurizer.n_outputs // 4, self.num_ensemble,
                                  self.init_mode).cuda()
        self.optimizer = torch.optim.Adam(self.mlps.parameters(), lr=self.lr)

    def forward(self, x, adapt=False):
        if not self.hparams['cached_loader']:
            z = self.featurizer(x)
        else:
            z = x

        if adapt:
            p_supports = self.classifier(z)
            yhat = torch.nn.functional.one_hot(p_supports.argmax(1), num_classes=self.num_classes).float()
            ent = softmax_entropy(p_supports)

            # prediction
            self.supports = self.supports.to(z.device)
            self.labels = self.labels.to(z.device)
            self.ent = self.ent.to(z.device)
            self.supports = torch.cat([self.supports, z])
            self.labels = torch.cat([self.labels, yhat])
            self.ent = torch.cat([self.ent, ent])

        supports, labels = self.select_supports()

        for _ in range(self.steps):
            p = self.forward_and_adapt(z, supports, labels)

        return p

    def compute_logits(self, z, supports, labels, mlp):
        '''
        :param z: unlabeled test examples
        :param supports: support examples
        :param labels: labels of support examples
        :param mlp: multiple projection heads
        :return: classification logits of z
        '''
        B, dim = z.size()
        N, dim_ = supports.size()

        mlp_z = mlp(z)
        mlp_supports = mlp(supports)

        assert (dim == dim_)

        logits = torch.zeros(self.num_ensemble, B, self.num_classes).to(z.device)
        for ens in range(self.num_ensemble):
            temp_centroids = (labels / (labels.sum(dim=0, keepdim=True) + 1e-12)).T @ mlp_supports[
                                                                                    ens * N: (ens + 1) * N]

            # normalize
            temp_z = torch.nn.functional.normalize(mlp_z[ens * B: (ens + 1) * B], dim=1)
            temp_centroids = torch.nn.functional.normalize(temp_centroids, dim=1)

            logits[ens] = self.tau * temp_z @ temp_centroids.T  # [B,C]

        return logits

    def select_supports(self):
        ent_s = self.ent
        y_hat = self.labels.argmax(dim=1).long()
        filter_K = self.filter_K
        
        if filter_K == -1:
            indices = torch.LongTensor(list(range(len(ent_s)))).to(self.supports.device)  # 确保 indices 在正确的设备上
        else:
            indices = []
            indices1 = torch.LongTensor(list(range(len(ent_s)))).to(self.supports.device)  # 确保 indices1 在正确的设备上
            for i in range(self.num_classes):
                _, indices2 = torch.sort(ent_s[y_hat == i])
                indices.append(indices1[y_hat == i][indices2][:filter_K])
        
            indices = torch.cat(indices)

        # 确保在切片时所有张量都在同一设备上
        self.supports = self.supports[indices]
        self.labels = self.labels[indices]
        self.ent = self.ent[indices]
        
        return self.supports, self.labels

    @torch.enable_grad()
    def forward_and_adapt(self, z, supports, labels):
        # targets : pseudo labels, outputs: for prediction
        with torch.no_grad():
            targets, outputs = self.target_generation(z, supports, labels)

        self.optimizer.zero_grad()

        loss = None
        logits = self.compute_logits(z, supports, labels, self.mlps)

        for ens in range(self.num_ensemble):
            if loss is None:
                loss = F.kl_div(logits[ens].log_softmax(-1), targets[ens], reduction='batchmean')
            else:
                loss += F.kl_div(logits[ens].log_softmax(-1), targets[ens], reduction='batchmean')

        loss.backward()
        self.optimizer.step()

        return outputs  # outputs

    def reset(self):
        self.supports = self.warmup_supports.data
        self.labels = self.warmup_labels.data
        self.ent = self.warmup_ent.data

        self.mlps.reset()
        self.optimizer = torch.optim.Adam(self.mlps.parameters(), lr=self.lr)

        torch.cuda.empty_cache()

    # from https://jejjohnson.github.io/research_journal/snippets/numpy/euclidean/
    def euclidean_distance_einsum(self, X, Y):
        # X, Y [n, dim], [m, dim] -> [n,m]
        XX = torch.einsum('nd, nd->n', X, X)[:, None]  # [n, 1]
        YY = torch.einsum('md, md->m', Y, Y)  # [m]
        XY = 2 * torch.matmul(X, Y.T)  # [n,m]
        return XX + YY - XY

    def cosine_distance_einsum(self, X, Y):
        # X, Y [n, dim], [m, dim] -> [n,m]
        X = F.normalize(X, dim=1)
        Y = F.normalize(Y, dim=1)
        XX = torch.einsum('nd, nd->n', X, X)[:, None]  # [n, 1]
        YY = torch.einsum('md, md->m', Y, Y)  # [m]
        XY = 2 * torch.matmul(X, Y.T)  # [n,m]
        return XX + YY - XY

    def target_generation(self, z, supports, labels):
        # retrieve k nearest neighbors. from "https://github.com/csyanbin/TPN/blob/master/train.py"
        dist = self.cosine_distance_einsum(z, supports)
        W = torch.exp(-dist)  # [B, N]

        temp_k = self.filter_K if self.filter_K != -1 else supports.size(0) // self.num_classes
        k = min(self.k, temp_k)

        values, indices = torch.topk(W, k, sorted=False)  # [B, k]
        topk_indices = torch.zeros_like(W).scatter_(1, indices, 1)  # [B, N] 1 for topk, 0 for else
        temp_labels = self.compute_logits(supports, supports, labels, self.mlps)  # [ens, N, C]
        temp_labels_targets = F.one_hot(temp_labels.argmax(-1), num_classes=self.num_classes).float()  # [ens, N, C]
        temp_labels_outputs = torch.softmax(temp_labels, -1)  # [ens, N, C]

        topk_indices = topk_indices.unsqueeze(0).repeat(self.num_ensemble, 1, 1)  # [ens, B, N]

        # targets for pseudo labels. we use one-hot class distribution
        targets = torch.bmm(topk_indices, temp_labels_targets)  # [ens, B, C]
        targets = targets / (targets.sum(2, keepdim=True) + 1e-12)  # [ens, B, C]
        #targets = targets.mean(0)  # [B,C]

        # outputs for prediction
        outputs = torch.bmm(topk_indices, temp_labels_outputs)  # [ens, B, C]
        outputs = outputs / (outputs.sum(2, keepdim=True) + 1e-12)  # [ens, B, C]
        outputs = outputs.mean(0)  # [B,C]

        return targets, outputs

class TAST_BN(Algorithm):
    def __init__(self, input_shape, num_classes, num_domains, hparams, algorithm):
        super().__init__(input_shape, num_classes, num_domains, hparams)
        self.featurizer = algorithm.featurizer
        self.classifier = algorithm.classifier

        # store supports examples and corresponding labels. we store test example itself instead of the feature representations.
        self.supports = None
        self.labels = None
        self.ent = None

        # hparams
        self.filter_K = hparams['filter_K']

        # we restrict the size of support set
        if self.filter_K * num_classes >150 :
            self.filter_K = int(150 / num_classes)

        self.steps = hparams['gamma']
        self.lr = hparams['lr']
        self.tau = hparams['tau']
        self.num_classes = num_classes
        self.k = hparams['k']

        self.model, self.optimizer = self.configure_model_optimizer(algorithm)

        self.model_state, self.optimizer_state = \
            self.copy_model_and_optimizer(self.model, self.optimizer)


    def copy_model_and_optimizer(self, model, optimizer):
        """Copy the model and optimizer states for resetting after adaptation."""
        model_state = copy.deepcopy(model.state_dict())
        optimizer_state = copy.deepcopy(optimizer.state_dict())
        return model_state, optimizer_state

    def load_model_and_optimizer(self, model, optimizer, model_state, optimizer_state):
        """Restore the model and optimizer states from copies."""
        model.load_state_dict(model_state, strict=True)
        optimizer.load_state_dict(optimizer_state)

    def collect_params(self, model):
        params = []
        names = []
        for nm, m in model.named_modules():
            if isinstance(m, nn.BatchNorm2d):
                for np, p in m.named_parameters():
                    if np in ['weight', 'bias']:
                        params.append(p)
                        names.append(f"{nm}.{np}")
        return params, names

    def configure_model(self, model):
        model.train()
        model.requires_grad_(False)
        for m in model.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.requires_grad_(True)
                m.track_running_stats = False
                m.running_mean = None
                m.running_var = None
        return model

    def configure_model_optimizer(self, algorithm):
        adapted_algorithm = copy.deepcopy(algorithm)
        adapted_algorithm.featurizer = self.configure_model(adapted_algorithm.featurizer)
        params, param_names = self.collect_params(adapted_algorithm.featurizer)
        optimizer = torch.optim.Adam(params, lr=self.lr)

        return adapted_algorithm, optimizer

    def forward(self, x, adapt=False):
        if adapt:
            p_supports = self.model(x)
            yhat = torch.nn.functional.one_hot(p_supports.argmax(1), num_classes=self.num_classes).float()
            ent = softmax_entropy(p_supports)

            # prediction

            if self.supports is None:
                self.supports = x
                self.labels = yhat
                self.ent = ent
            else:
                self.supports = self.supports.to(x.device)
                self.labels = self.labels.to(x.device)
                self.ent = self.ent.to(x.device)
                self.supports = torch.cat([self.supports, x])
                self.labels = torch.cat([self.labels, yhat])
                self.ent = torch.cat([self.ent, ent])

        supports, labels = self.select_supports()

        for _ in range(self.steps):
            p = self.forward_and_adapt(x, supports, labels)

        return p

    def compute_logits(self, z, supports, labels):
        B, dim = z.size()
        N, dim_ = supports.size()

        temp_centroids = (labels / (labels.sum(dim=0, keepdim=True) + 1e-12)).T @ supports

        # normalize
        temp_z = torch.nn.functional.normalize(z, dim=1)
        temp_centroids = torch.nn.functional.normalize(temp_centroids, dim=1)

        logits = self.tau * temp_z @ temp_centroids.T  # [B,C]

        return logits

    def select_supports(self):
        ent_s = self.ent
        y_hat = self.labels.argmax(dim=1).long()
        filter_K = self.filter_K
        if filter_K == -1:
            indices = torch.LongTensor(list(range(len(ent_s))))
        else:
            indices = []
            indices1 = torch.LongTensor(list(range(len(ent_s))))
            for i in range(self.num_classes):
                _, indices2 = torch.sort(ent_s[y_hat == i])
                indices.append(indices1[y_hat == i][indices2][:filter_K])
            indices = torch.cat(indices)

        self.supports = self.supports[indices]
        self.labels = self.labels[indices]
        self.ent = self.ent[indices]

        return self.supports, self.labels

    @torch.enable_grad()
    def forward_and_adapt(self, x, supports, labels):
        feats = torch.cat((x, supports), 0)
        feats = self.model.featurizer(feats)
        z, supports = feats[:x.size(0)], feats[x.size(0):]
        del feats

        with torch.no_grad():
            targets, outputs = self.target_generation(z, supports, labels)

        self.optimizer.zero_grad()

        # PL with Ensemble
        logits = self.compute_logits(z, supports, labels)
        loss = F.kl_div(logits.log_softmax(-1), targets, reduction='batchmean')

        loss.backward()
        self.optimizer.step()

        return outputs

    def reset(self):
        self.supports = None
        self.labels = None
        self.ent = None
        self.load_model_and_optimizer(self.model, self.optimizer,
                                      self.model_state, self.optimizer_state)

    def euclidean_distance_einsum(self, X, Y):
        # X, Y [n, dim], [m, dim] -> [n,m]
        XX = torch.einsum('nd, nd->n', X, X)[:, None]  # [n, 1]
        YY = torch.einsum('md, md->m', Y, Y)  # [m]
        XY = 2 * torch.matmul(X, Y.T)  # [n,m]
        return XX + YY - XY

    def cosine_distance_einsum(self, X, Y):
        # X, Y [n, dim], [m, dim] -> [n,m]
        X = F.normalize(X, dim=1)
        Y = F.normalize(Y, dim=1)
        XX = torch.einsum('nd, nd->n', X, X)[:, None]  # [n, 1]
        YY = torch.einsum('md, md->m', Y, Y)  # [m]
        XY = 2 * torch.matmul(X, Y.T)  # [n,m]
        return XX + YY - XY

    def target_generation(self, z, supports, labels):
        dist = self.cosine_distance_einsum(z, supports)
        W = torch.exp(-dist)  # [B, N]

        temp_k = self.filter_K if self.filter_K != -1 else supports.size(0) // self.num_classes
        k = min(self.k, temp_k)

        values, indices = torch.topk(W, k, sorted=False)  # [B, k]
        topk_indices = torch.zeros_like(W).scatter_(1, indices, 1)  # [B, N] 1 for topk, 0 for else
        temp_labels = self.compute_logits(supports, supports, labels)  # [N, C]
        temp_labels_targets = F.one_hot(temp_labels.argmax(-1), num_classes=self.num_classes).float()  # [N, C]
        temp_labels_outputs = torch.softmax(temp_labels, -1)  # [N, C]

        targets = topk_indices @ temp_labels_targets
        outputs = topk_indices @ temp_labels_outputs

        targets = targets / (targets.sum(-1, keepdim=True) + 1e-12)
        outputs = outputs / (outputs.sum(-1, keepdim=True) + 1e-12)

        return targets, outputs


# === 包装成 DomainBed 算法 ===
# class ReCAPModel(nn.Module):
#     def __init__(self, featurizer, classifier):
#         super().__init__()
#         self.featurizer = featurizer
#         self.classifier = classifier

#     def forward(self, x):
#         return self.classifier(self.featurizer(x))
    
class ReCAP(Algorithm):
    """ReCAP as a test-time adaptation wrapper"""
    def __init__(self, input_shape, num_classes, num_domains, hparams, algorithm):
        super().__init__(input_shape, num_classes, num_domains, hparams)

        self.featurizer = algorithm.featurizer
        self.classifier = algorithm.classifier
        # self.model = ReCAPModel(self.featurizer, self.classifier)
        self.model, self.optimizer = self.configure_model_optimizer(algorithm, alpha=hparams['alpha'])

        self.recap = ReCAPCore(
            model=self.model,
            optimizer=self.optimizer,
            sigmas=torch.ones(self.classifier.weight.shape[1]),
            batch_size=hparams["batch_size"],
            steps=hparams.get("adapt_steps", 1),
            episodic=True,
            plpd_threshold=hparams.get("plpd_threshold", 0.3),
            weight_reg=hparams.get("weight_reg", 0.5),
            reweight_threshold=hparams.get("reweight_threshold", 3.0),
            weight_tau=hparams.get("weight_tau", 1.2),
        )
    def forward(self, x, adapt=False):
        if adapt:
            return self.recap(x)
        else:
            return self.model(x)

    def predict(self, x, adapt=False):
        return self(x, adapt)

    def configure_model_optimizer(self, algorithm, alpha):
        adapted_algorithm = copy.deepcopy(algorithm)
        adapted_algorithm.featurizer = configure_model(adapted_algorithm.featurizer)
        params, param_names = collect_params(adapted_algorithm.featurizer)
        optimizer = torch.optim.Adam(
            params,
            lr=algorithm.hparams["lr"] * alpha,
            weight_decay=algorithm.hparams['weight_decay']
        )
        return adapted_algorithm, optimizer
    def reset(self):
        self.recap.reset()

class EATA(Algorithm):
    """Entropy-aware Test-time Adaptation (EATA), DomainBed-style."""

    def __init__(self, input_shape, num_classes, num_domains, hparams, algorithm=None):
        super().__init__(input_shape, num_classes, num_domains, hparams)

        # 从训练好的 Algorithm（如 ERM）中提取模型结构
        self.featurizer = algorithm.featurizer
        self.classifier = algorithm.classifier

        self.network = EATAModel(
            featurizer=self.featurizer,
            classifier=self.classifier,
            steps=hparams.get("adapt_steps", 1),
            e_margin=hparams.get("e_margin", math.log(num_classes)/2 - 1),
            d_margin=hparams.get("d_margin", 0.05),
            fisher_alpha=hparams.get("fisher_alpha", 2000.0),
            episodic=hparams.get("episodic", True)
        )

        self.optimizer = torch.optim.SGD(
            self.network.get_adapt_params(),
            lr=hparams.get("lr", 1e-3),
            momentum=0.9,
            weight_decay=hparams.get("weight_decay", 0.0)
        )

        self.network.configure_model()
        self.network.copy_model_and_optimizer(self.optimizer)

    def update(self, minibatches, unlabeled=None):
        # 不用于训练
        raise NotImplementedError

    def predict(self, x):
        return self.network(x, adapt=False)

    def forward(self, x, adapt=False):
        return self.network(x, adapt=adapt)

    def reset(self):
        self.network.reset(self.optimizer)

def update_ema(ema, new_data):
    if ema is None:
        return new_data
    else:
        with torch.no_grad():
            return 0.9 * ema + 0.1 * new_data

def collect_sar_params(model):
    """
    Collect scale (weight) and shift (bias) parameters from normalization layers,
    excluding the final residual block (e.g., layer4 in ResNet50).
    """
    params = []
    for name, module in model.named_modules():
        # 跳过最后一个 residual block（layer4）以避免适应最深层特征
        if name.startswith("layer4"):
            continue

        if isinstance(module, (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)):
            for param_name, param in module.named_parameters():
                if param_name in ['weight', 'bias']:
                    params.append(param)

    return params

def configure_model_sar(model):
    model.train()
    model.requires_grad_(False)
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.requires_grad_(True)
            m.track_running_stats = False
            m.running_mean = None
            m.running_var = None
        elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
            m.requires_grad_(True)
    return model
            
class SAR(Algorithm):
    """SAR (ICLR 2023): Test-time Sharpness-Aware and Reliable entropy minimization"""

    def __init__(self, input_shape, num_classes, num_domains, hparams, algorithm=None):
        super().__init__(input_shape, num_classes, num_domains, hparams)
        # 从训练好的 Algorithm（如 ERM）中提取模型结构
        self.featurizer = algorithm.featurizer
        self.classifier = algorithm.classifier


        self.model = nn.Sequential(self.featurizer, self.classifier)

        self.model = configure_model_sar(self.model)
        self.margin_e0 = 0.4 * math.log(num_classes)
        self.reset_constant_em = hparams.get("sar_reset_threshold", 0.2)
        self.steps = hparams.get("sar_steps", 1)
        self.episodic = hparams.get("sar_episodic", True)

        sar_params = collect_sar_params(self.model)
        self.optimizer = SAM(sar_params, torch.optim.SGD, lr=hparams["lr"], momentum=0.9)

        self.model_state = deepcopy(self.model.state_dict())
        self.optimizer_state = deepcopy(self.optimizer.state_dict())

        self.ema = None

    def reset(self):
        self.model.load_state_dict(self.model_state)
        self.optimizer.load_state_dict(self.optimizer_state)
        self.ema = None

    def forward(self, x, adapt=True):
        if not self.training and adapt:
            if self.episodic:
                self.reset()
            for _ in range(self.steps):
                outputs, ema, reset_flag = self.forward_and_adapt(x)
                self.ema = ema
                if reset_flag:
                    self.reset()
            return outputs
        else:
            return self.model(x)
        
    @torch.enable_grad()
    def forward_and_adapt(self, x):
        self.optimizer.zero_grad()
        outputs = self.model(x)
        entropys = softmax_entropy(outputs)
        mask = (entropys < self.margin_e0)
        entropys = entropys[mask]
        loss = entropys.mean()
        loss.backward()

        self.optimizer.first_step(zero_grad=True)

        outputs_2 = self.model(x)
        entropys_2 = softmax_entropy(outputs_2)
        entropys_2 = entropys_2[mask]
        loss_second_value = entropys_2.detach().mean()
        filter_ids_2 = torch.where(entropys_2 < self.margin_e0)
        loss_second = entropys_2[filter_ids_2].mean()

        if not torch.isnan(loss_second):
            ema = update_ema(self.ema, loss_second.item())
        else:
            ema = self.ema

        loss_second.backward()
        self.optimizer.second_step(zero_grad=True)

        reset_flag = False
        if ema is not None and ema < self.reset_constant_em:
            # print("SAR: ema < threshold, resetting model.")
            reset_flag = True

        return outputs, ema, reset_flag

    @classmethod
    def check_input_shape(cls, input_shape):
        pass  # SAR assumes compatible backbone via base Algorithm

    def update(self, minibatches, unlabeled=None):
        all_x = torch.cat([x for x, y in minibatches])
        all_y = torch.cat([y for x, y in minibatches])
        preds = self.model(all_x)
        loss = self.loss_fn(preds, all_y)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return {'loss': loss.item()}

    def predict(self, x):
        return self.model(x)

    def to(self, device):
        super().to(device)
        self.model.to(device)

class DeYO(Algorithm):
    """DeYO test-time adaptation for DomainBed"""

    def __init__(self, input_shape, num_classes, num_domains, hparams, algorithm):
        super().__init__(input_shape, num_classes, num_domains, hparams)

        self.model, self.optimizer = self.configure_model_optimizer(algorithm, alpha=hparams['alpha'])
        self.steps = hparams['gamma']
        self.episodic = hparams.get("episodic", False)
        self.model_state, self.optimizer_state = copy_model_and_optimizer(self.model, self.optimizer)

        # augmentation settings
        self.aug_type = hparams.get("aug_type", "patch")
        self.patch_len = hparams.get("patch_len", 4)
        self.occlusion_size = hparams.get("occlusion_size", 8)
        self.row_start = hparams.get("row_start", 8)
        self.column_start = hparams.get("column_start", 8)

        # loss reweight
        self.reweight_ent = hparams.get("reweight_ent", 1.0)
        self.reweight_plpd = hparams.get("reweight_plpd", 1.0)

        # filtering options
        self.filter_ent = hparams.get("filter_ent", False)
        self.filter_plpd = hparams.get("filter_plpd", False)
        self.plpd_threshold = hparams.get("plpd_threshold", 0.01)

    def configure_model_optimizer(self, algorithm, alpha):
        adapted_algorithm = copy.deepcopy(algorithm)
        adapted_algorithm.featurizer = configure_model(adapted_algorithm.featurizer)
        params, param_names = collect_params(adapted_algorithm.featurizer)
        optimizer = torch.optim.Adam(
            params,
            lr=algorithm.hparams["lr"] * alpha,
            weight_decay=algorithm.hparams['weight_decay']
        )
        return adapted_algorithm, optimizer

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer,
                                 self.model_state, self.optimizer_state)

    def forward(self, x, adapt=False):
        if adapt:
            if self.episodic:
                self.reset()
            for _ in range(self.steps):
                if self.hparams.get("cached_loader", False):
                    outputs = self.forward_and_adapt(x, self.model.classifier, self.optimizer)
                else:
                    self.model.featurizer.eval()
                    outputs = self.forward_and_adapt(x, self.model, self.optimizer)
                    self.model.featurizer.train()
        else:
            if self.hparams.get("cached_loader", False):
                outputs = self.model.classifier(x)
            else:
                outputs = self.model(x)
        return outputs

    @torch.enable_grad()
    def forward_and_adapt(self, x, model, optimizer):
        """DeYO forward and two-stage adaptation"""
        optimizer.zero_grad()
        outputs = model(x)
        outputs_soft = F.softmax(outputs, dim=1)

        # Entropy loss
        loss_ent = softmax_entropy(outputs).mean(0)

        # Select pseudo-labels
        pred = outputs_soft.argmax(dim=1)
        pred_onehot = F.one_hot(pred, num_classes=outputs.shape[1]).float()

        # Generate augmented x_hat
        if self.aug_type == "patch":
            x_hat = generate_mask_patch(x, self.patch_len)
        elif self.aug_type == "pixel":
            x_hat = generate_mask_pixel(x)
        elif self.aug_type == "occ":
            x_hat = generate_mask_occ(x, self.occlusion_size, self.row_start, self.column_start)
        else:
            raise NotImplementedError(f"Aug type {self.aug_type} not supported")

        x_hat = x_hat.to(x.device)
        outputs_hat = model(x_hat)
        outputs_hat_soft = F.softmax(outputs_hat, dim=1)

        # Compute PLPD
        loss_plpd = compute_plpd(outputs_hat_soft, pred_onehot)

        # Filter if needed
        if self.filter_ent:
            mask_ent = (softmax_entropy(outputs) < 0.5).float()
            loss_ent = (loss_ent * mask_ent).sum() / mask_ent.sum().clamp(min=1.0)

        if self.filter_plpd:
            mask_plpd = (loss_plpd < self.plpd_threshold).float()
            loss_plpd = (loss_plpd * mask_plpd).sum() / mask_plpd.sum().clamp(min=1.0)
        else:
            loss_plpd = loss_plpd.mean(0)

        # Combined loss
        loss = self.reweight_ent * loss_ent + self.reweight_plpd * loss_plpd
        loss.backward()
        optimizer.step()

        return outputs

class MMAdapt(Algorithm):
    """
    MMAdapt: Test-time Adaptation using MMD with EMA and Reset support.
    """

    def __init__(self, input_shape, num_classes, num_domains, hparams, algorithm):
        super().__init__(input_shape, num_classes, num_domains, hparams)

        self.model, self.optimizer = self.configure_model_optimizer(algorithm, alpha=hparams['alpha'])
        self.network = self.model
        self.featurizer = self.model.featurizer
        self.classifier = self.model.classifier
        self.mmd_loss = MMDLoss(kernel_type="rbf")
        self.ema = copy.deepcopy(self.network)
        self.ema_decay = hparams.get("ema_decay", 0.999)

        # 注册 buffer 存储特征（源域样本）
        self.register_buffer("source_feats", torch.empty(0, self.featurizer.n_outputs))
        self.register_buffer("source_labels", torch.empty(0, dtype=torch.long))

        self.model_state, self.optimizer_state = \
            copy_model_and_optimizer(self.model, self.optimizer)
        self.reset()

    def predict(self, x):
        return self.network(x)

    def forward(self, x, adapt=False):
        if not adapt:
            return self.network(x)
        else:
            return self.adapt_batch(x)

    def _update_ema(self):
        """
        EMA 更新参数
        """
        for ema_param, param in zip(self.ema.parameters(), self.network.parameters()):
            ema_param.data.mul_(self.ema_decay).add_(param.data, alpha=1 - self.ema_decay)

    def adapt_batch(self, x):
        """
        测试时适应批次数据：使用 MMD loss 做一次优化，并返回预测
        """
        if self.source_feats.shape[0] == 0:
            return self.network(x)

        feats = self.featurizer(x)
        mmd = self.mmd_loss(feats, self.source_feats)

        self.optimizer.zero_grad()
        mmd.backward()
        self.optimizer.step()
        self._update_ema()

        return self.classifier(feats)
    
    def extend_source(self, z, y):
        """
        将传入的源域特征 z 和标签 y 扩展到源域缓存中。
        用于初始化 self.source_feats 和 self.source_labels。
        """
        z = z.detach()
        y = y.detach()
        if not hasattr(self, "source_feats") or self.source_feats is None:
            self.source_feats = z
            self.source_labels = y
        else:
            self.source_feats = torch.cat([self.source_feats, z], dim=0)
            self.source_labels = torch.cat([self.source_labels, y], dim=0)

    def configure_model_optimizer(self, algorithm, alpha):
        adapted_algorithm = copy.deepcopy(algorithm)
        adapted_algorithm.featurizer = configure_model(adapted_algorithm.featurizer)
        params, param_names = collect_params(adapted_algorithm.featurizer)
        optimizer = torch.optim.Adam(
            params, 
            lr=algorithm.hparams["lr"]*alpha,
            weight_decay=algorithm.hparams['weight_decay']
        )
        # adapted_algorithm.classifier.predict = lambda self, x: self(x)
        return adapted_algorithm, optimizer

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer,
                                 self.model_state, self.optimizer_state)
        self.ema = copy.deepcopy(self.model)  # ✅ 同步 EMA