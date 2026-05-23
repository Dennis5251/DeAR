import torch
import torch.nn as nn
import torch.nn.functional as F
import math
# import faiss

class MomentumQueueClass(nn.Module):
    def __init__(self, feature_dim, queue_size, temperature, k, classes):
        super(MomentumQueue, self).__init__()
        self.queue_size = queue_size
        self.index = 0
        self.temperature = temperature
        self.k = k
        self.classes = classes

        # noinspection PyCallingNonCallable
        self.register_buffer('params', torch.tensor([-1]))
        stdv = 1. / math.sqrt(feature_dim / 3)
        memory = torch.rand(self.queue_size, feature_dim, requires_grad=False).mul_(2 * stdv).add_(-stdv)
        self.register_buffer('memory', memory)
        memory_label = torch.zeros(self.queue_size).long()
        self.register_buffer('memory_label', memory_label)
    
    def update_queue(self, k_all, k_label_all):
        with torch.no_grad():
            k_all = F.normalize(k_all)
            all_size = k_all.shape[0]
            out_ids = torch.fmod(torch.arange(all_size, dtype=torch.long).cuda() + self.index, self.queue_size)
            self.memory.index_copy_(0, out_ids, k_all)
            self.memory_label.index_copy_(0, out_ids, k_label_all)
            self.index = (self.index + all_size) % self.queue_size
    
    def forward(self, x, test=False):
        dist = torch.mm(F.normalize(x), self.memory.transpose(1, 0))    # B * Q, memory already normalized
        # compute cos similarity between each feature vector and feature bank ---> [B, N]
        sim_weight, sim_indices = torch.topk(dist, k=self.k)
        sim_labels = torch.gather(self.memory_label.expand(x.size(0), -1), dim=-1, index=sim_indices)
        # sim_weight = (sim_weight / self.temperature).exp()
        if not test:
            sim_weight = F.softmax(sim_weight / self.temperature, dim=1)
        else:
            sim_weight = F.softmax(sim_weight / 0.1, dim=1)

        # counts for each class
        one_hot_label = torch.zeros(x.size(0) * self.k, self.classes, device=sim_labels.device)
        # [B*K, C]
        one_hot_label = one_hot_label.scatter(dim=-1, index=sim_labels.view(-1, 1), value=1.0)
        # weighted score ---> [B, C]
        pred_scores = torch.sum(one_hot_label.view(x.size(0), -1, self.classes) * sim_weight.unsqueeze(dim=-1), dim=1)
        
        pred_scores = (pred_scores + 1e-5).clamp(max=1.0)
        return pred_scores


class MomentumQueue(nn.Module):
    def __init__(self, feature_dim, queue_size, temperature, k, classes, eps_ball=1.1):
        super(MomentumQueue, self).__init__()
        self.queue_size = queue_size
        self.index = 0
        self.temperature = temperature
        self.k = k
        self.classes = classes
        self.eps_ball = eps_ball

        # noinspection PyCallingNonCallable
        self.register_buffer('params', torch.tensor([-1]))
        stdv = 1. / math.sqrt(feature_dim / 3)
        memory = torch.rand(self.queue_size, feature_dim, requires_grad=False).mul_(2 * stdv).add_(-stdv)
        self.register_buffer('memory', memory)
        memory_label = torch.zeros(self.queue_size).long()
        self.register_buffer('memory_label', memory_label)
    
    def update_queue(self, k_all, k_label_all):
        with torch.no_grad():
            k_all = F.normalize(k_all)
            all_size = k_all.shape[0]
            out_ids = torch.fmod(torch.arange(all_size, dtype=torch.long).cuda() + self.index, self.queue_size)
            self.memory.index_copy_(0, out_ids, k_all)
            self.memory_label.index_copy_(0, out_ids, k_label_all)
            self.index = (self.index + all_size) % self.queue_size

    def extend_test(self, k_all, k_label_all):
        with torch.no_grad():
            k_all = F.normalize(k_all)
            self.memory = torch.cat([self.memory, k_all], dim=0)
            self.memory_label = torch.cat([self.memory_label, k_label_all], dim=0)
            
    def forward(self, x, test=False):
        dist = torch.mm(F.normalize(x), self.memory.transpose(1, 0))    # B * Q, memory already normalized
        max_batch_dist, _ = torch.max(dist, 1)
        # compute cos similarity between each feature vector and feature bank ---> [B, N]
        if self.eps_ball <= 1 and max_batch_dist.min() > self.eps_ball:
            sim_weight = torch.where(dist >= self.eps_ball, dist, torch.tensor(float("-inf")).float().to(x.device))
            sim_labels = self.memory_label.expand(x.size(0), -1)
            sim_weight = F.softmax(sim_weight / self.temperature, dim=1)
            # counts for each class
            one_hot_label = torch.zeros(x.size(0) * self.memory_label.shape[0], self.classes, device=sim_labels.device)
            # [B*K, C]
            one_hot_label = one_hot_label.scatter(dim=-1, index=sim_labels.contiguous().view(-1, 1), value=1.0)
            # weighted score ---> [B, C]
        else:
            sim_weight, sim_indices = torch.topk(dist, k=self.k)
            sim_labels = torch.gather(self.memory_label.expand(x.size(0), -1), dim=-1, index=sim_indices)
            sim_weight = F.softmax(sim_weight / self.temperature, dim=1)

            one_hot_label = torch.zeros(x.size(0) * self.k, self.classes, device=sim_labels.device)
            one_hot_label = one_hot_label.scatter(dim=-1, index=sim_labels.view(-1, 1), value=1.0)
        # weighted score ---> [B, C]
        pred_scores = torch.sum(one_hot_label.view(x.size(0), -1, self.classes) * sim_weight.unsqueeze(dim=-1), dim=1)
        
        pred_scores = (pred_scores + 1e-5).clamp(max=1.0)
        return pred_scores

class OptimizedMomentumQueue(MomentumQueue):
    def __init__(self, feature_dim, queue_size, temperature, k, classes, 
                 max_test_capacity=2000, dist_threshold=0.95):
        # 继承原有的初始化
        super().__init__(feature_dim, queue_size, temperature, k, classes)
        
        self.max_test_capacity = max_test_capacity  # 测试集存储上限
        self.dist_threshold = dist_threshold        # 多样性阈值：相似度高于此值则认为冗余
        self.test_index = 0                         # 用于测试阶段的循环覆盖

    def extend_test_optimized(self, k_all, k_label_all):
        """
        改进的存储扩展方法：包含多样性过滤和容量管理
        """
        with torch.no_grad():
            k_all = F.normalize(k_all)
            
            # 1. 计算待存入样本与当前 Memory 的相似度
            # dist shape: [新样本数, 当前存储总数]
            if self.memory.shape[0] > 0:
                sim_matrix = torch.mm(k_all, self.memory.transpose(1, 0))
                max_sim, _ = sim_matrix.max(dim=1)
                
                # 2. 多样性过滤：只保留相似度小于阈值的样本（即足够“新颖”的样本）
                keep_mask = max_sim < self.dist_threshold
                k_all = k_all[keep_mask]
                k_label_all = k_label_all[keep_mask]

            if k_all.shape[0] == 0:
                return

            # 3. 容量管理：如果超过设定上限，则采用 FIFO 或随机替换策略
            # 这里实现一个简单的 FIFO 循环替换机制，防止内存无限增长
            current_total = self.memory.shape[0]
            
            if current_total + k_all.shape[0] <= self.max_test_capacity:
                # 还有空间，直接拼接
                self.memory = torch.cat([self.memory, k_all], dim=0)
                self.memory_label = torch.cat([self.memory_label, k_label_all], dim=0)
            else:
                # 空间不足，替换掉最早进入测试 memory 的部分
                # 注意：这里假设 queue_size 之后的才是测试阶段加入的
                test_mem_start = self.queue_size 
                # 这里简化处理：直接拼接后截断，或者根据 test_index 覆盖
                # 为保证代码健壮性，这里采用逻辑更清晰的 cat 后截断
                combined_mem = torch.cat([self.memory, k_all], dim=0)
                combined_label = torch.cat([self.memory_label, k_label_all], dim=0)
                
                # 保留最新的 max_test_capacity 个测试样本（加上原始的 queue 样本）
                keep_num = self.max_test_capacity + self.queue_size
                self.memory = combined_mem[-keep_num:]
                self.memory_label = combined_label[-keep_num:]

class SoftMomentumQueue(nn.Module):
    def __init__(self, feature_dim, queue_size, temperature, k, classes):
        super(SoftMomentumQueue, self).__init__()
        self.queue_size = queue_size
        self.index = 0
        self.temperature = temperature
        self.k = k
        self.classes = classes

        self.register_buffer('memory', torch.zeros(queue_size, feature_dim))
        # 创新点：将 memory_label 从 (size,) 的 Long 改为 (size, classes) 的 Float
        self.register_buffer('memory_softmax', torch.zeros(queue_size, classes))
        # 创新点：存储每个样本的熵权重 (size,)
        self.register_buffer('memory_weights', torch.ones(queue_size))

    def extend_test(self, features, soft_labels, entropy_weights=None):
        """
        创新点更新逻辑：
        soft_labels: 模型预测的完整概率分布 [B, C]
        entropy_weights: 基于信息熵计算的权重 [B]
        """
        with torch.no_grad():
            features = F.normalize(features)
            if entropy_weights is None:
                entropy_weights = torch.ones(features.size(0)).to(features.device)
            
            self.memory = torch.cat([self.memory, features], dim=0)
            self.memory_softmax = torch.cat([self.memory_softmax, soft_labels], dim=0)
            self.memory_weights = torch.cat([self.memory_weights, entropy_weights], dim=0)

    def forward(self, x):
        # 1. 计算余弦相似度
        dist = torch.mm(F.normalize(x), self.memory.transpose(1, 0)) # [B, Memory_Size]
        
        # 2. 获取 Top-K 近邻
        sim_weight, sim_indices = torch.topk(dist, k=self.k) # [B, K]
        
        # 3. 提取近邻的软标签和它们入库时的权重
        # sim_indices: [B, K]
        # batch_soft_labels: [B, K, C]
        batch_soft_labels = self.memory_softmax[sim_indices] 
        # batch_entry_weights: [B, K]
        batch_entry_weights = self.memory_weights[sim_indices]

        # 4. 创新点：多重加权聚合
        # a) 相似度权重: softmax 后的 sim_weight
        sim_weight = F.softmax(sim_weight / self.temperature, dim=1) # [B, K]
        
        # b) 融合更新：最终得分 = Σ (相似度权重 * 入库权重 * 软标签分布)
        # 结合了推理时的即时相似度和入库时的长期置信度
        combined_weight = sim_weight * batch_entry_weights # [B, K]
        
        # pred_scores: [B, C]
        pred_scores = torch.sum(batch_soft_labels * combined_weight.unsqueeze(-1), dim=1)
        
        # 归一化输出
        pred_scores = F.normalize(pred_scores, p=1, dim=1)
        return pred_scores
def moment_update(model, model_ema, m):
    """ model_ema = m * model_ema + (1 - m) model """
    for p1, p2 in zip(model.module.encoder.parameters(), model_ema.parameters()):
        p2.data.mul_(m).add_(1 - m, p1.detach().data)

class MomentumQueueNew(nn.Module):
    """
    MomentumQueueNew:
    - Drop-in replacement for MomentumQueue
    - NPC prediction + neighborhood consistency alpha
    """

    def __init__(self, feature_dim, queue_size, temperature, k, classes, eps_ball=1.1):
        super().__init__()

        self.queue_size = queue_size
        self.index = 0
        self.temperature = temperature
        self.k = k
        self.classes = classes
        self.eps_ball = eps_ball

        # DomainBed compatibility
        self.register_buffer('params', torch.tensor([-1]))

        stdv = 1. / math.sqrt(feature_dim / 3)
        memory = torch.rand(queue_size, feature_dim, requires_grad=False)
        memory = memory.mul_(2 * stdv).add_(-stdv)
        self.register_buffer('memory', F.normalize(memory, dim=1))

        memory_label = torch.zeros(queue_size).long()
        self.register_buffer('memory_label', memory_label)

        # store npc_conf for fusion
        self.last_npc_conf = None

    # --------------------------------------------------
    # queue update (unchanged)
    # --------------------------------------------------
    def update_queue(self, k_all, k_label_all):
        with torch.no_grad():
            k_all = F.normalize(k_all)
            all_size = k_all.shape[0]
            out_ids = torch.fmod(
                torch.arange(all_size, device=k_all.device) + self.index,
                self.queue_size
            )
            self.memory.index_copy_(0, out_ids, k_all)
            self.memory_label.index_copy_(0, out_ids, k_label_all)
            self.index = (self.index + all_size) % self.queue_size

    def extend_test(self, k_all, k_label_all):
        with torch.no_grad():
            k_all = F.normalize(k_all)
            self.memory = torch.cat([self.memory, k_all], dim=0)
            self.memory_label = torch.cat([self.memory_label, k_label_all], dim=0)

    # --------------------------------------------------
    # forward: NPC logits + consistency alpha
    # --------------------------------------------------
    def forward(self, x, test=False):
        """
        Args:
            x: (B, D) features
        Returns:
            pred_scores: (B, C) NPC class support
        """
        x = F.normalize(x, dim=1)
        dist = torch.mm(x, self.memory.t())  # cosine similarity

        # ---------- neighbor selection ----------
        sim_weight, sim_indices = torch.topk(dist, k=self.k, dim=1)
        sim_labels = torch.gather(
            self.memory_label.expand(x.size(0), -1),
            dim=1,
            index=sim_indices
        )

        # temperature
        temp = self.temperature if not test else 0.1
        sim_weight = F.softmax(sim_weight / temp, dim=1)

        # ---------- vote ----------
        one_hot = torch.zeros(
            x.size(0) * self.k,
            self.classes,
            device=x.device
        )
        one_hot.scatter_(1, sim_labels.view(-1, 1), 1.0)

        pred_scores = torch.sum(
            one_hot.view(x.size(0), self.k, self.classes)
            * sim_weight.unsqueeze(-1),
            dim=1
        )

        pred_scores = (pred_scores + 1e-5)
        pred_scores = pred_scores / pred_scores.sum(dim=1, keepdim=True)

        # ---------- consistency (NPC only) ----------
        entropy = -torch.sum(
            pred_scores * torch.log(pred_scores + 1e-6),
            dim=1
        )
        npc_conf = 1.0 - entropy / math.log(self.classes)
        self.last_npc_conf = npc_conf.clamp(0.0, 1.0).detach()

        return pred_scores