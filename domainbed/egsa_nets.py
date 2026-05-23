import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights

# =========================================================
# 1. Gradient Reversal Layer (GRL)
# =========================================================
class ReverseLayerF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        # 梯度反转并乘以 alpha
        output = grad_output.neg() * ctx.alpha
        return output, None

def grl(x, alpha=1.0):
    return ReverseLayerF.apply(x, alpha)


# =========================================================
# 2. Pixel Difference Convolution (PDC)
# 用于提取更鲁棒的边缘特征，对光照变化不敏感
# =========================================================
class PDCConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(out_channels, in_channels, 3, 3)
        )
        nn.init.kaiming_normal_(self.weight, mode="fan_out")

    def forward(self, x):
        out_normal = F.conv2d(x, self.weight, padding=1)
        # 计算局部像素差分
        kernel_diff = self.weight.sum(dim=(2, 3), keepdim=True)
        out_diff = F.conv2d(x, kernel_diff, padding=0)
        return out_normal - out_diff


# =========================================================
# 3. Cleaner Edge Extractor (多尺度边缘提取器 - 升级版)
# =========================================================
class CleanerEdgeExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        # 分支1：精细特征 (提取细粒度轮廓)
        self.fine_branch = nn.Sequential(
            PDCConv(3, 16), 
            nn.BatchNorm2d(16), 
            nn.ReLU(inplace=True)
        )
        # 分支2：粗糙特征 (通过下采样抑制高频纹理噪声)
        self.coarse_branch = nn.Sequential(
            nn.AvgPool2d(kernel_size=3, stride=2, padding=1), 
            PDCConv(3, 16), 
            nn.BatchNorm2d(16), 
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False) 
        )
        
        # 融合层 (仅用于生成单通道边缘概率图，保留空间维度)
        self.fusion = nn.Sequential(
            nn.Conv2d(32, 1, kernel_size=1), 
            nn.Sigmoid() 
        )

        # 新增：域对抗特征编码器 (专门为 DANN 准备)
        # 接收 32 通道的拼接特征，提取更丰富的结构和拓扑信息
        self.domain_feat_extractor = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1)  # 输出维度: (B, 256)
        )

    def forward(self, x):
        feat_fine = self.fine_branch(x)
        feat_coarse = self.coarse_branch(x)
        
        # 拼接后的特征不仅包含边缘位置，还隐含了边缘的强度和走向 (B, 32, H, W)
        feat_cat = torch.cat([feat_fine, feat_coarse], dim=1) 
        
        # 1. 空间边缘图 (用于注意力残差注入) -> (B, 1, H, W)
        edge_map = self.fusion(feat_cat) 
        
        # 2. 高维拓扑特征 (用于对抗训练判别域) -> (B, 256)
        edge_feat = self.domain_feat_extractor(feat_cat) 
        
        return edge_map, edge_feat


# =========================================================
# 4. Edge Domain Discriminator (强化版)
# =========================================================
class EdgeDomainDiscriminator(nn.Module):
    def __init__(self, in_dim=256, num_domains=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.BatchNorm1d(128), # 对抗网络中加入 BN 增强稳定性
            nn.ReLU(inplace=True),
            
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            
            nn.Linear(64, num_domains)
        )

    def forward(self, x):
        return self.net(x)

# =========================================================
# 5. ResNet50_EGSA (核心残差注入主干)
# =========================================================
class ResNet50_EGSA(nn.Module):
    def __init__(self, num_classes=7, num_domains=3):
        super().__init__()

        # 加载官方预训练权重
        backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)

        # 实例化边缘分支和判别器
        self.edge_branch = CleanerEdgeExtractor()
        self.edge_discriminator = EdgeDomainDiscriminator(
            in_dim=256, num_domains=num_domains
        )

        # 核心：可学习的边缘残差注入权重，初始为0，保证初始等效于标准 ResNet
        self.gamma = nn.Parameter(torch.zeros(1))  

        # 拆解 ResNet50
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool

        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        self.avgpool = backbone.avgpool
        # 替换最后的分类头以匹配目标数据集类别数
        self.fc = nn.Linear(backbone.fc.in_features, num_classes)

    def forward(self, x, grl_lambda=1.0, return_feat=False):
        # ---------- Edge branch ----------
        edge_map, edge_feat = self.edge_branch(x)

        # ---------- Backbone Forward ----------
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.maxpool(out)

        out = self.layer1(out)
        out = self.layer2(out)

        # ==================================================
        # 边缘残差注入 (Edge-guided Structure Alignment)
        # 将边缘图下采样至当前特征图大小，并作为注意力权重注入
        # ==================================================
        mask = F.interpolate(edge_map, size=out.shape[2:], mode="bilinear", align_corners=False)
        out = out * (1 + self.gamma * mask)

        out = self.layer3(out)
        feat_map = self.layer4(out) # (B, 2048, 7, 7)

        # 全局池化与分类
        out_pool = self.avgpool(feat_map)
        out_flat = torch.flatten(out_pool, 1)
        logits = self.fc(out_flat)

        # ---------- Edge DANN ----------
        # 使用 GRL 将梯度反转，以学习领域不变的边缘特征
        edge_feat_grl = grl(edge_feat, grl_lambda)
        edge_domain_logits = self.edge_discriminator(edge_feat_grl)

        if return_feat:
            return logits, edge_map, edge_domain_logits, feat_map

        return logits, edge_map, edge_domain_logits
    
    def extract_features(self, x):
            # 提取边缘特征
            edge_map, _ = self.edge_branch(x)

            # 骨干网络前向
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.maxpool(out)
            out = self.layer1(out)
            out = self.layer2(out)

            # 边缘残差注入
            mask = F.interpolate(edge_map, size=out.shape[2:], mode="bilinear", align_corners=False)
            out = out * (1 + self.gamma * mask)

            out = self.layer3(out)
            feat_map = self.layer4(out)

            # 池化与展平，得到最终的特征向量 z
            out_pool = self.avgpool(feat_map)
            out_flat = torch.flatten(out_pool, 1)
            
            return out_flat

class TTAFeaturizerAdapter(nn.Module):
    """
    包装器：将 ResNet50_EGSA 的 extract_features 伪装成一个独立的特征提取模块，
    并自动暴露 n_outputs 供 TTA 使用。
    """
    def __init__(self, base_network):
        super().__init__()
        self.base_network = base_network
        # 动态获取特征维度 (ResNet50 默认是 2048)
        self.n_outputs = base_network.fc.in_features 

    def forward(self, x):
        # 只返回特征 z，满足 TTA 的 "z = network(x)" 要求
        return self.base_network.extract_features(x)