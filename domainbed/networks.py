# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models

from torch.nn.utils.fusion import fuse_conv_bn_eval
import torchvision.models as models

from domainbed.lib import misc
from domainbed.lib import wide_resnet
from domainbed.lib import big_transfer
from domainbed.lib import vision_transformer
from domainbed.lib import mlp_mixer

def remove_batch_norm_from_resnet(model):
    fuse = torch.nn.utils.fusion.fuse_conv_bn_eval
    model.eval()

    model.conv1 = fuse(model.conv1, model.bn1)
    model.bn1 = Identity()

    for name, module in model.named_modules():
        if name.startswith("layer") and len(name) == 6:
            for b, bottleneck in enumerate(module):
                for name2, module2 in bottleneck.named_modules():
                    if name2.startswith("conv"):
                        bn_name = "bn" + name2[-1]
                        setattr(bottleneck, name2,
                                fuse(module2, getattr(bottleneck, bn_name)))
                        setattr(bottleneck, bn_name, Identity())
                if isinstance(bottleneck.downsample, torch.nn.Sequential):
                    bottleneck.downsample[0] = fuse(bottleneck.downsample[0],
                                                    bottleneck.downsample[1])
                    bottleneck.downsample[1] = Identity()
    model.train()
    return model

def remove_batch_norm_from_densenet(model):
    """
    等价于 remove_batch_norm_from_resnet，但适配 DenseNet。
    作用：把每个 (Conv → BN) 融合成新的 Conv，再把 BN 替换成 Identity。
    """
    model.eval()

    # 处理第一个卷积 + BN
    model.features.conv0 = fuse_conv_bn_eval(model.features.conv0,
                                             model.features.norm0)
    model.features.norm0 = Identity()

    # 遍历所有 DenseBlock 里的 DenseLayer
    for block in model.features.children():
        if not isinstance(block, nn.modules.denseblock._DenseBlock):
            continue
        for layer in block.children():
            # 每个 DenseLayer 内部是: norm1 -> relu -> conv1 -> norm2 -> relu -> conv2
            layer.norm1 = Identity()
            layer.norm2 = Identity()
            layer.conv1 = fuse_conv_bn_eval(layer.conv1, layer.norm1)
            layer.conv2 = fuse_conv_bn_eval(layer.conv2, layer.norm2)

    # 处理最后的 transition layers（如果有）
    for name, module in model.features.named_children():
        if name.startswith('transition'):
            # transition: norm → conv → pool
            module.norm = Identity()
            module.conv = fuse_conv_bn_eval(module.conv, module.norm)

    model.train()
    return model

class Identity(nn.Module):
    """An identity layer"""
    def __init__(self):
        super(Identity, self).__init__()

    def forward(self, x):
        return x


class SqueezeLastTwo(nn.Module):
    """A module which squeezes the last two dimensions, ordinary squeeze can be a problem for batch size 1"""
    def __init__(self):
        super(SqueezeLastTwo, self).__init__()

    def forward(self, x):
        return x.view(x.shape[0], x.shape[1])


class MLP(nn.Module):
    """Just  an MLP"""
    def __init__(self, n_inputs, n_outputs, hparams):
        super(MLP, self).__init__()
        self.input = nn.Linear(n_inputs, hparams['mlp_width'])
        self.dropout = nn.Dropout(hparams['mlp_dropout'])
        self.hiddens = nn.ModuleList([
            nn.Linear(hparams['mlp_width'],hparams['mlp_width'])
            for _ in range(hparams['mlp_depth']-2)])
        self.output = nn.Linear(hparams['mlp_width'], n_outputs)
        self.n_outputs = n_outputs

    def forward(self, x):
        x = self.input(x)
        x = self.dropout(x)
        x = F.relu(x)
        for hidden in self.hiddens:
            x = hidden(x)
            x = self.dropout(x)
            x = F.relu(x)
        x = self.output(x)
        return x


class ResNet(torch.nn.Module):
    """ResNet with the softmax chopped off and the batchnorm frozen"""
    def __init__(self, input_shape, hparams):
        super(ResNet, self).__init__()
        if hparams['backbone'] == 'resnet18':
            self.network = torchvision.models.resnet18(pretrained=True)
            self.n_outputs = 512
            self.disable_bn = True
        elif hparams['backbone'] == 'resnet50':
            self.network = torchvision.models.resnet50(pretrained=True)
            self.n_outputs = 2048
            self.disable_bn = True
        elif hparams['backbone'] == 'resnet18-BN':
            self.network = torchvision.models.resnet18(pretrained=True)
            self.n_outputs = 512
            self.disable_bn = False
        elif hparams['backbone'] == 'resnet50-BN':
            self.network = torchvision.models.resnet50(pretrained=True)
            self.n_outputs = 2048
            self.disable_bn = False

        if self.disable_bn:
            self.network = remove_batch_norm_from_resnet(self.network)

        # adapt number of channels
        nc = input_shape[0]
        if nc != 3:
            tmp = self.network.conv1.weight.data.clone()

            self.network.conv1 = nn.Conv2d(
                nc, 64, kernel_size=(7, 7),
                stride=(2, 2), padding=(3, 3), bias=False)

            for i in range(nc):
                self.network.conv1.weight.data[:, i, :, :] = tmp[:, i % 3, :, :]

        # save memory
        del self.network.fc
        self.network.fc = Identity()
        if self.disable_bn:
            self.freeze_bn()
        self.hparams = hparams
        self.dropout = nn.Dropout(hparams['resnet_dropout'])

    def forward(self, x):
        """Encode x into a feature vector of size n_outputs."""
        return self.dropout(self.network(x))

    def train(self, mode=True):
        """
        Override the default train() to freeze the BN parameters
        """
        super().train(mode)
        if self.disable_bn:
            self.freeze_bn()
 
    def freeze_bn(self):
        for m in self.network.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()

class DenseNet(nn.Module):
    """
    DenseNet with the classifier chopped off and batchnorm optionally frozen.
    Supports: densenet121, densenet169, densenet201
    """
    def __init__(self, input_shape, hparams):
        super(DenseNet, self).__init__()

        # 1. 根据 backbone 关键字选择网络
        backbone = hparams.get('backbone', 'densenet121')
        if backbone == 'densenet121':
            self.network = models.densenet121(pretrained=True)
            self.n_outputs = 1024
        elif backbone == 'densenet169':
            self.network = models.densenet169(pretrained=True)
            self.n_outputs = 1664
        elif backbone == 'densenet201':
            self.network = models.densenet201(pretrained=True)
            self.n_outputs = 1920
        else:
            raise ValueError(f"Unknown DenseNet variant: {backbone}")

        # 2. 是否冻结 BN
        self.disable_bn = hparams.get('densenet_freeze_bn', False)
        if self.disable_bn:
            self.network = remove_batch_norm_from_densenet(self.network)

        # 3. 适配输入通道数（非 RGB）
        nc = input_shape[0]
        if nc != 3:
            old_conv = self.network.features.conv0
            new_conv = nn.Conv2d(
                nc, old_conv.out_channels,
                kernel_size=old_conv.kernel_size,
                stride=old_conv.stride,
                padding=old_conv.padding,
                bias=False)
            # 复制权重（循环映射到前 3 个通道）
            with torch.no_grad():
                for i in range(nc):
                    new_conv.weight[:, i] = old_conv.weight[:, i % 3]
            self.network.features.conv0 = new_conv

        # 4. 去掉最后的 classifier 层
        self.network.classifier = Identity()

        # 5. 可选 dropout
        self.dropout = nn.Dropout(hparams.get('densenet_dropout', 0.0))

    def forward(self, x):
        features = self.network(x)          # [B, n_outputs, 7, 7] -> global avg
        features = torch.flatten(features, 1)
        return self.dropout(features)

    # -------------- BN 冻结 --------------
    def train(self, mode=True):
        super().train(mode)
        if self.disable_bn:
            self._freeze_bn()

    def _freeze_bn(self):
        for m in self.modules():
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
                m.eval()

class MNIST_CNN(nn.Module):
    """
    Hand-tuned architecture for MNIST.
    Weirdness I've noticed so far with this architecture:
    - adding a linear layer after the mean-pool in features hurts
        RotatedMNIST-100 generalization severely.
    """
    n_outputs = 128

    def __init__(self, input_shape):
        super(MNIST_CNN, self).__init__()
        self.conv1 = nn.Conv2d(input_shape[0], 64, 3, 1, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(128, 128, 3, 1, padding=1)
        self.conv4 = nn.Conv2d(128, 128, 3, 1, padding=1)

        self.bn0 = nn.GroupNorm(8, 64)
        self.bn1 = nn.GroupNorm(8, 128)
        self.bn2 = nn.GroupNorm(8, 128)
        self.bn3 = nn.GroupNorm(8, 128)

        self.avgpool = nn.AdaptiveAvgPool2d((1,1))
        self.squeezeLastTwo = SqueezeLastTwo()

    def forward(self, x):
        x = self.conv1(x)
        x = F.relu(x)
        x = self.bn0(x)

        x = self.conv2(x)
        x = F.relu(x)
        x = self.bn1(x)

        x = self.conv3(x)
        x = F.relu(x)
        x = self.bn2(x)

        x = self.conv4(x)
        x = F.relu(x)
        x = self.bn3(x)

        x = self.avgpool(x)
        x = self.squeezeLastTwo(x)
        return x


class ContextNet(nn.Module):
    def __init__(self, input_shape):
        super(ContextNet, self).__init__()

        # Keep same dimensions
        padding = (5 - 1) // 2
        self.context_net = nn.Sequential(
            nn.Conv2d(input_shape[0], 64, 5, padding=padding),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, 5, padding=padding),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 1, 5, padding=padding),
        )

    def forward(self, x):
        return self.context_net(x)


def Featurizer(input_shape, hparams):
    """Auto-select an appropriate featurizer for the given input shape."""
    if len(input_shape) == 1:
        return MLP(input_shape[0], 128, hparams)
    elif input_shape[1:3] == (28, 28):
        return MNIST_CNN(input_shape)
    elif input_shape[1:3] == (32, 32):
        return wide_resnet.Wide_ResNet(input_shape, 16, 2, 0.)
    elif input_shape[1:3] == (224, 224) and hparams['backbone'] in ['resnet50', 'resnet18', 'resnet50-BN', 'resnet18-BN']:
        return ResNet(input_shape, hparams)
    elif input_shape[1:3] == (224, 224) and hparams['backbone'] in ['densenet121', 'densenet169', 'densenet201']:
        return DenseNet(input_shape, hparams)
    elif input_shape[1:3] == (224, 224) and 'ViT-' in hparams['backbone']:
        return vision_transformer.ViT2(input_shape, hparams)
    elif input_shape[1:3] == (224, 224) and hparams['backbone'] in ['B_16', 'B_32', 'L_16', 'L_32']:
        return vision_transformer.ViT(input_shape, hparams)
    elif input_shape[1:3] == (224, 224) and 'dino' in hparams['backbone']:
        return vision_transformer.DINO(input_shape, hparams)
    elif input_shape[1:3] == (224, 224) and 'DeiT' in hparams['backbone']:
        return vision_transformer.DeiT(input_shape, hparams)
    elif input_shape[1:3] == (224, 224) and 'HViT' in hparams['backbone']:
        return vision_transformer.HybridViT(input_shape, hparams)
    elif input_shape[1:3] == (224, 224) and 'Mixer' in hparams['backbone']:
        return mlp_mixer.MLPMixer(input_shape, hparams)
    elif input_shape[1:3] == (224, 224) and 'BiT' in hparams['backbone']:
        return big_transfer.BiT(input_shape, hparams)
    else:
        raise NotImplementedError


def Classifier(in_features, out_features, is_nonlinear=False):
    if is_nonlinear:
        return torch.nn.Sequential(
            torch.nn.Linear(in_features, in_features // 2),
            torch.nn.ReLU(),
            torch.nn.Linear(in_features // 2, in_features // 4),
            torch.nn.ReLU(),
            torch.nn.Linear(in_features // 4, out_features))
    else:
        return torch.nn.Linear(in_features, out_features)

# --- 辅助类（依然放在算法文件内或 networks.py 中） ---

class LoRAExpert(nn.Module):
    def __init__(self, in_channels, out_channels, r):
        super().__init__()
        self.lora_A = nn.Conv2d(in_channels, r, 1, bias=False)
        self.lora_B = nn.Conv2d(r, out_channels, 1, bias=False)
        self.scaling = 16.0 / r
        nn.init.kaiming_uniform_(self.lora_A.weight, a=5**0.5)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, x):
        return self.lora_B(self.lora_A(x)) * self.scaling

class DynamicMultiLoRAConv(nn.Module):
    def __init__(self, original_conv, num_experts, r):
        super().__init__()
        self.original_conv = original_conv
        self.original_conv.weight.requires_grad = False # 冻结主干
        
        self.experts = nn.ModuleList([LoRAExpert(original_conv.in_channels, original_conv.out_channels, r) for _ in range(num_experts)])
        self.router = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(original_conv.in_channels, num_experts)
        )

    def forward(self, x):
        base_out = self.original_conv(x)
        weights = F.softmax(self.router(x), dim=-1) # (B, E)
        
        # 计算所有专家的输出
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=1) # (B, E, C, H, W)
        
        # 加权求和
        weights = weights.view(weights.size(0), -1, 1, 1, 1)
        combined_lora = (weights * expert_outputs).sum(dim=1)
        
        return base_out + combined_lora
    
# domainbed/algorithms.py

class SAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, **kwargs):
        assert rho >= 0.0, f"Invalid rho, should be non-negative: {rho}"
        defaults = dict(rho=rho, **kwargs)
        super(SAM, self).__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None: continue
                e_w = p.grad * scale.to(p)
                p.add_(e_w)  # w = w + e(w)
                self.state[p]["e_w"] = e_w
        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None: continue
                p.sub_(self.state[p]["e_w"])  # w = w - e(w)
        self.base_optimizer.step()
        if zero_grad: self.zero_grad()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        norm = torch.norm(
            torch.stack([
                p.grad.norm(p=2).to(shared_device)
                for group in self.param_groups for p in group["params"]
                if p.grad is not None
            ]),
            p=2
        )
        return norm


import torch
import torch.nn.functional as F

def edge_consistency_loss(edge_map, x_rgb, cam, tau=0.2):
    """
    计算预测边缘图与图像真实物理梯度之间的一致性损失。
    
    参数:
        edge_map: [B, 1, H, W] 边缘提取网络预测的概率图，值域 [0,1]。
        x_rgb:    [B, 3, H, W] 必须是反归一化后（真实物理像素）的 RGB 图像。
        cam:      [B, 1, H, W] 用于约束边缘计算区域的掩码（如 Pseudo-CAM）。
        tau:      float, 激活图的阈值，用于二值化掩码。
    """
    # 1. RGB 转灰度图 (显式指定维度，避免由于批次大小引起的广播异常)
    gray = (
        0.299 * x_rgb[:, 0, :, :] +
        0.587 * x_rgb[:, 1, :, :] +
        0.114 * x_rgb[:, 2, :, :]
    ).unsqueeze(1) # -> [B, 1, H, W]

    # 2. 定义 Sobel 算子 (指定 dtype=torch.float32 避免半精度训练时的溢出)
    sobel_x = torch.tensor(
        [[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]],
        device=x_rgb.device, dtype=torch.float32
    ).view(1, 1, 3, 3)

    sobel_y = torch.tensor(
        [[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]],
        device=x_rgb.device, dtype=torch.float32
    ).view(1, 1, 3, 3)

    # 3. 计算空间图像梯度
    grad_x = F.conv2d(gray, sobel_x, padding=1)
    grad_y = F.conv2d(gray, sobel_y, padding=1)
    
    # 【安全补丁】：+ 1e-6 是为了防止梯度值为 0 时，torch.sqrt 在反向传播中产生 NaN (梯度爆炸)
    grad = torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-6)

    # 4. 梯度图的局部自适应归一化
    # 保证每张图像的梯度响应都能被拉伸到 [0, 1] 之间，便于和 Sigmoid 输出的 edge_map 计算 MSE
    grad_max = grad.amax(dim=(2, 3), keepdim=True)
    grad = grad / (grad_max + 1e-6)

    # 5. 应用 CAM 掩码：屏蔽背景高频纹理，只保留核心物体的边缘
    cam_mask = (cam > tau).float()
    grad_focus = grad * cam_mask

    # 6. 计算一致性损失
    return F.mse_loss(edge_map, grad_focus)


def edge_smoothness_loss(edge_map):
    """
    计算边缘平滑损失 (基于总变差 Total Variation)。
    鼓励预测的边缘图在空间上是平滑连续的，而不是零碎的噪点。
    
    参数:
        edge_map: [B, 1, H, W] 预测的边缘图，值域 [0,1]。
    """
    # 计算垂直方向相邻像素差的绝对值
    dh = torch.abs(edge_map[:, :, 1:, :] - edge_map[:, :, :-1, :])
    # 计算水平方向相邻像素差的绝对值
    dw = torch.abs(edge_map[:, :, :, 1:] - edge_map[:, :, :, :-1])
    
    # 取均值相加
    return dh.mean() + dw.mean()