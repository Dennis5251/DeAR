"""
Copyright to ReCAP Authors, ICML 2025 Poster.
built upon on Tent code.
"""

from copy import deepcopy

import torch
import torch.nn as nn
import torch.jit
import math
import numpy as np
import matplotlib.pyplot as plt
import torchvision
from einops import rearrange
import torch.nn.functional as F
import torchvision.transforms as transforms
# === ReCAP 核心组件 ===
# 来自原始 ReCAP 源码
def update_ema(ema, val, alpha=0.9):
    if ema is None:
        return val
    return alpha * ema + (1 - alpha) * val

def copy_model_and_optimizer(model, optimizer):
    model_state = deepcopy(model.state_dict())
    optimizer_state = deepcopy(optimizer.state_dict())
    return model_state, optimizer_state

def load_model_and_optimizer(model, optimizer, model_state, optimizer_state):
    model.load_state_dict(model_state)
    optimizer.load_state_dict(optimizer_state)

class ReCAPCore(nn.Module):
    def __init__(self, model, optimizer, sigmas, batch_size, steps=1, episodic=False,
                 margin=0.8*math.log(1000), reset_constant_em=0.2,
                 margin_L0=0.8 * math.log(1000), weight_reg=0.5,
                 reweight_threshold=3.0, weight_tau=1.2, plpd_threshold=0.2):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        self.episodic = episodic
        self.batch_size = batch_size

        self.reset_constant_em = reset_constant_em
        self.ema = None

        self.model_state, self.optimizer_state = copy_model_and_optimizer(model, optimizer)

        self.margin = margin
        self.margin_L0 = margin_L0
        self.weight_reg = weight_reg
        self.reweight_threshold = reweight_threshold
        self.weight_tau = weight_tau
        self.sigma_t = sigmas

        try:
            self.W = model[-1].weight
        except:
            self.W = model.classifier.weight

        self.W_cpu = self.W.cpu()
        self._refresh_prob_aug()
        self.plpd_threshold=plpd_threshold

    def _refresh_prob_aug(self, scale=0.1):
        with torch.no_grad():
            sigma_t = self.sigma_t.view(1, 1, -1)
            region = sigma_t * self.weight_tau / scale
            sqrt_region = torch.sqrt(region).cpu()
            diff = (self.W_cpu.unsqueeze(0) - self.W_cpu.unsqueeze(1)) * sqrt_region
            self.prob_aug = torch.exp(0.5 * torch.einsum('ijb,ijb->ij', diff, diff)).cuda()
            self.normW = 0.1 / 2 * (scale ** 2) * (torch.norm(self.W, dim=1) ** 2)

    def L_RE(self, x):
        prob_anchor = F.softmax(x, dim=1)
        prob_aug = (prob_anchor.unsqueeze(1) * self.prob_aug).sum(2)
        prob = F.softmax(x + self.normW, dim=1)
        return (-prob * torch.log(prob_anchor + 1e-6) + prob * torch.log(prob_aug + 1e-6)).sum(1)

    def L_RI(self, x):
        prob_anchor = F.softmax(x, dim=1)
        prob_aug = (prob_anchor.unsqueeze(1) * self.prob_aug).sum(2)
        return (prob_anchor * torch.log(prob_aug + 1e-6)).sum(1)

    @torch.enable_grad()
    def forward_and_adapt_recap(self, x, ema):
        self.optimizer.zero_grad()
        outputs = self.model(x)

        L_RE = self.L_RE(outputs)
        L_RI = self.L_RI(outputs)

        filter_ids_1 = torch.where(L_RE < self.margin)
        L_RE = L_RE[filter_ids_1]
        L_RI = L_RI[filter_ids_1]
        x_prime = x[filter_ids_1].detach()

        patch_len = 4
        resize_t = torchvision.transforms.Resize(((x.shape[-1] // patch_len) * patch_len, (x.shape[-1] // patch_len) * patch_len))
        resize_o = torchvision.transforms.Resize((x.shape[-1], x.shape[-1]))
        x_prime = resize_t(x_prime)
        x_prime = rearrange(x_prime, 'b c (ps1 h) (ps2 w) -> b (ps1 ps2) c h w', ps1=patch_len, ps2=patch_len)
        perm_idx = torch.argsort(torch.rand(x_prime.shape[0], x_prime.shape[1]), dim=-1)
        x_prime = x_prime[torch.arange(x_prime.shape[0]).unsqueeze(-1), perm_idx]
        x_prime = rearrange(x_prime, 'b (ps1 ps2) c h w -> b c (ps1 h) (ps2 w)', ps1=patch_len, ps2=patch_len)
        x_prime = resize_o(x_prime)

        with torch.no_grad():
            outputs_prime = self.model(x_prime)

        prob_outputs = outputs[filter_ids_1].softmax(1)
        prob_outputs_prime = outputs_prime.softmax(1)
        cls1 = prob_outputs.argmax(dim=1)
        plpd = torch.gather(prob_outputs, 1, cls1.unsqueeze(1)) - torch.gather(prob_outputs_prime, 1, cls1.unsqueeze(1))
        plpd = plpd.squeeze()
        filter_ids_2 = torch.where(plpd > self.plpd_threshold)

        L_RE = L_RE[filter_ids_2]
        L_RI = L_RI[filter_ids_2]

        coeff = torch.min(torch.exp(self.margin_L0 - L_RE), torch.tensor(self.reweight_threshold).to(L_RE.device))
        loss = (L_RE + self.weight_reg * L_RI).mul(coeff).mean(0)

        if not torch.isnan(loss):
            ema = update_ema(ema, loss.item() / 2)

        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()

        reset_flag = False
        if ema is not None and ema < self.reset_constant_em:
            # print("ema < threshold, model reset")
            reset_flag = True

        return outputs, ema, reset_flag

    def forward(self, x, no_adapt=False):
        if self.episodic:
            self.reset()

        if no_adapt:
            return self.model(x)

        for _ in range(self.steps):
            outputs, ema, reset_flag = self.forward_and_adapt_recap(x, self.ema)
            if reset_flag:
                self.reset()
            self.ema = ema

        return outputs

    def reset(self):
        if self.model_state is None or self.optimizer_state is None:
            raise Exception("cannot reset without saved model/optimizer state")
        load_model_and_optimizer(self.model, self.optimizer, self.model_state, self.optimizer_state)
        self.ema = None


class EATAModel(nn.Module):
    def __init__(self, featurizer, classifier, steps=1, e_margin=1.0, d_margin=0.05,
                 fisher_alpha=2000.0, episodic=True):
        super().__init__()
        self.featurizer = featurizer
        self.classifier = classifier
        self.steps = steps
        self.episodic = episodic
        self.e_margin = e_margin
        self.d_margin = d_margin
        self.fisher_alpha = fisher_alpha

        self.model = nn.Sequential(featurizer, classifier)
        self.model.eval()

        self.model_state = None
        self.optimizer_state = None
        self.fishers = None
        self.current_model_probs = None
        self.num_samples_update_1 = 0
        self.num_samples_update_2 = 0

    def forward(self, x, adapt=True):
        if adapt and self.steps > 0:
            if self.episodic:
                self.load_model_and_optimizer()
            for _ in range(self.steps):
                out, c2, c1, updated_probs = forward_and_adapt_eata(
                    x, self.model, self.optimizer, self.fishers,
                    self.e_margin, self.current_model_probs,
                    fisher_alpha=self.fisher_alpha, d_margin=self.d_margin,
                    num_samples_update=self.num_samples_update_2
                )
                self.num_samples_update_2 += c2
                self.num_samples_update_1 += c1
                self.current_model_probs = updated_probs
            return out
        else:
            return self.model(x)

    def configure_model(self):
        self.model.train()
        self.model.requires_grad_(False)
        for m in self.model.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm)):
                m.requires_grad_(True)
                if isinstance(m, nn.BatchNorm2d):
                    m.track_running_stats = False
                    m.running_mean = None
                    m.running_var = None

    def get_adapt_params(self):
        return [p for p in self.model.parameters() if p.requires_grad]

    def copy_model_and_optimizer(self, optimizer):
        self.model_state = deepcopy(self.model.state_dict())
        self.optimizer_state = deepcopy(optimizer.state_dict())
        self.optimizer = optimizer

    def load_model_and_optimizer(self):
        self.model.load_state_dict(self.model_state, strict=True)
        self.optimizer.load_state_dict(self.optimizer_state)
        self.current_model_probs = None
        self.num_samples_update_1 = 0
        self.num_samples_update_2 = 0

    def reset(self, optimizer):
        self.copy_model_and_optimizer(optimizer)
        self.load_model_and_optimizer()

@torch.enable_grad()
def forward_and_adapt_eata(x, model, optimizer, fishers, e_margin, current_model_probs,
                           fisher_alpha=50.0, d_margin=0.05, num_samples_update=0):

    outputs = model(x)
    entropys = softmax_entropy(outputs)

    # Step 1: filter by entropy
    filter_ids_1 = torch.where(entropys < e_margin)
    ids1 = filter_ids_1
    ids2 = torch.where(ids1[0] > -0.1)  # placeholder if no filtering
    entropys = entropys[filter_ids_1]

    # Step 2: filter by cosine similarity
    if current_model_probs is not None:
        cosine_similarities = F.cosine_similarity(
            current_model_probs.unsqueeze(0),
            outputs[filter_ids_1].softmax(1), dim=1
        )
        filter_ids_2 = torch.where(torch.abs(cosine_similarities) < d_margin)
        entropys = entropys[filter_ids_2]
        updated_probs = update_model_probs(current_model_probs, outputs[filter_ids_1][filter_ids_2].softmax(1))
    else:
        updated_probs = update_model_probs(current_model_probs, outputs[filter_ids_1].softmax(1))

    # Entropy loss with dynamic weighting
    coeff = 1 / torch.exp(entropys.detach() - e_margin)
    loss = (entropys * coeff).mean(0)

    # Fisher regularization
    if fishers is not None:
        ewc_loss = 0
        for name, param in model.named_parameters():
            if name in fishers:
                fisher_val, orig_param = fishers[name]
                ewc_loss += fisher_alpha * (fisher_val * (param - orig_param) ** 2).sum()
        loss += ewc_loss

    if x[ids1][ids2].size(0) > 0:
        loss.backward()
        optimizer.step()
    optimizer.zero_grad()

    return outputs, entropys.size(0), filter_ids_1[0].size(0), updated_probs

def softmax_entropy(x: torch.Tensor) -> torch.Tensor:
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)

def update_model_probs(current_model_probs, new_probs):
    if new_probs.size(0) == 0:
        return current_model_probs
    new_mean = new_probs.mean(0)
    return new_mean if current_model_probs is None else 0.9 * current_model_probs + 0.1 * new_mean

def collect_sar_params(model):
    """Collect the affine scale + shift parameters from norm layers."""
    params = []
    for nm, m in model.named_modules():
        if any(skip in nm for skip in ['layer4', 'blocks.9', 'blocks.10', 'blocks.11', 'norm.']) or nm in ['norm']:
            continue
        if isinstance(m, (nn.BatchNorm2d, nn.LayerNorm, nn.GroupNorm)):
            for np, p in m.named_parameters():
                if np in ['weight', 'bias']:
                    params.append(p)
    return params

def generate_mask_patch(x, patch_len=4):
    B, C, H, W = x.shape
    H_, W_ = (H // patch_len) * patch_len, (W // patch_len) * patch_len

    resize_t = transforms.Resize((H_, W_))
    resize_o = transforms.Resize((H, W))
    x_resized = resize_t(x)

    x_patch = rearrange(x_resized, 'b c (ph h) (pw w) -> b (ph pw) c h w', ph=patch_len, pw=patch_len)
    perm_idx = torch.argsort(torch.rand(x_patch.shape[0], x_patch.shape[1]), dim=-1)
    x_shuffled = x_patch[torch.arange(x_patch.shape[0]).unsqueeze(-1), perm_idx]
    x_reshaped = rearrange(x_shuffled, 'b (ph pw) c h w -> b c (ph h) (pw w)', ph=patch_len, pw=patch_len)

    x_final = resize_o(x_reshaped)
    return x_final

def generate_mask_pixel(x):
    B, C, H, W = x.shape
    x_flat = rearrange(x, 'b c h w -> b c (h w)')
    idx = torch.randperm(H * W, device=x.device)
    x_shuffled = x_flat[:, :, idx]
    x_reshaped = rearrange(x_shuffled, 'b c (h w) -> b c h w', h=H, w=W)
    return x_reshaped

def generate_mask_occ(x, occ_size=8, row_start=8, col_start=8):
    """
    Apply mean occlusion in the specified region.
    """
    x_clone = x.clone()
    B, C, H, W = x.shape

    patch = x_clone.view(B, C, -1).mean(dim=2).view(B, C, 1, 1)
    occlusion_window = patch.expand(B, C, occ_size, occ_size)

    x_clone[:, :, row_start:row_start+occ_size, col_start:col_start+occ_size] = occlusion_window
    return x_clone

def compute_plpd(soft_outputs_hat, pseudo_label_onehot):
    """
    Compute the pseudo-label prediction drop (PLPD).
    plpd = P(x) - P(x_hat), where both are for the same pseudo-label.
    """
    probs_hat = torch.sum(soft_outputs_hat * pseudo_label_onehot, dim=1)
    plpd = 1.0 - probs_hat  # original P(x)=1.0 for one-hot
    return plpd