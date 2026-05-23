# domainbed/scripts/visualize_adanpc_soft_knn.py

import argparse
import json
import os
import random
import numpy as np
import torch
import torchvision
from torchvision.utils import save_image
from argparse import Namespace

from domainbed import datasets
from domainbed import hparams_registry
from domainbed import algorithms
from domainbed import adapt_algorithms
from domainbed.lib import misc
from domainbed.lib.fast_data_loader import FastDataLoader


# ==========================================================
# Utility
# ==========================================================

def cosine_knn(z, memory, k):
    z = torch.nn.functional.normalize(z, dim=1)
    memory = torch.nn.functional.normalize(memory, dim=1)

    sim = torch.matmul(z, memory.T)
    topk_sim, topk_idx = torch.topk(sim, k, dim=1)

    return topk_idx, topk_sim


# ==========================================================
# Main
# ==========================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--input_dir", type=str, required=True)
    parser.add_argument("--save_dir", type=str, default="knn_vis")
    parser.add_argument("--k", type=int, default=5)

    args_in = parser.parse_args()

    os.makedirs(args_in.save_dir, exist_ok=True)

    # -----------------------------
    # Load training args
    # -----------------------------
    records = []
    with open(os.path.join(args_in.input_dir, "results.jsonl"), "r") as f:
        for line in f:
            records.append(json.loads(line))

    args = Namespace(**records[0]["args"])
    args.input_dir = args_in.input_dir

    hparams = hparams_registry.default_hparams(args.algorithm, args.dataset)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # -----------------------------
    # Dataset
    # -----------------------------
    dataset = vars(datasets)[args.dataset](
        args.data_dir,
        args.test_envs,
        hparams
    )

    in_splits = []
    for env_i, env in enumerate(dataset):
        out, in_ = misc.split_dataset(
            env,
            int(len(env) * args.holdout_fraction),
            misc.seed_hash(args.trial_seed, env_i)
        )
        in_splits.append(in_)

    test_env = args.test_envs[0]

    test_loader = FastDataLoader(
        dataset=in_splits[test_env],
        batch_size=32,
        num_workers=dataset.N_WORKERS
    )

    # -----------------------------
    # Load base algorithm
    # -----------------------------
    algorithm_class = algorithms.get_algorithm_class(args.algorithm)
    algorithm = algorithm_class(
        dataset.input_shape,
        dataset.num_classes,
        len(dataset) - len(args.test_envs),
        hparams
    )

    ckpt = torch.load(os.path.join(args_in.input_dir, "IID_best.pkl"))
    algorithm.load_state_dict(ckpt["model_dict"])
    algorithm.to(device)
    algorithm.eval()

    # -----------------------------
    # Create AdaNPC_Soft
    # -----------------------------
    adapt_hparams = {
        "k": args_in.k,
        "beta": 0.4,
        "temperature": 0.1,
        "cached_loader": False
    }

    adapt_class = adapt_algorithms.get_algorithm_class("AdaNPC_Soft")

    adapted_algorithm = adapt_class(
        dataset.input_shape,
        dataset.num_classes,
        len(dataset) - len(args.test_envs),
        adapt_hparams,
        algorithm
    )

    adapted_algorithm.to(device)
    adapted_algorithm.eval()

    # ======================================================
    # Build Source Memory
    # ======================================================

    print("Building source memory...")

    memory_images = []

    for env_i, env in enumerate(in_splits):
        if env_i != test_env:
            loader = FastDataLoader(
                dataset=env,
                batch_size=32,
                num_workers=dataset.N_WORKERS
            )

            for x, y in loader:
                x = x.to(device)
                y = y.to(device)

                z = algorithm.featurizer(x)

                y_soft = torch.zeros(len(y), dataset.num_classes, device=device)
                y_soft.scatter_(1, y.unsqueeze(1), 1.0)

                weights = torch.ones(len(y), device=device)

                adapted_algorithm.classifier.extend_test(z, y_soft, weights)

                memory_images.extend(x.cpu())

    memory = adapted_algorithm.classifier.memory.detach()
    memory_softmax = adapted_algorithm.classifier.memory_softmax.detach()
    memory_weights = adapted_algorithm.classifier.memory_weights.detach()

    print("memory size:", memory.shape[0])
    print("memory_images size:", len(memory_images))

    if memory.shape[0] != len(memory_images):
        diff = memory.shape[0] - len(memory_images)
        print("Fixing memory offset:", diff)

        memory = memory[diff:]
        memory_softmax = memory_softmax[diff:]
        memory_weights = memory_weights[diff:]

    print("After fix:")
    print("memory size:", memory.shape[0])
    print("memory_images size:", len(memory_images))


    # ======================================================
    # Collect success / failure
    # ======================================================

    correct_samples = []
    wrong_samples = []

    print("Searching samples...")

    correct_target_num = 20

    with torch.no_grad():
        for x, y in test_loader:

            x = x.to(device)
            y = y.to(device)

            z = algorithm.featurizer(x)
            p = adapted_algorithm.classifier(z)
            pred = p.argmax(1)

            for i in range(len(x)):

                sample = {
                    "image": x[i].cpu(),
                    "gt": y[i].item(),
                    "pred": pred[i].item(),
                    "feature": z[i].unsqueeze(0)
                }

                if pred[i] == y[i] and len(correct_samples) < correct_target_num:
                    correct_samples.append(sample)

                if pred[i] != y[i] and len(wrong_samples) < 5:
                    wrong_samples.append(sample)

                if len(correct_samples) == correct_target_num and len(wrong_samples) == 5:
                    break

            if len(correct_samples) == correct_target_num and len(wrong_samples) == 5:
                break

    print("Found samples.")

    # ======================================================
    # Visualization
    # ======================================================

    def process_samples(samples, prefix):

        for idx, s in enumerate(samples):

            save_dir = os.path.join(args_in.save_dir, f"{prefix}_{idx}")
            os.makedirs(save_dir, exist_ok=True)

            save_image(s["image"], os.path.join(save_dir, "query.png"))

            topk_idx, topk_sim = cosine_knn(
                s["feature"].to(device),
                memory,
                args_in.k
            )

            topk_idx = topk_idx.squeeze(0)
            topk_sim = topk_sim.squeeze(0)

            # ===== 计算归一化权重 =====
            # ===== Temperature Softmax 权重 =====
            tau = 0.05  # 越小越尖锐

            raw_scores = topk_sim * memory_weights[topk_idx]   # 先乘 entropy weight
            weights = torch.softmax(raw_scores / tau, dim=0)

            with open(os.path.join(save_dir, "info.txt"), "w") as f:

                f.write(f"GT: {s['gt']}\n")
                f.write(f"Pred: {s['pred']}\n\n")

                f.write("=== Neighbor Contribution ===\n\n")

                for k in range(args_in.k):

                    mem_idx = topk_idx[k].item()
                    sim = topk_sim[k].item()
                    weight = weights[k].item()

                    mem_soft = memory_softmax[mem_idx]
                    mem_label = mem_soft.argmax().item()
                    mem_conf = mem_soft.max().item()
                    mem_weight = memory_weights[mem_idx].item()

                    # 每个邻居对最终类别分布的贡献
                    contribution_vector = (weights[k] * mem_soft).cpu()

                    save_image(
                        memory_images[mem_idx],
                        os.path.join(save_dir, f"match_{k+1}.png")
                    )

                    f.write(f"Match {k+1}\n")
                    f.write(f"Memory index: {mem_idx}\n")
                    f.write(f"Similarity: {sim:.6f}\n")
                    f.write(f"Normalized weight (贡献比例): {weight:.6f}\n")
                    f.write(f"Hard label: {mem_label}\n")
                    f.write(f"Entropy weight: {mem_weight:.6f}\n")
                    f.write(f"Contribution vector: {contribution_vector.numpy()}\n")
                    f.write("\n")

            print(f"{prefix}_{idx} done.")

    process_samples(correct_samples, "correct")
    process_samples(wrong_samples, "wrong")

    print("\nVisualization finished.")
