# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved

import collections

import json
import os

import tqdm

from domainbed.lib.query import Q

def load_records(path, results_file="results.jsonl"):
    records = []

    for _, subdir in tqdm.tqdm(
        list(enumerate(os.listdir(path))),
        ncols=80,
        leave=False
    ):
        results_path = os.path.join(path, subdir, results_file)

        if not os.path.isfile(results_path):
            continue

        try:
            with open(results_path, "r") as f:
                for line in f:
                    records.append(json.loads(line))
        except Exception as e:
            print(f"[Warning] Failed to load {results_path}: {e}")

    return Q(records)

def get_grouped_records(records):
    """Group records by (trial_seed, dataset, algorithm, test_env). Because
    records can have multiple test envs, a given record may appear in more than
    one group."""
    result = collections.defaultdict(lambda: [])
    for r in records:
        for test_env in r["args"]["test_envs"]:
            group = (r["args"]["trial_seed"],
                r["args"]["dataset"],
                r["args"]["algorithm"],
                test_env)
            result[group].append(r)
    return Q([{"trial_seed": t, "dataset": d, "algorithm": a, "test_env": e,
        "records": Q(r)} for (t,d,a,e),r in result.items()])
