#!/usr/bin/env python3
"""Simulated federation with non-IID data (Table 11). Runs on this computer only; no board is needed.

    python benchmarks/simulate_noniid.py

1. Extracts 8-bit CPU features of all 60,000 CIFAR-10 images for both backbones (once, then cached).
2. Simulates FedAvg with 10 clients of 2,500 images each (2,000 for training), with the repo's own head, local
   training and seeds. Data are IID or follow a Dirichlet distribution with alpha = 0.5 or 0.1.
3. Reports the first of three consecutive rounds in which the accuracy on the 10,000 test images, averaged over
   five seeds, reaches 95% of the IID accuracy after 40 rounds.
4. If experiment 10 has been run, replays it and reports how closely the simulation follows the hardware.

Writes results/noniid.json.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")       # parallel over seeds instead
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np  # noqa: E402

from run_experiments import BOTH, CACHE_DIR, FL_DIR, MODELS, OUT_DIR, ROOT, SEEDS, results  # noqa: E402

sys.path.insert(0, FL_DIR)
from fl_client import shuffle_and_split  # noqa: E402
from softmax_regression import create_classification_head  # noqa: E402

CLIENTS, PER_CLIENT, TARGET, MAX_ROUNDS, BLOCK = 10, 2500, 0.95, 400, 20
DATA = {"IID": None, "alpha = 0.5": 0.5, "alpha = 0.1": 0.1}
FEATURES = {}       # per worker process


# ---------------------------------------------------------------- features

def extract(job):
    """8-bit features of one part of the data set."""
    model, split, start, stop = job
    from datasets import load_dataset
    from PIL import Image
    import tensorflow as tf
    it = tf.lite.Interpreter(os.path.join(ROOT, "models", MODELS[model]["FL-CPU"]), num_threads=1)
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    size = (int(inp["shape"][2]), int(inp["shape"][1]))
    ds = load_dataset("uoft-cs/cifar10")[split]
    x = np.empty((stop - start, int(np.prod(out["shape"]))), np.uint8)
    for i in range(start, stop):
        img = ds[i]["img"].convert("RGB").resize(size, Image.NEAREST)
        it.set_tensor(inp["index"], np.asarray(img, np.uint8)[None])
        it.invoke()
        x[i - start] = it.get_tensor(out["index"]).reshape(-1)
    scale, zero = out["quantization"]
    return x, np.array(ds[start:stop]["label"]), float(scale), int(zero)


def features(model, workers):
    path = os.path.join(CACHE_DIR, f"cifar10_{model}_uint8.npz")
    if not os.path.exists(path):
        print(f"Extracting the {MODELS[model]['name']} features of 60,000 images (once) ...", flush=True)
        t0, data = time.time(), {}
        for split, n in (("train", 50000), ("test", 10000)):
            with ProcessPoolExecutor(workers) as pool:
                parts = list(pool.map(extract, [(model, split, i, i + 500) for i in range(0, n, 500)]))
            data[split + "_x"], data[split + "_y"] = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
            data["scale"], data["zero"] = parts[0][2], parts[0][3]
        os.makedirs(CACHE_DIR, exist_ok=True)
        np.savez(path + ".tmp.npz", **data)
        os.replace(path + ".tmp.npz", path)
        print(f"  done in {(time.time() - t0) / 60:.0f} min", flush=True)
    return path


def load(path):
    if path not in FEATURES:
        d = np.load(path)
        real = lambda x: np.float32(d["scale"]) * (x.astype(np.float32) - np.float32(d["zero"]))
        FEATURES.clear()
        FEATURES[path] = (real(d["train_x"]), d["train_y"], real(d["test_x"]), d["test_y"])
    return FEATURES[path]


# ---------------------------------------------------------------- federated learning

def partition(labels, alpha, seed):
    """Image numbers of each client. Every training image is used at most once."""
    rng = np.random.default_rng(seed)
    pools = [list(rng.permutation(np.flatnonzero(labels == c))) for c in range(10)]
    clients = []
    for _ in range(CLIENTS):
        p = np.full(10, 0.1) if alpha is None else rng.dirichlet(np.full(10, alpha))
        want = np.full(10, PER_CLIENT // 10) if alpha is None else rng.multinomial(PER_CLIENT, p)
        take = np.minimum(want, [len(q) for q in pools])
        while take.sum() < PER_CLIENT:      # a class ran out: fill up from the others, in the client's proportions
            left = np.array([len(q) for q in pools]) - take
            w = np.where(left > 0, p + 1e-9, 0)
            take += np.minimum(rng.multinomial(PER_CLIENT - take.sum(), w / w.sum()), left)
        clients.append(np.array([pools[c].pop() for c in range(10) for _ in range(take[c])]))
    return clients


def fedavg(sets, test, seed, first_round, rounds, weights):
    """FedAvg exactly as in the repo: same head, SGD settings and random seeds. Returns weights and accuracies."""
    dim = sets[0]["data_train"].shape[1]
    head = create_classification_head(dim, 10, num_head_layers=0, seed=seed)
    if weights is None:
        weights = [np.array(w) for w in head.get_weights()]
    acc = []
    for r in range(first_round, first_round + rounds):
        new = [np.zeros_like(w, np.float64) for w in weights]
        for d in sets:
            head.set_weights(*weights) if type(head).__name__ == "SoftmaxRegression" else head.set_weights(weights)
            n = len(d["data_train"])
            head.train_with_sgd(d, 10 * int(np.ceil(n / 200)), 1e-2, batch_size=200, print_every=0, seed=seed + r)
            for k, w in enumerate(head.get_weights()):
                new[k] += np.asarray(w, np.float64) / len(sets)
        weights = [w.astype(np.float32) for w in new]
        head.set_weights(*weights) if type(head).__name__ == "SoftmaxRegression" else head.set_weights(weights)
        acc.append(float(head.get_accuracy(*test)))
    return weights, acc


def block(job):
    """Some rounds of one simulated federation, continuing from given weights."""
    path, alpha, seed, first, rounds, weights = job
    x, y, tx, ty = load(path)
    sets = []
    for idx in partition(y, alpha, seed):
        idx = np.random.default_rng(seed).permutation(idx)[:PER_CLIENT * 4 // 5]
        sets.append({"data_train": x[idx], "labels_train": y[idx], "data_val": x[:0], "labels_val": y[:0]})
    return fedavg(sets, (tx, ty), seed, first, rounds, weights)


def reached(mean, target):
    for i in range(len(mean) - 2):
        if min(mean[i:i + 3]) >= target:
            return i + 1
    return None


def simulate(path, alpha, target, pool):
    state, curves, rounds = [None] * len(SEEDS), [[] for _ in SEEDS], 0
    while rounds < (40 if target is None else MAX_ROUNDS):
        res = list(pool.map(block, [(path, alpha, s, rounds + 1, BLOCK, state[i]) for i, s in enumerate(SEEDS)]))
        for i, (w, acc) in enumerate(res):
            state[i] = w
            curves[i] += acc
        rounds += BLOCK
        if target is not None and rounds >= 40 and reached(np.mean(curves, 0), target):
            break
    return curves


def replay():
    """Repeat the two-client accuracy experiment on its own features and compare every round."""
    out = {}
    rows = [r for r in results() if r["kind"] == "accuracy" and r["layers"] == 0]
    for m in BOTH:
        diff = []
        for r in (r for r in rows if r["model"] == m):
            ours = os.path.join(OUT_DIR, "features", f"{m}_{r['approach']}.npz")
            peer = os.path.join(CACHE_DIR, f"host_client2_{m}_embeddings.npz")
            sets, test = [], None
            for p in (ours, peer):
                d = np.load(p)
                tr, te = shuffle_and_split(d["embeddings"].astype(np.float32), d["labels"], seed=r["seed"])
                sets.append(tr)
                test = test or (te["data_test"], te["labels_test"])
            _, acc = fedavg(sets, test, r["seed"], 1, r["rounds"], None)
            diff.append(100 * np.abs(np.array(acc) - np.array(r["test_acc"])))
        if diff:
            out[m] = {"runs": len(diff), "mean_abs_diff_pp": float(np.mean(diff)), "max_abs_diff_pp": float(np.max(diff))}
            print(f"Replay of experiment 10, {MODELS[m]['name']}: {out[m]['mean_abs_diff_pp']:.2f} pp mean difference per round over {len(diff)} runs")
    return out


def main():
    p = argparse.ArgumentParser(description="Simulated federation with non-IID data (Table 11).")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="parallel processes for the features")
    p.add_argument("--replay_only", action="store_true", help="only compare the simulation with experiment 10")
    a = p.parse_args()
    file = os.path.join(OUT_DIR, "noniid.json")
    out = {}
    if os.path.exists(file):
        with open(file) as fp:
            out = json.load(fp)
    if not a.replay_only:
        out["settings"] = {"clients": CLIENTS, "images_per_client": PER_CLIENT, "target": TARGET, "seeds": SEEDS, "max_rounds": MAX_ROUNDS}
        out["models"] = {}
        for m in BOTH:
            path = features(m, a.workers)
            res = out["models"][m] = {}
            with ProcessPoolExecutor(min(len(SEEDS), a.workers)) as pool:
                target = None
                for name, alpha in DATA.items():
                    t0 = time.time()
                    curves = simulate(path, alpha, target, pool)
                    mean = np.mean(curves, 0)
                    if target is None:
                        target = TARGET * mean[39]
                    res[name] = {"rounds": reached(mean, target), "target": float(target), "accuracy": [[round(v, 4) for v in c] for c in curves]}
                    print(f"{MODELS[m]['name']}, {name}: target {100 * target:.1f}% reached in round {res[name]['rounds']} "
                          f"({time.time() - t0:.0f} s)", flush=True)
    out["replay"] = replay()
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(file, "w") as fp:
        json.dump(out, fp)
    print(f"Wrote {file}")


if __name__ == "__main__":
    main()
