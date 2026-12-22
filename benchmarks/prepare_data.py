#!/usr/bin/env python3
"""Creates all image folders on this computer and copies the board's folders to the board.

    python benchmarks/prepare_data.py --pi_host USER@ADDRESS

Run once per board. All images come from the CIFAR-10 training split, in its original order:
  client1_data, client2_data   250 images per class each (the repo's download_cifar10_hf.py)
  client1_train500 / 8000      the first 50 / 800 images per class, for the dataset-size experiment
"""
import argparse
import io
import os
import subprocess
import sys
import tarfile

from run_experiments import FL_DIR, PI_HOST, PI_PYTHON, PI_REPO_DIR, Board

BASE = os.path.join(FL_DIR, "data", "cifar10")
SIZES = [500, 8000]


def count(folder):
    return sum(f.endswith(".png") for _, _, fs in os.walk(folder) for f in fs)


def create():
    sys.path.insert(0, FL_DIR)
    if count(os.path.join(BASE, "client1_data")) != 2500 or count(os.path.join(BASE, "client2_data")) != 2500:
        from download_cifar10_hf import download_and_export_cifar10
        download_and_export_cifar10(BASE)
    todo = [n for n in SIZES if count(os.path.join(BASE, f"client1_train{n}")) != n]
    if todo:
        from datasets import load_dataset
        train = load_dataset("uoft-cs/cifar10")["train"]
        names, labels = train.features["label"].names, train["label"]
        for n in todo:
            print(f"Writing client1_train{n} ...")
            seen = dict.fromkeys(range(10), 0)
            for i, c in enumerate(labels):
                if seen[c] < n // 10:
                    folder = os.path.join(BASE, f"client1_train{n}", names[c])
                    os.makedirs(folder, exist_ok=True)
                    train[i]["img"].save(os.path.join(folder, f"{names[c]}_{seen[c]:05d}.png"))
                    seen[c] += 1


def copy(board, names):
    target = f"{board.repo}/federated_learning/data/cifar10"
    for name in names:
        local = count(os.path.join(BASE, name))
        there = int(board.sh(f"find {target}/{name} -type f -name '*.png' 2>/dev/null | wc -l", check=False) or 0)
        if there == local:
            print(f"{name}: already on the board ({there} images)")
            continue
        if there:
            sys.exit(f"{name} on the board has {there} images instead of {local}. Move it away, then run this again.")
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            tar.add(os.path.join(BASE, name), arcname=name)
        subprocess.run(board.argv(f"mkdir -p {target} && tar xf - -C {target}"), input=buf.getvalue(), check=True, timeout=900)
        print(f"{name}: copied {local} images")


def main():
    p = argparse.ArgumentParser(description="Create the image folders here and copy them to the board.")
    p.add_argument("--pi_host", default=PI_HOST)
    p.add_argument("--local_only", action="store_true", help="only create the folders on this computer")
    a = p.parse_args()
    create()
    if not a.local_only:
        copy(Board(a.pi_host, PI_PYTHON, PI_REPO_DIR), ["client1_data"] + [f"client1_train{n}" for n in SIZES])


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
