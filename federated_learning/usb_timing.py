#!/usr/bin/env python3
"""Per-image time of Edge TPU feature extraction, split into preprocessing and inference (Table 4).

Uses the same images and the same steps as fl_client.py. run_experiments.py copies this file to the board
and runs it there, once per USB port.
"""
import argparse
import csv
import os
import time

from PIL import Image

from fl_client import get_image_paths, shuffle_and_split


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data_dir", required=True)
    p.add_argument("--images", type=int, default=2000)
    p.add_argument("--output", required=True)
    a = p.parse_args()

    from pycoral.adapters import classify, common
    from pycoral.utils.edgetpu import make_interpreter

    paths, labels, _ = get_image_paths(a.data_dir)
    paths = shuffle_and_split(paths, labels, seed=42)[0]["data_train"][:a.images]
    interpreter = make_interpreter(os.path.expanduser(a.model), device=":0")
    interpreter.allocate_tensors()
    size = common.input_size(interpreter)

    rows = []
    clock = time.perf_counter
    for i, path in enumerate([paths[0]] + list(paths), -1):      # image -1 loads the libraries and is not timed
        t0 = clock()
        with open(path, "rb") as f, Image.open(f) as img:
            ready = img.convert("RGB").resize(size, Image.NEAREST)
        t1 = clock()
        common.set_input(interpreter, ready)
        interpreter.invoke()
        classify.get_scores(interpreter)
        t2 = clock()
        if i < 0:
            continue
        rows.append((i, f"{1000 * (t1 - t0):.4f}", f"{1000 * (t2 - t1):.4f}", f"{1000 * (t2 - t0):.4f}"))
    with open(a.output, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "preprocess_ms", "inference_ms", "total_ms"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
