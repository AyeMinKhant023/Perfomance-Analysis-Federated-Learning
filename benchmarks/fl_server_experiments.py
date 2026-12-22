#!/usr/bin/env python3
"""Flower server for run_experiments.py: the repo's FedAvg server, with evaluation off by default.

Without evaluation, each round sends the head to a client once and back once. With --evaluate, the server also
sends the averaged head to every client for testing. It handles one federated run and exits.
"""
import argparse
import os
import sys

FL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "federated_learning")
sys.path.insert(0, FL_DIR)

import flwr as fl  # noqa: E402
from fl_server import FederatedServer  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--feature_dim", type=int, required=True)
    p.add_argument("--num_rounds", type=int, required=True)
    p.add_argument("--num_head_layers", type=int, required=True)
    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--min_clients", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--local_epochs", type=int, default=10)
    p.add_argument("--server_address", default="0.0.0.0:8080")
    p.add_argument("--evaluate", action="store_true", help="test the global model on every client after each round")
    a = p.parse_args()

    server = FederatedServer(a.feature_dim, 10, a.min_clients, num_head_layers=a.num_head_layers,
                             hidden_dim=a.hidden_dim, seed=a.seed, local_epochs=a.local_epochs)
    strategy = server.get_strategy()
    if not a.evaluate:
        strategy.fraction_evaluate = 0.0
    fl.server.start_server(server_address=a.server_address, strategy=strategy,
                           config=fl.server.ServerConfig(num_rounds=a.num_rounds))


if __name__ == "__main__":
    main()
