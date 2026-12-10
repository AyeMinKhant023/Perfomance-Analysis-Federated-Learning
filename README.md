# Performance Analysis of Edge TPU Accelerators for Federated Edge Learning

Code and summary results for the paper *Performance Analysis of Edge TPU Accelerators for Federated Edge Learning on Constrained Devices*.

**FL-ETPU** runs a frozen, 8-bit backbone on a Coral Edge TPU to extract features once, then trains a small classification head on the CPU with [Flower](https://flower.ai) FedAvg. **FL-CPU** is the same pipeline with the backbone on the CPU.

## Repository layout

| Folder | Contents |
|---|---|
| `federated_learning/` | Flower server, Raspberry Pi client, host client, classification head, dataset download |
| `benchmarks/` | Scripts that run the experiments and collect time, energy and accuracy |
| `models/` | MobileNetV1 and InceptionV3 feature extractors (CPU and Edge TPU versions) |
| `results/` | Summary tables, per-run CSVs and plots |
| `setup/` | Python requirements |
| `fnirsi-usb-power-data-logger/` | Third-party power meter logger (git submodule) |

## Hardware

- Raspberry Pi 5 (4 GB) or Raspberry Pi 3B (1 GB)
- Coral USB Accelerator
- A host computer for the server (we used a MacBook), on the same network as the Pi
- FNIRSI FNB58 USB power meter, between the Pi and its power supply, with its data port connected to the host (energy measurements only)

## Setup

Clone **on both the host and the Pi**:

```bash
git clone --recurse-submodules https://github.com/AyeMinKhant023/Perfomance-Analysis-Federated-Learning.git
cd Perfomance-Analysis-Federated-Learning
```

### Raspberry Pi

1. Install the Edge TPU runtime (`libedgetpu1-std`) following the [Coral guide](https://coral.ai/docs/accelerator/get-started/).
2. Install Python 3.9.16 (for example with [pyenv](https://github.com/pyenv/pyenv)).
3. `python -m pip install -r setup/requirements-pi.txt`

### Host

```bash
python3.9 -m venv .venv          # the runners expect .venv in the repository root
source .venv/bin/activate
pip install -r setup/requirements-host.txt
```

### Dataset

Run on **both** machines. It downloads CIFAR-10 and writes 2,500 images (250 per class) for each client.

```bash
cd federated_learning
python download_cifar10_hf.py --output_dir ./data/cifar10
```

The Pi uses `client1_data`; the host uses `client2_data`. (On the Pi, also `pip install datasets==3.6.0`, or copy the folder from the host.)

## Quick start: one federated run

On the host:

```bash
cd federated_learning
python fl_server.py --feature_dim 1024 --num_classes 10 --min_clients 1 --num_rounds 40
```

On the Pi (replace `HOST_IP`):

```bash
cd federated_learning
python fl_client.py \
  --embedding_extractor_path ../models/mobilenet_v1_1.0_224_quant_embedding_extractor_edgetpu.tflite \
  --data_dir ./data/cifar10/client1_data --num_classes 10 \
  --server_address HOST_IP:8080
```

For FL-CPU, use the model file without `_edgetpu`. For InceptionV3, use `inception_v3_avg_pool*.tflite` and start the server with `--feature_dim 2048`.

## Reproducing the experiments

The runners execute on the host, start the server, and control the Pi over SSH. Configure the connection first:

```bash
cp .env.example .env      # then edit .env
source .env
```

Run these from the repository root:

| Experiment | Command | Results |
|---|---|---|
| Time and energy, linear head, Pi 5 (Tables 2 and 3) | `python benchmarks/run_cifar10_v2_benchmarks.py --layers 0` | `results/pi5/` |
| Accuracy, two clients, 5 seeds (Table 8, linear head) | `python benchmarks/run_deterministic_accuracy_v2.py --layers 0` | `results/accuracy_5seeds/` |
| Accuracy with one hidden layer | `python benchmarks/run_deterministic_accuracy_v2.py --layers 1 --hidden_dim 512 --output_dir results/head_L1_accuracy` | `results/head_L1_accuracy/` |
| 1 and 5 local epochs, one round | `python benchmarks/run_e3_epochs_energy.py` | `results/local_epochs/` |
| Slow second client, 10 rounds | `python benchmarks/run_e4_straggler.py` | `results/straggler/` |
| Offline feature extraction, time and energy | `python benchmarks/run_e5a_offline.py` | `results/feature_comparison/` |
| CPU vs. Edge TPU feature similarity | `python benchmarks/extract_e5a_features.py` | `results/feature_comparison/` |

Add `--help` to a script to see its options. Results for the Raspberry Pi 3B are in `results/pi3b/`.

Runners may overwrite files in `results/`; use `git diff` to compare your numbers with ours.

## Notes on measurement

- Seeds 42–46 fix the train/test split, head initialization and batch order.
- Head training uses one BLAS thread (`OPENBLAS_NUM_THREADS=1`); CPU feature extraction uses four TFLite threads.
- Times and energy depend on cooling, power supply and network, so expect small differences from our numbers.
- Raw measurement logs are available from the corresponding authors upon reasonable request.

## Acknowledgments

Power logging uses [fnirsi-usb-power-data-logger](https://github.com/baryluk/fnirsi-usb-power-data-logger) by baryluk. The MobileNetV1 extractor is provided by [Coral](https://coral.ai).
