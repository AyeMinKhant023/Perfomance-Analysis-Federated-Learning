# Performance Analysis of Edge TPU Accelerators for Federated Edge Learning

Code and summary results for the paper *Performance Analysis of Edge TPU Accelerators for Federated Edge Learning on Constrained Devices*.

**FL-ETPU** runs a frozen, 8-bit backbone on a Coral Edge TPU to extract features once, then trains a small classification head on the CPU with [Flower](https://flower.ai) FedAvg. **FL-CPU** is the same pipeline with the backbone on the CPU.

## Contents

1. [What you need](#1-what-you-need)
2. [Set up the host computer](#2-set-up-the-host-computer)
3. [Test without any hardware](#3-test-without-any-hardware)
4. [Set up the Raspberry Pi](#4-set-up-the-raspberry-pi)
5. [Run federated learning with the Pi](#5-run-federated-learning-with-the-pi)
6. [Reproduce the experiments](#6-reproduce-the-experiments)
7. [Troubleshooting](#7-troubleshooting)

| Folder | Contents |
|---|---|
| `federated_learning/` | Flower server, Raspberry Pi client, host client, classification head, dataset download |
| `benchmarks/` | Scripts that run the experiments and collect time, energy and accuracy |
| `models/` | MobileNetV1 and InceptionV3 feature extractors (CPU and Edge TPU versions) |
| `results/` | Summary tables, per-run CSVs and plots |
| `setup/` | Python requirements |
| `fnirsi-usb-power-data-logger/` | Third-party power meter logger (git submodule) |

## 1. What you need

| Item | Needed for |
|---|---|
| Host computer (we used an Intel MacBook) | Everything. Runs the server, the second client and the experiment scripts |
| Raspberry Pi 5 (4 GB) or Raspberry Pi 3B (1 GB) | Running on the edge device |
| Coral USB Accelerator | FL-ETPU |
| FNIRSI FNB58 USB power meter | Energy measurements only |

The host and the Pi must be on the same network.

In the commands below, replace `HOST_IP`, `PI_IP` and `PI_USER` with your own values. To find them:

- Host IP (macOS): `ipconfig getifaddr en0`
- Pi IP: run `hostname -I` on the Pi

## 2. Set up the host computer

Run these on the host.

**2.1 Install Python 3.9.16** (macOS, with [Homebrew](https://brew.sh)):

```bash
brew install pyenv
pyenv install 3.9.16
```

**2.2 Download the code:**

```bash
git clone --recurse-submodules https://github.com/AyeMinKhant023/Perfomance-Analysis-Federated-Learning.git
cd Perfomance-Analysis-Federated-Learning
```

**2.3 Create the environment.** It must be named `.venv` and sit in the repository folder, because the experiment scripts look for it there.

```bash
~/.pyenv/versions/3.9.16/bin/python3 -m venv .venv
source .venv/bin/activate
pip install -r setup/requirements-host.txt
```

**2.4 Download the dataset** (needs internet). It writes 2,500 images (250 per class) for each of the two clients.

```bash
cd federated_learning
python download_cifar10_hf.py --output_dir ./data/cifar10
cd ..
```

You should see `Total exported: 5000 images across 10 classes`.

## 3. Test without any hardware

This runs a short FL-CPU training on the host alone, to check that the installation works.

**Terminal 1** (server):

```bash
cd Perfomance-Analysis-Federated-Learning && source .venv/bin/activate
cd federated_learning
python fl_server.py --feature_dim 1024 --num_classes 10 --min_clients 1 --num_rounds 5
```

**Terminal 2** (client):

```bash
cd Perfomance-Analysis-Federated-Learning && source .venv/bin/activate
cd federated_learning
python fl_client_Mac.py \
  --embedding_extractor_path ../models/mobilenet_v1_1.0_224_quant_embedding_extractor.tflite \
  --data_dir ./data/cifar10/client2_data --num_classes 10 \
  --server_address 127.0.0.1:8080 --track_accuracy
```

The client first extracts features, then 5 rounds run. It works if the client prints a test accuracy for each round and the server ends with `FL Round completed!`.

## 4. Set up the Raspberry Pi

Start from Raspberry Pi OS **64-bit** (Debian 12 bookworm). Run these on the Pi.

**4.1 Turn on SSH and install system packages:**

```bash
sudo systemctl enable --now ssh
sudo apt update
sudo apt install -y git curl unzip build-essential libssl-dev zlib1g-dev libbz2-dev \
  libreadline-dev libsqlite3-dev libffi-dev liblzma-dev
```

**4.2 Install the Edge TPU runtime.** Download Google's official runtime release:

```bash
cd ~
curl -LO https://github.com/google-coral/libedgetpu/releases/download/release-grouper/edgetpu_runtime_20221024.zip
unzip edgetpu_runtime_20221024.zip
sudo bash edgetpu_runtime/install.sh
```

When asked about the **maximum operating frequency, answer `N`** (we used the standard speed). Then plug in the Coral USB Accelerator (unplug and plug it again if it was already connected).

Our test Pi had the Debian package `libedgetpu1-std` 16.0 from Coral's apt repository. That repository returned "not found" when we checked in December 2026, hence the download above. If you can still install the package, use it instead.

**4.3 Install Python 3.9.16** (compiling takes a while):

```bash
curl -fsSL https://pyenv.run | bash
~/.pyenv/bin/pyenv install 3.9.16
```

**4.4 Download the code into your home folder:**

```bash
cd ~
git clone --recurse-submodules https://github.com/AyeMinKhant023/Perfomance-Analysis-Federated-Learning.git
cd Perfomance-Analysis-Federated-Learning
```

**4.5 Install the Python packages:**

```bash
PY=~/.pyenv/versions/3.9.16/bin/python3
$PY -m pip install -r setup/requirements-pi.txt
$PY -m pip install --no-deps --extra-index-url https://google-coral.github.io/py-repo/ pycoral==2.0.0
```

`--no-deps` is required: `pycoral` 2.0.0 declares an older `tflite-runtime` than the 2.14.0 used here, so a normal install fails.

**4.6 Download the dataset:**

```bash
cd federated_learning
$PY download_cifar10_hf.py --output_dir ./data/cifar10
```

## 5. Run federated learning with the Pi

**On the host** (start this first):

```bash
cd federated_learning
python fl_server.py --feature_dim 1024 --num_classes 10 --min_clients 1 --num_rounds 40
```

If macOS asks whether Python may accept incoming connections, choose **Allow**.

**On the Pi:**

```bash
cd ~/Perfomance-Analysis-Federated-Learning/federated_learning
~/.pyenv/versions/3.9.16/bin/python3 fl_client.py \
  --embedding_extractor_path ../models/mobilenet_v1_1.0_224_quant_embedding_extractor_edgetpu.tflite \
  --data_dir ./data/cifar10/client1_data --num_classes 10 \
  --server_address HOST_IP:8080
```

Add `--track_accuracy` to print the test accuracy after every round (leave it out when measuring time or energy).

| To run | Model file in `models/` | Server `--feature_dim` |
|---|---|---|
| FL-ETPU, MobileNetV1 | `mobilenet_v1_1.0_224_quant_embedding_extractor_edgetpu.tflite` | 1024 |
| FL-CPU, MobileNetV1 | `mobilenet_v1_1.0_224_quant_embedding_extractor.tflite` | 1024 |
| FL-ETPU, InceptionV3 | `inception_v3_avg_pool_edgetpu.tflite` | 2048 |
| FL-CPU, InceptionV3 | `inception_v3_avg_pool.tflite` | 2048 |

## 6. Reproduce the experiments

These scripts run **on the host**. They start the server themselves and control the Pi over SSH, so do not start `fl_server.py` or `fl_client.py` by hand. They stop any other program using port 8080.

**6.1 Finish sections 2 and 4 first**, then check that you can log in from the host:

```bash
ssh PI_USER@PI_IP
```

Type `exit` to come back.

The scripts expect **password** login, as we used. If your Pi logs you in with an SSH key and no password, the straggler experiment (`run_e4_straggler.py`) never starts its second client and hangs.

**6.2 Enter your Pi's details.** In the repository folder on the host:

```bash
cp .env.example .env
```

Open `.env` and set `PI_HOST` (for example `PI_USER@PI_IP`) and `PI_PASS`. The file is ignored by git, so your password is not committed. Then load it (again in every new terminal):

```bash
source .env
source .venv/bin/activate
```

**6.3 For energy measurements**, put the FNB58 between the Pi and its power supply, and connect the meter's PC data port to the host.

**6.4 Run an experiment** from the repository folder:

| Experiment | Command | Power meter | Results |
|---|---|---|---|
| Time and energy, linear head, Pi 5 (Tables 2 and 3) | `python benchmarks/run_cifar10_v2_benchmarks.py --layers 0` | Yes (add `--mode runtime` to skip energy) | `results/pi5/` |
| Accuracy, two clients, 5 seeds (Table 8, linear head) | `python benchmarks/run_deterministic_accuracy_v2.py --layers 0` | No | `results/accuracy_5seeds/` |
| Accuracy with one hidden layer | `python benchmarks/run_deterministic_accuracy_v2.py --layers 1 --hidden_dim 512 --output_dir results/head_L1_accuracy` | No | `results/head_L1_accuracy/` |
| 1 and 5 local epochs, one round | `python benchmarks/run_e3_epochs_energy.py` | Required | `results/local_epochs/` |
| Slow second client, 10 rounds | `python benchmarks/run_e4_straggler.py` | Required | `results/straggler/` |
| Offline feature extraction, time and energy | `python benchmarks/run_e5a_offline.py` | Required | `results/feature_comparison/` |
| CPU vs. Edge TPU feature similarity | `python benchmarks/extract_e5a_features.py` | No | `results/feature_comparison/` |

Add `--help` to a script to see its options. Results for the Raspberry Pi 3B are in `results/pi3b/`; the setup steps above were recorded on the Pi 5.

The scripts overwrite files in `results/`. Use `git diff` to compare your numbers with ours, and `git checkout results/` to restore ours.

`results/E1_usb/` holds the raw USB 2.0 vs. USB 3.0 measurements (per-image times and run summaries).

### Notes on measurement

- Seeds 42–46 fix the train/test split, head initialization and batch order.
- Head training uses one BLAS thread on the Pi (`OPENBLAS_NUM_THREADS=1`); CPU feature extraction uses four TFLite threads.
- Times and energy depend on cooling, power supply and network, so expect small differences from our numbers.
- Raw measurement logs for the other experiments are available from the corresponding authors upon reasonable request.

## 7. Troubleshooting

| Problem | What to do |
|---|---|
| `pip` reports `ResolutionImpossible` for `tflite-runtime` | Install `pycoral` separately with `--no-deps` (step 4.5) |
| `Failed to load delegate` on the Pi | Unplug and replug the Coral, and check that the Edge TPU runtime is installed (step 4.2) |
| The client cannot reach the server | Check `HOST_IP`, that both devices are on the same network, and that the host firewall allows Python |
| `Address already in use` | Another server is running: `lsof -ti:8080 \| xargs kill` |
| `No such file` for `fnirsi_logger` or `phases.txt` | Run `git submodule update --init` |
| `FNB58 ... not detected` | Connect the meter's PC port with a data cable, or use `--mode runtime` where available |

## Acknowledgments

Power logging uses [fnirsi-usb-power-data-logger](https://github.com/baryluk/fnirsi-usb-power-data-logger) by baryluk. The MobileNetV1 extractor is provided by [Coral](https://coral.ai).
