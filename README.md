# Performance Analysis of Edge TPU Accelerators for Federated Edge Learning

Code, measurements and result tables for the paper *Performance Analysis of Edge TPU Accelerators for Federated Edge Learning on Constrained Devices*.

**FL-ETPU** runs a frozen, 8-bit backbone on a Coral Edge TPU to extract features once, then trains a small classification head on the CPU with [Flower](https://flower.ai) FedAvg. **FL-CPU** is the same pipeline with the backbone on the CPU.

## Contents

1. [What you need](#1-what-you-need)
2. [Set up the host computer](#2-set-up-the-host-computer)
3. [Test without any hardware](#3-test-without-any-hardware)
4. [Set up the Raspberry Pi](#4-set-up-the-raspberry-pi)
5. [Run federated learning with the Pi](#5-run-federated-learning-with-the-pi)
6. [Reproduce the experiments](#6-reproduce-the-experiments)
7. [Tables and figures](#7-tables-and-figures)
8. [Results and raw logs](#8-results-and-raw-logs)
9. [Troubleshooting](#9-troubleshooting)

| Folder | Contents |
|---|---|
| `federated_learning/` | Flower server, Raspberry Pi client (`fl_client.py`), host client (`fl_client_host.py`), classification head, dataset download, Edge TPU timing (`usb_timing.py`) |
| `benchmarks/` | Scripts that run the experiments, collect time, energy and accuracy, and write the tables and figures |
| `models/` | MobileNetV1 and InceptionV3 feature extractors (CPU and Edge TPU versions) |
| `results/` | One folder per experiment with the result of every run and its raw logs, and the generated tables and figures (`results/paper/`) |
| `setup/` | Python requirements |
| `fnirsi-usb-power-data-logger/` | Third-party power meter logger (git submodule) |

## 1. What you need

| Item | Needed for |
|---|---|
| Host computer (Windows, macOS or Linux; we used a Windows PC) | Everything. Runs the server, the second client, the power meter and all scripts |
| Raspberry Pi 5 (8 GB) and/or Raspberry Pi 3B (1 GB) | The edge client |
| Coral USB Accelerator | FL-ETPU |
| FNIRSI FNB58 USB power meter | Energy measurements |

The host and the Pi must be on the same network. For the measurements we used one Wi-Fi network without other traffic, with the boards on the 2.4 GHz band (the only one the Pi 3B has) and no network cable on the Pi.

In the commands below, replace `HOST_IP`, `PI_IP` and `PI_USER` with your own values (Pi: `hostname -I`; Windows: `ipconfig`; macOS: `ipconfig getifaddr en0`).

## 2. Set up the host computer

**2.1 Install Python 3.9** (we used 3.9.16 on the boards and 3.9 on the host).

**2.2 Download the code:**

```bash
git clone --recurse-submodules https://github.com/AyeMinKhant023/Perfomance-Analysis-Federated-Learning.git
cd Perfomance-Analysis-Federated-Learning
```

**2.3 Create the environment.** It must be named `.venv` and sit in the repository folder.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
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
cd federated_learning
python fl_server.py --feature_dim 1024 --num_classes 10 --min_clients 1 --num_rounds 5
```

**Terminal 2** (client):

```bash
cd federated_learning
python fl_client_host.py \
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

Our boards had the Debian package `libedgetpu1-std` 16.0 from Coral's apt repository. That repository returned "not found" when we last checked, hence the download above. If you can still install the package, use it instead.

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

`--no-deps` is required: `pycoral` 2.0.0 declares an older `tflite-runtime` than the 2.14.0 used here, so a normal install fails. `results/pi5_environment.txt` lists the versions on our Raspberry Pi 5.

**4.6 Download the dataset** (for Section 5; for the experiments, `prepare_data.py` in Section 6 copies it from the host):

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

If the operating system asks whether Python may accept incoming connections, allow it.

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

`benchmarks/run_experiments.py` runs every experiment that needs a Raspberry Pi, **on the host**. It starts the server (`fl_server_experiments.py`), the second client (`fl_client_host.py`) and the power meter, and controls the board over SSH. Do not start `fl_server.py` or `fl_client.py` by hand.

### 6.1 Setup

**Hardware.** The FNB58 sits between the power supply and the board, with its data port connected to the host and its PD switch off. The Edge TPU is on a blue USB 3.0 port of the Pi 5 and on a USB port of the Pi 3B. For the Pi 5 we used the official 27 W supply (5 V, 5 A) and short USB-C cables rated for 5 A; check that the Pi 5 gets 5 A with the meter in between (this must print `00 00 13 88`):

```bash
ssh PI_USER@PI_IP "od -An -tx1 /proc/device-tree/chosen/power/max_current"
```

The boards have no heatsink; a fan cooled them in all our runs. Each run starts at an SoC temperature of at most 58 °C (`--max_temp`), and the script records the temperature and throttling state of every run. Check a board with `vcgencmd get_throttled` after a few minutes of load. Our Pi 3B could not power the Edge TPU and four busy cores at once: we set `avoid_warnings=2` in its `/boot/firmware/config.txt` and ran FL-CPU there with the Edge TPU removed (`--no_edge_tpu`).

**SSH key.** The host logs in to the board with a key; the scripts never use a password. Create a key with `ssh-keygen` if you have none and add the public key to `~/.ssh/authorized_keys` on the board (macOS and Linux: `ssh-copy-id PI_USER@PI_IP`). Then check that `ssh PI_USER@PI_IP` logs in without asking for a password.

**Firewall.** The board must reach TCP port 8080 on the host. On Windows, in PowerShell as administrator:

```powershell
New-NetFirewallRule -DisplayName FL-benchmark-8080 -Direction Inbound -Action Allow -Protocol TCP -LocalPort 8080 -RemoteAddress PI_IP
```

**Board settings.** `--pi_host PI_USER@PI_IP` names the board. If Python is in another place on the board, add `--pi_python PATH`. The defaults, and the repository path on the board, can be set as environment variables (`PI_HOST`, `PI_PYTHON`, `PI_REPO_DIR`; see `.env.example` and `benchmarks/config.py`).

**Data**, once per board. This creates the image folders on the host, including those for the dataset-size experiment, and copies the board's folders to it:

```bash
python benchmarks/prepare_data.py --pi_host PI_USER@PI_IP
```

### 6.2 Run

```bash
python benchmarks/run_experiments.py list                                  # all experiments
python benchmarks/run_experiments.py check 1 --pi_host PI_USER@PI_IP       # tests the setup, measures nothing
python benchmarks/run_experiments.py run 1 --smoke --pi_host PI_USER@PI_IP # short test, kept in results/smoke
python benchmarks/run_experiments.py run 1 --pi_host PI_USER@PI_IP         # five repeats (keeps the ones already done)
python benchmarks/run_experiments.py summary                               # everything measured so far
```

Hours are approximate, for five repeats without cooling time. Table and figure numbers refer to the paper.

| # | Experiment | Board | Meter | Hours | Used for |
|---|---|---|---|---|---|
| 1 | Linear head, both backbones | Pi 5 | yes | 0.6 | Tables 2–5, 9, 12, 14, 15; Figures 4, 5 |
| 2 | Linear head, both backbones | Pi 3B | yes | 5.7 | Tables 2–5, 12, 14, 15; Figure 4 |
| 3 | MobileNetV1, L = 3, 6, 9, 12 | Pi 5 | yes | 7 | Table 9; Figure 5 |
| 4 | InceptionV3, L = 3, 6, 9, 12 | Pi 5 | yes | 10 | Table 9; Figure 5 |
| 5 | Peer delayed like a Pi 3B with FL-CPU, 10 rounds (after 2) | Pi 5 | yes | 0.5 | Tables 4, 13, 14 |
| 6 | One hidden layer (L = 1) | Pi 5 | yes | 1.6 | Table 9; Figure 5 |
| 7 | FL-CPU with the Edge TPU unplugged | Pi 5 | yes | 0.4 | Idle draw subtracted from FL-CPU (Section 5.4) |
| 8 | 1 and 5 local epochs | Pi 5 | yes | 1.3 | Table 7 |
| 9 | 500 and 8,000 training images | Pi 5 | yes | 2.6 | Table 8 |
| 10 | Accuracy with L = 0 and 1, and the features | Pi 5 | no | 1.2 | Tables 10, 11; Figure 6 |
| 11 | Edge TPU time per image, **once per USB port** | Pi 5 | no | 1.8 | Table 6 |
| 12 | Idle power, **with and without the Edge TPU, on both boards** | both | yes | 0.2 | Section 5.4; Table 4 |
| 13 | Linear head, 200 rounds | Pi 5 | yes | 1.0 | Section 6.2 |
| – | `python benchmarks/simulate_noniid.py` (after 10; optional) | none | no | 2–3 | Round counts of Table 15 |

Table 1 (parameters) and Figures 1–3 contain no measurements.

Things to do by hand:

- **7:** unplug the Edge TPU first, and plug it in again afterwards.
- **11:** run it with the Edge TPU on a blue USB 3.0 port, then move it to a black USB 2.0 port and run it again. The script detects the port.
- **12:** run it with the Edge TPU, unplug it, and run it again. Do this on each board.

Good to know:

- **Order.** FL-CPU and FL-ETPU alternate, and the order flips every repeat. Each repeat uses another seed (42–46).
- **Failures.** A failed run is tried three times; the failed attempts are kept in `raw_logs/failed/` with the reason. After a stop, the same command continues where it was.
- **Same conditions.** Use the same network, places and room for all experiments. After a change, move `results/` away and start again, so that runs from different conditions are never mixed.
- **Head depth.** The online phase is the same for both approaches, so FL-CPU can be calculated from its offline phase (experiment 1) and the online phase of the FL-ETPU runs. We measured L = 1 and L = 12 with both approaches, which confirms the calculation, and L = 3, 6 and 9 with FL-ETPU only:

  ```bash
  python benchmarks/run_experiments.py run 3 --layers 12 --pi_host PI_USER@PI_IP
  python benchmarks/run_experiments.py run 3 --layers 3 6 9 --approach FL-ETPU --pi_host PI_USER@PI_IP
  ```

  The same options work for experiment 4. Calculated values are drawn as hollow markers in Figure 5.
- **Without the Edge TPU.** `--approach FL-CPU --no_edge_tpu` runs FL-CPU with the Edge TPU removed and records it, so the energy is used as measured. Run FL-ETPU separately with `--approach FL-ETPU`.
- **XNNPACK.** FL-CPU uses the standard TensorFlow Lite kernels with four threads. In tflite-runtime 2.14, XNNPACK does not accelerate the unsigned 8-bit models used here by default.

### 6.3 What is measured

- **Offline phase:** loading the backbone, extracting the features of the training images and creating the head.
- **Head training:** local SGD on the board's CPU, with one BLAS thread (`OPENBLAS_NUM_THREADS=1`).
- **Communication:** upload of the head, averaging on the server and download of the next global head. Timing runs do not evaluate the model; experiment 10 evaluates after every round, on the 500 test images of the board's client, and is not used for timing.
- **Waiting:** time in which the board has finished its round but the second client has not.
- **Delayed peer (experiment 5):** the second client copies the offline phase and the per-round head training of the Pi 3B running FL-CPU (experiment 2). It ends its offline phase exactly that long after the board starts loading its backbone.
- **End to end:** from loading the backbone until the last round is complete (40 rounds; 10 in experiment 5, 200 in experiment 13). Energy covers the same time, at 100 samples per second.

## 7. Tables and figures

```bash
python benchmarks/make_paper_outputs.py
```

It reads the result of every run and writes to `results/paper/`:

- **`report.md`**: all tables, figures and the numbers quoted in the text, in readable form, and what is still missing.
- **`tables/*.tex`**: one LaTeX table per file (they need `booktabs`, `float` and the paper's commands `\flcpu` and `\fletpu`).
- **`rows/*.tex`** and **`numbers.json`**: the rows of every result table in the paper's layout, and the values quoted in its text. `python benchmarks/sync_paper.py PAPER.tex --check` compares them with a LaTeX file of the paper.
- **`figures/*.pdf`**: Figures 4, 5 and 6 (`rounds_gains`, `head_depth_gains`, `accuracy_convergence`), and the accuracy with one hidden layer (`accuracy_convergence_l1`).

**Energy of FL-CPU.** A CPU-only client has no accelerator, so the generator removes the idle draw of the connected Edge TPU from every FL-CPU run on the Raspberry Pi 5: the extra power measured in experiment 7 (FL-CPU with the Edge TPU connected and removed), averaged over both backbones, is subtracted over the duration of the run, its phases and its rounds. FL-ETPU keeps it.

**Cost model.** The tables keep measured and predicted values apart. Predicted values use the parameters in Table 4 of the paper, which the generator computes from experiments 1, 2, 5, 7 and 12.

**Non-IID data.** Table 15 uses the round counts of the simulation reported in the paper. `simulate_noniid.py` implements the simulation described in Section 6.6; if it has been run, the generator uses its round counts instead (`results/noniid.json`), which can differ slightly.

## 8. Results and raw logs

| Path | Content |
|---|---|
| `results/<board>_<experiment>/raw_logs/*_result.json` | One file per run: times, energies, values per round, accuracy, temperature, throttling, network traffic, Wi-Fi speed. This is what the generator reads |
| `results/<board>_<experiment>/raw_logs*.zip` | All logs of each run: power trace of the meter (100 Hz), phase marks, board, server and host client logs, temperature samples |
| `results/pi5_usb/inception_v3_usb480/` | Per-image times and summaries of InceptionV3 on the USB 2.0 port (five runs of `usb_timing.py` in a separate session), used for Table 6 |
| `results/runs.json`, `results/all_runs.csv` | All results in one file |
| `results/summary.md` | Quick overview from `run_experiments.py summary` (energy as measured, without the idle-draw correction) |
| `results/features.json` | Comparison of CPU and Edge TPU features (Table 11) |
| `results/paper/` | Generated tables, figures and report (Section 7) |
| `results/pi5_environment.txt` | Operating system and Python packages of our Raspberry Pi 5 |

To inspect the logs of an experiment, unzip its archive in place (for example `unzip results/pi5_epochs/raw_logs.zip -d results/pi5_epochs/`). The feature files of the boards (`*.npz`) are not included; `features.json` holds their comparison.

## 9. Troubleshooting

| Problem | What to do |
|---|---|
| `pip` reports `ResolutionImpossible` for `tflite-runtime` | Install `pycoral` separately with `--no-deps` (step 4.5) |
| `Failed to load delegate` on the Pi | Unplug and replug the Coral, and check that the Edge TPU runtime is installed (step 4.2) |
| The client cannot reach the server | Check `HOST_IP`, that both devices are on the same network, and that the host firewall allows port 8080 (Section 6.1) |
| `Port 8080 on this computer is in use` | Another server is running; stop it (macOS/Linux: `lsof -ti:8080 \| xargs kill`) |
| `No such file` for `fnirsi_logger` or `phases.txt` | Run `git submodule update --init` |
| The FNB58 is not found | Connect the meter's PC port with a data cable; `python -c "import hid"` must work on the host |
| `run_experiments.py check` reports a file that differs on the board | Run `git pull` on the host and the board |

## Acknowledgments

Power logging uses [fnirsi-usb-power-data-logger](https://github.com/baryluk/fnirsi-usb-power-data-logger) by baryluk. The MobileNetV1 extractor is provided by [Coral](https://coral.ai).
