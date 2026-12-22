#!/usr/bin/env python3
"""All experiments of the paper that need a Raspberry Pi.

Runs on the host computer (Windows, macOS or Linux), from the repository root:

    python benchmarks/run_experiments.py list         # what there is, and which table or figure it feeds
    python benchmarks/run_experiments.py check 1      # test the setup, run nothing
    python benchmarks/run_experiments.py run 1        # run experiment 1 (same command again = resume)
    python benchmarks/run_experiments.py summary      # quick look at everything measured so far

The tables and figures of the paper come from benchmarks/make_paper_outputs.py, the non-IID simulation from
benchmarks/simulate_noniid.py.

How the timing runs work:
  * FL-CPU and FL-ETPU are both measured end to end. They alternate, and the order flips on every repeat.
  * A run starts only when the board is at or below 58 C. If it never gets there, the script stops.
  * Two clients (board and host), as described in the paper.
  * No evaluation in timing runs, so the head is sent twice per round. Experiment 10 measures accuracy.
  * Every run stores temperature, throttling, low voltage, network bytes and the Wi-Fi speed before its pair.
  * The board must run the same client code as the host, otherwise the script refuses to start.
  * FL-CPU uses the standard TensorFlow Lite kernels; XNNPACK does not accelerate the uint8 models by default.

Connects with an SSH key (see the README); no password is stored or used.
"""
import argparse
import bisect
import csv
import hashlib
import json
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
FL_DIR = os.path.join(ROOT, "federated_learning")
OUT_DIR = os.path.join(ROOT, "results")
CACHE_DIR = os.path.join(OUT_DIR, "cache")      # features of the host client, rebuilt when missing
SMOKE_DIR = os.path.join(ROOT, "results", "smoke")     # --smoke: short test runs, kept apart from the results
sys.path.insert(0, SCRIPT_DIR)
from config import PI_HOST, PI_PYTHON, PI_REPO_DIR  # noqa: E402

PORT = 8080
WINDOWS = sys.platform == "win32"
HIDDEN_DIM = 512
LOCAL_EPOCHS = 10
TRAIN_IMAGES = 2000
SEEDS = [42, 43, 44, 45, 46]


def data_dir(n_train):
    """Image folder of the board's client. The default one also holds the 500 test images."""
    return "./data/cifar10/" + ("client1_data" if n_train == TRAIN_IMAGES else f"client1_train{n_train}")


APPROACHES = ["FL-CPU", "FL-ETPU"]

MODELS = {
    "mobilenet": {
        "name": "MobileNetV1", "dim": 1024,
        "FL-CPU": "mobilenet_v1_1.0_224_quant_embedding_extractor.tflite",
        "FL-ETPU": "mobilenet_v1_1.0_224_quant_embedding_extractor_edgetpu.tflite",
    },
    "inception_v3": {
        "name": "InceptionV3", "dim": 2048,
        "FL-CPU": "inception_v3_avg_pool.tflite",
        "FL-ETPU": "inception_v3_avg_pool_edgetpu.tflite",
    },
}
BOARDS = {
    "pi5": {"name": "Raspberry Pi 5", "match": "Raspberry Pi 5", "usb": 5000},
    "pi3b": {"name": "Raspberry Pi 3B", "match": "Raspberry Pi 3 Model B", "usb": 480},
}
BOTH = ["mobilenet", "inception_v3"]
DEEP = [3, 6, 9, 12]
# kind: how a run works. Same kind and settings = same folder, so results are never mixed.
EXPERIMENTS = {
    "1": {"what": "Pi 5, linear head", "for": "Tables 2-5, 9, 12, 14, 15; Figures 4, 5", "hours": 0.6,
          "board": "pi5", "models": BOTH, "layers": [0]},
    "2": {"what": "Pi 3B, linear head", "for": "Tables 2-5, 12, 14, 15; Figure 4; peer delays of experiment 5", "hours": 5.7,
          "board": "pi3b", "models": BOTH, "layers": [0]},
    "3": {"what": "Pi 5, MobileNetV1, deeper heads", "for": "Table 9; Figure 5", "hours": 7.0,
          "board": "pi5", "models": ["mobilenet"], "layers": DEEP},
    "4": {"what": "Pi 5, InceptionV3, deeper heads", "for": "Table 9; Figure 5", "hours": 10.0,
          "board": "pi5", "models": ["inception_v3"], "layers": DEEP},
    "5": {"what": "Pi 5 with a peer delayed like a Pi 3B (after 2)", "for": "Tables 4, 13, 14", "hours": 0.5,
          "board": "pi5", "models": ["mobilenet"], "layers": [0], "rounds": 10, "kind": "delayed"},
    "6": {"what": "Pi 5, one hidden layer", "for": "Table 9; Figure 5; Section 6.3", "hours": 1.6,
          "board": "pi5", "models": BOTH, "layers": [1]},
    "7": {"what": "Pi 5, FL-CPU with the Edge TPU unplugged", "for": "idle draw subtracted from FL-CPU (Section 5.4, Table 4)", "hours": 0.4,
          "board": "pi5", "models": BOTH, "layers": [0], "kind": "unplugged", "approaches": ["FL-CPU"]},
    "8": {"what": "Pi 5, 1 and 5 local epochs", "for": "Table 7", "hours": 1.3,
          "board": "pi5", "models": BOTH, "layers": [0], "kind": "epochs", "epochs": [1, 5]},
    "9": {"what": "Pi 5, 500 and 8,000 training images", "for": "Table 8", "hours": 2.6,
          "board": "pi5", "models": BOTH, "layers": [0], "kind": "size", "sizes": [500, 8000]},
    "10": {"what": "Pi 5, accuracy with 0 and 1 hidden layers, and the features", "for": "Tables 10, 11; Figure 6; Section 6.3",
           "hours": 1.2, "board": "pi5", "models": BOTH, "layers": [0, 1], "kind": "accuracy"},
    "11": {"what": "Pi 5, Edge TPU per image; run once per USB port", "for": "Table 6", "hours": 1.8,
           "board": "pi5", "models": BOTH, "kind": "usb", "approaches": ["FL-ETPU"]},
    "12": {"what": "idle power; run with and without Edge TPU, on both boards", "for": "Section 5.4; Table 4", "hours": 0.2,
           "board": None, "models": [], "kind": "idle"},
    "13": {"what": "Pi 5, linear head, 200 rounds", "for": "Section 6.2 (after 200 rounds)", "hours": 1.0,
           "board": "pi5", "models": BOTH, "layers": [0], "rounds": 200, "kind": "rounds"},
}
DELAYED = ("delayed",)     # kinds with a peer that copies the Pi 3B's measured times


class SetupError(RuntimeError):
    """Something the person has to fix; retrying will not help."""


if WINDOWS:     # time.time() only moves in steps of up to 16 ms there
    import ctypes

    def now():
        ft = ctypes.c_ulonglong()
        ctypes.windll.kernel32.GetSystemTimePreciseAsFileTime(ctypes.byref(ft))
        return ft.value / 1e7 - 11644473600.0
else:
    now = time.time


def meter_command(output):
    script = "fnb58_windows_logger.py" if WINDOWS else "fnb58_mac_logger.py"
    return [sys.executable, os.path.join(SCRIPT_DIR, script), "--output", output]


def keep_awake():
    if sys.platform == "darwin":
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    elif WINDOWS:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)      # until this script ends


def say(text):
    print(f"[{datetime.now():%H:%M:%S}] {text}", flush=True)


# ---------------------------------------------------------------- board access

class Board:
    def __init__(self, host, python, repo):
        self.host, self.python, self.repo = host, python, repo
        self.ip = host.split("@")[-1]
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect((self.ip, PORT))
            self.host_ip = s.getsockname()[0]

    def argv(self, command):
        return ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=15",
                "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=8", self.host, command]

    def sh(self, command, timeout=60, check=True):
        r = subprocess.run(self.argv(command), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True, timeout=timeout)
        if r.returncode == 255:
            raise RuntimeError(f"SSH to {self.host} failed: {r.stderr.strip()}")
        if check and r.returncode != 0:
            raise RuntimeError(f"Command on the board failed ({r.returncode}): {command}\n{r.stderr.strip()}")
        return r.stdout.strip()

    def clock_offset(self, pings=20):
        """Host time minus board time, from the exchange with the shortest round trip."""
        code = "import sys,time\nfor _ in iter(sys.stdin.readline, \"\"): print(repr(time.time()), flush=True)"
        p = subprocess.Popen(self.argv(f"{self.python} -u -c '{code}'"), stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, universal_newlines=True, bufsize=1)
        best = None
        try:
            for _ in range(pings):
                t0 = now()
                p.stdin.write("x\n")
                p.stdin.flush()
                line = p.stdout.readline()
                t1 = now()
                if not line:
                    raise RuntimeError("Clock check on the board returned nothing")
                if best is None or t1 - t0 < best[0]:
                    best = (t1 - t0, 0.5 * (t0 + t1) - float(line))
        finally:
            p.stdin.close()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
        return best[1], best[0]

    def state(self):
        """Temperature, throttling flags and network byte counters."""
        out = self.sh("cat /sys/class/thermal/thermal_zone0/temp; vcgencmd get_throttled; "
                      f"I=$(ip route get {self.host_ip} | grep -o 'dev [^ ]*' | head -1 | cut -d' ' -f2); echo $I; "
                      "cat /sys/class/net/$I/statistics/rx_bytes /sys/class/net/$I/statistics/tx_bytes; "
                      "dmesg 2>/dev/null | grep -c -i 'under-\\?voltage detected'; true").split("\n")
        return {"temp_C": int(out[0]) / 1000.0, "throttled": out[1].split("=")[-1].strip(), "iface": out[2].strip(),
                "rx": int(out[3]), "tx": int(out[4]), "low_voltage": int(out[5])}

    def edge_tpu_speed(self):
        """USB speed in Mbit/s of the attached Edge TPU, or None."""
        out = self.sh("for d in /sys/bus/usb/devices/*; do "
                      "id=$(cat $d/idVendor 2>/dev/null):$(cat $d/idProduct 2>/dev/null); "
                      "case $id in 18d1:9302|1a6e:089a) cat $d/speed;; esac; done", check=False)
        return int(float(out.split()[0])) if out.split() else None


def cool_down(board, args):
    start = time.time()
    while True:
        temp = board.state()["temp_C"]
        if temp <= args.max_temp:
            say(f"  board at {temp:.1f} C after {time.time() - start:.0f} s of cooling")
            return
        if time.time() - start > args.max_cool:
            raise SetupError(f"The board is still at {temp:.1f} C after {args.max_cool:.0f} s (limit {args.max_temp:.0f} C). "
                             "Cool the room or the board, then run the same command again.")
        time.sleep(5)


def wifi_speed(board, seconds=5):
    """TCP throughput in Mbit/s, board to host ("up") and host to board ("down")."""
    out = {}
    for way in ("up", "down"):
        with socket.socket() as srv:
            if not WINDOWS:
                srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind(("0.0.0.0", PORT))
            srv.listen(1)
            srv.settimeout(20)
            send = (f"e=time.time()+{seconds}\nwhile time.time()<e: s.sendall(b)\ns.shutdown(1); s.recv(1)")
            recv = ("n=0; t=None\nwhile True:\n d=s.recv(262144)\n if not d: break\n t=t or time.time(); n+=len(d)\n"
                    "print(n*8e-6/(time.time()-t))")
            code = f"import socket,time\ns=socket.create_connection((\"{board.host_ip}\",{PORT}),10); b=bytes(65536)\n" + (send if way == "up" else recv)
            p = subprocess.Popen(board.argv(f"{board.python} -c '{code}'"), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, universal_newlines=True)
            try:
                try:
                    c, _ = srv.accept()
                except socket.timeout:
                    raise RuntimeError(f"the board could not connect to port {PORT} on this computer")
                with c:
                    c.settimeout(30)
                    if way == "up":
                        n, t0 = 0, None
                        while True:
                            d = c.recv(262144)
                            if not d:
                                break
                            t0 = t0 or now()
                            n += len(d)
                        out[way] = round(n * 8e-6 / (now() - t0), 2)
                        c.sendall(b"x")
                    else:
                        end = now() + seconds
                        while now() < end:
                            c.sendall(bytes(65536))
                        c.shutdown(socket.SHUT_WR)
                        out[way] = round(float(p.communicate(timeout=30)[0]), 2)
            finally:
                stop(p, signal.SIGTERM)
    say(f"  Wi-Fi: {out['up']:.1f} Mbit/s up, {out['down']:.1f} Mbit/s down")
    return out


# ---------------------------------------------------------------- host processes

def stop(proc, sig=signal.SIGINT, wait=10):
    if proc is None or proc.poll() is not None:
        return
    if WINDOWS:
        proc.terminate()        # no SIGINT there; the logger writes to disk every 0.4 s
    else:
        proc.send_signal(sig)
    try:
        proc.wait(timeout=wait)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def port_open(port):
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def read(path):
    if not os.path.exists(path):
        return ""
    with open(path, encoding="utf-8", errors="replace") as f:
        return re.sub(r"\x1b\[[0-9;]*m", "", f.read())


def wait_for(test, seconds, proc, what):
    end = time.time() + seconds
    while time.time() < end:
        if test():
            return
        if proc.poll() is not None:
            raise RuntimeError(f"{what} stopped early (exit code {proc.returncode})")
        time.sleep(0.2)
    raise RuntimeError(f"{what} was not ready after {seconds} s")


def host_cache(model):
    """Features of the host client's 2,500 images (CPU backbone, 4 threads), extracted once and reused by every run."""
    path = os.path.join(CACHE_DIR, f"host_client2_{model}_embeddings.npz")
    if not os.path.exists(path):
        os.makedirs(CACHE_DIR, exist_ok=True)
        weights = os.path.join(ROOT, "models", MODELS[model]["FL-CPU"])
        data = os.path.join(FL_DIR, "data", "cifar10", "client2_data")
        say(f"  extracting the host client's features for {MODELS[model]['name']} once ({os.path.relpath(path, ROOT)})")
        code = ("import sys, os, numpy as np\n"
                f"sys.path.insert(0, {FL_DIR!r})\n"
                "import tensorflow as tf\n"
                "from fl_client_host import get_image_paths, extract_embeddings_tflite\n"
                f"paths, labels, _ = get_image_paths({data!r})\n"
                f"interp = tf.lite.Interpreter(model_path={weights!r}, num_threads=4)\n"
                "interp.allocate_tensors()\n"
                "embs = extract_embeddings_tflite(paths, interp)\n"
                f"np.savez({path!r} + '.tmp.npz', embeddings=embs, labels=np.array(labels))\n"
                f"os.replace({path!r} + '.tmp.npz', {path!r})\n")
        subprocess.run([sys.executable, "-u", "-c", code], check=True)
    return path


# ---------------------------------------------------------------- one run

def load_trace(path):
    """Power trace as times and cumulative energy (J), plus the sampling gaps longer than 0.5 s."""
    t_list, e_list, gaps = [], [], []
    energy, prev_t, prev_w = 0.0, None, None
    with open(path) as f:
        for line in f:
            q = line.split()
            if len(q) < 9 or q[0] == "timestamp":
                continue
            try:
                t, w = float(q[0]), float(q[2]) * float(q[3])
            except ValueError:
                continue
            if prev_t is not None:
                if t <= prev_t:      # packets can overlap by a few ms
                    continue
                if t - prev_t > 0.5:
                    gaps.append((prev_t, t))
                energy += 0.5 * (w + prev_w) * (t - prev_t)
            t_list.append(t)
            e_list.append(energy)
            prev_t, prev_w = t, w
    return t_list, e_list, gaps


def energy_between(trace, a, b):
    t, e, _ = trace

    def at(x):
        i = bisect.bisect_left(t, x)
        if i <= 0:
            return e[0]
        if i >= len(t):
            return e[-1]
        return e[i - 1] + (e[i] - e[i - 1]) * (x - t[i - 1]) / (t[i] - t[i - 1])
    return at(b) - at(a) if b > a else 0.0


def parse_phases(path, offset):
    ev = []
    for line in read(path).split("\n"):
        q = line.split()
        if len(q) == 3 and q[0] == "#phase":
            ev.append((q[2], float(q[1]) + offset))
    first = {}
    for name, t in ev:
        first.setdefault(name, t)
    for name in ("START_LOAD_MODEL", "END_EXTRACT_FEATURES", "START_FEDERATED_LEARNING", "END_FEDERATED_LEARNING"):
        if name not in first:
            raise RuntimeError(f"Phase marker {name} is missing")
    train = list(zip([t for n, t in ev if n == "START_TRAIN_HEAD"], [t for n, t in ev if n == "END_TRAIN_HEAD"]))
    return first, train


def waiting(first, train, peer_log):
    """Intervals in which the board waits for the host client."""
    m = re.search(r"Host connecting timestamp=([\d.]+)", peer_log)
    fit = {int(r): float(s) for r, s in re.findall(r"round=(\d+) train_s=[\d.]+ total_fit_s=([\d.]+)", peer_log)}
    if not m or not fit:
        raise RuntimeError("The host client's log has no timing lines")
    start, end = first["START_FEDERATED_LEARNING"], first["END_FEDERATED_LEARNING"]
    out = [(start, min(train[0][0], max(start, float(m.group(1)))))]
    for i, (a, b) in enumerate(train):
        limit = train[i + 1][0] if i + 1 < len(train) else end
        out.append((b, min(limit, b + max(0.0, fit.get(i + 1, 0.0) - (b - a)))))
    return [(a, b) for a, b in out if b > a]


def head_parameters(dim, layers):
    if layers == 0:
        return dim * 10 + 10
    return (dim * HIDDEN_DIM + HIDDEN_DIM) + (layers - 1) * (HIDDEN_DIM ** 2 + HIDDEN_DIM) + (HIDDEN_DIM * 10 + 10)


def run_once(board, cfg, stem, args):
    """One federated run. cfg: board, model, layers, approach, run, rounds, kind, delays, wifi."""
    f = {k: f"{stem}_{k}" for k in ("power.txt", "phases.txt", "pi.log", "host_client.log", "server.log", "thermal.txt")}
    model, seed = MODELS[cfg["model"]], SEEDS[cfg["run"] - 1]
    weights = f"../models/{model[cfg['approach']]}"
    data, epochs = data_dir(cfg["n_train"]), cfg["epochs"]
    accuracy = cfg["kind"] == "accuracy"       # no meter and no cooling, but evaluation in every round

    # Leftovers of an interrupted run would disturb this one
    board.sh(f"pkill -f '[f]l_client.py'; cd {board.repo} && [ -f sampler.pid ] && kill $(cat sampler.pid) 2>/dev/null; "
             "rm -f sampler.pid thermal.txt; true")
    if port_open(PORT):
        raise SetupError(f"Port {PORT} on this computer is in use. Stop the old Flower server first.")
    # Same starting point for every run: images and backbone already in memory
    board.sh(f"cd {board.repo}/federated_learning && find {data} -type f -exec cat {{}} + > /dev/null && cat {weights} > /dev/null",
             timeout=600)
    if not accuracy:
        cool_down(board, args)
    offset0, rtt = board.clock_offset()

    server = peer = meter = pi = None
    logs = []

    def spawn(cmd, log, env=None):
        logs.append(open(log, "w", buffering=1))
        return subprocess.Popen(cmd, stdout=logs[-1], stderr=subprocess.STDOUT, env=env)

    try:
        server = spawn([sys.executable, "-u", os.path.join(SCRIPT_DIR, "fl_server_experiments.py"), "--feature_dim", str(model["dim"]),
                        "--num_rounds", str(cfg["rounds"]), "--num_head_layers", str(cfg["layers"]), "--hidden_dim", str(HIDDEN_DIM),
                        "--seed", str(seed), "--local_epochs", str(epochs), "--server_address", f"0.0.0.0:{PORT}"]
                       + (["--evaluate"] if accuracy else []), f["server.log"])
        wait_for(lambda: port_open(PORT), 60, server, "The Flower server")

        off_delay, round_delay = cfg["delays"] or (0.0, 1e-4)   # 1e-4 s adds no delay but logs each round's time
        peer_cmd = [sys.executable, "-u", os.path.join(FL_DIR, "fl_client_host.py"),
                    "--embedding_extractor_path", os.path.join(ROOT, "models", model["FL-CPU"]),
                    "--data_dir", os.path.join(FL_DIR, "data", "cifar10", "client2_data"), "--num_classes", "10",
                    "--server_address", f"127.0.0.1:{PORT}", "--num_head_layers", str(cfg["layers"]), "--hidden_dim", str(HIDDEN_DIM),
                    "--local_epochs", str(epochs), "--seed", str(seed), "--embedding_cache", host_cache(cfg["model"]),
                    "--simulate_offline_delay", str(off_delay), "--simulate_round_delay", str(round_delay)] + (["--track_accuracy"] if accuracy else [])
        peer_env = dict(os.environ, OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="4")
        start_file = stem + "_peer_start.txt"                  # the board's start, for the peer's offline delay
        if os.path.exists(start_file):
            os.remove(start_file)
        if cfg["delays"]:
            peer_cmd += ["--offline_start_file", start_file]
        peer = spawn(peer_cmd, f["host_client.log"], peer_env)  # ready before the board starts
        ready = "waiting for the start time" if cfg["delays"] else "Host connecting timestamp"
        wait_for(lambda: ready in read(f["host_client.log"]), 120, peer, "The host client")

        if not accuracy:
            meter = spawn(meter_command(f["power.txt"]), stem + "_meter.log")
            wait_for(lambda: len(read(f["power.txt"]).split("\n")) > 50, 15, meter, "The power meter")
        before = board.state()

        sampler = ("( for i in $(seq 4000); do echo \"$(date +%s.%N) $(cat /sys/class/thermal/thermal_zone0/temp) "
                   "$(vcgencmd get_throttled)\"; sleep 5; done > ../thermal.txt 2>/dev/null ) < /dev/null > /dev/null 2>&1 & "
                   "S=$!; echo $S > ../sampler.pid; ")
        client = (f"OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 {board.python} -u fl_client.py --embedding_extractor_path {weights} "
                  f"--data_dir {data} --num_classes 10 --server_address {board.host_ip}:{PORT} --num_threads 4 "
                  f"--num_head_layers {cfg['layers']} --hidden_dim {HIDDEN_DIM} --local_epochs {epochs} --seed {seed}"
                  + ("" if cfg["n_train"] == TRAIN_IMAGES else " --test_percent 0")
                  + (f" --track_accuracy --embedding_cache ../{feature_file(cfg['model'], cfg['approach'])}" if accuracy else ""))
        pi = spawn(board.argv(f"cd {board.repo}/federated_learning && {{ {sampler}{client}; rc=$?; kill $S; exit $rc; }}"), f["pi.log"])
        if cfg["delays"]:       # the peer's offline delay counts from the board's START_LOAD_MODEL, converted to this computer's clock
            mark = re.compile(r"START_LOAD_MODEL at timestamp ([0-9.]+)")
            wait_for(lambda: mark.search(read(f["pi.log"])), 300, pi, "The board's client")
            with open(start_file + ".tmp", "w") as fp:
                fp.write(f"{float(mark.search(read(f['pi.log'])).group(1)) + offset0:.6f}\n")
            os.replace(start_file + ".tmp", start_file)

        end = time.time() + args.timeout
        while pi.poll() is None:
            if time.time() > end:
                raise RuntimeError(f"The run took longer than {args.timeout:.0f} s")
            for p, name in ((server, "The Flower server"), (peer, "The host client"), (meter, "The power meter")):
                if p is not None and p.poll() not in (None, 0):
                    raise RuntimeError(f"{name} stopped early (exit code {p.returncode})")
            time.sleep(0.5)
        if pi.returncode != 0:
            raise RuntimeError(f"The board's client failed (exit code {pi.returncode}); see its _pi.log in raw_logs/failed")
        time.sleep(1.0)
        stop(meter)
        after = board.state()
        for p in (peer, server):
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                stop(p, signal.SIGTERM)
    finally:
        for p in (pi, meter, peer, server):
            stop(p, signal.SIGTERM)
        for fp in logs:
            fp.close()

    offset1, _ = board.clock_offset()
    for name, remote in (("phases.txt", "fnirsi-usb-power-data-logger/phases.txt"), ("thermal.txt", "thermal.txt")):
        with open(f[name], "w") as fp:
            fp.write(board.sh(f"cat {board.repo}/{remote}") + "\n")
    if accuracy:
        return evaluate_accuracy(cfg, f, seed)
    return evaluate(cfg, f, before, after, offset0, offset1, rtt, seed)


def feature_file(model, approach):
    return f"features/{model}_{approach}.npz"


def row_key(cfg, seed):
    return {"experiment": cfg["experiment"], "kind": cfg["kind"], "board": cfg["board"], "model": cfg["model"],
            "layers": cfg["layers"], "approach": cfg["approach"], "run": cfg["run"], "seed": seed, "rounds": cfg["rounds"],
            "local_epochs": cfg["epochs"], "n_train": cfg["n_train"], "order": cfg["order"], "edge_tpu": cfg["usb"] is not None}


def evaluate_accuracy(cfg, f, seed):
    """Test accuracy of the global model after every round, on the 500 test images of each client."""
    acc = {}
    for who in ("pi.log", "host_client.log"):
        recs = [json.loads(x) for x in re.findall(r"\[ROUND_METRICS\] (\{.*?\})", read(f[who]))]
        if [r["round"] for r in recs] != list(range(1, cfg["rounds"] + 1)):
            raise RuntimeError(f"Incomplete accuracy log: {len(recs)} of {cfg['rounds']} rounds in {who}")
        acc[who] = recs
    return dict(row_key(cfg, seed), started=datetime.now().isoformat(timespec="seconds"),
                test_acc=[r["test_acc"] for r in acc["pi.log"]], train_acc=[r["train_acc"] for r in acc["pi.log"]],
                peer_test_acc=[r["test_acc"] for r in acc["host_client.log"]])


def evaluate(cfg, f, before, after, offset0, offset1, rtt, seed):
    """Check that the run is complete and turn its logs into one result row."""
    if abs(offset1 - offset0) > 0.1:
        raise RuntimeError(f"The clocks moved by {1000 * (offset1 - offset0):.0f} ms during the run")
    first, train = parse_phases(f["phases.txt"], 0.5 * (offset0 + offset1))
    rounds = cfg["rounds"]
    server = read(f["server.log"])
    ok = len(re.findall(r"aggregate_fit: received 2 results and 0 failures", server))
    if len(train) != rounds or ok != rounds:
        raise RuntimeError(f"Incomplete run: {len(train)} rounds on the board, {ok} of {rounds} with both clients")
    if "aggregate_evaluate: received" in server:
        raise RuntimeError("The server ran an evaluation; it should be off")

    t0, fl0, t1 = first["START_LOAD_MODEL"], first["START_FEDERATED_LEARNING"], first["END_FEDERATED_LEARNING"]
    trace = load_trace(f["power.txt"])
    if not trace[0] or trace[0][0] > t0 or trace[0][-1] < t1:
        raise RuntimeError("The power trace does not cover the whole run")
    lost = sum(min(b, t1) - max(a, t0) for a, b in trace[2] if b > t0 and a < t1)
    if lost > 0.01 * (t1 - t0):
        raise RuntimeError(f"The power trace misses {lost:.1f} s of the run")

    wait = waiting(first, train, read(f["host_client.log"]))
    both = lambda ivs: (sum(b - a for a, b in ivs), sum(energy_between(trace, a, b) for a, b in ivs))
    (off_s, off_J), (on_s, on_J) = both([(t0, fl0)]), both([(fl0, t1)])
    (tr_s, tr_J), (wt_s, wt_J) = both(train), both(wait)
    (ld_s, ld_J), (ex_s, ex_J) = both([(t0, first["END_LOAD_MODEL"])]), both([(first["START_EXTRACT_FEATURES"], first["END_EXTRACT_FEATURES"])])

    # End of round i = start of head training in round i + 1 (after upload, aggregation and download)
    ends = [a for a, _ in train[1:]] + [t1]
    temps, flags = [], []
    for line in read(f["thermal.txt"]).split("\n"):
        q = line.split()
        if len(q) == 3 and "=" in q[2]:
            temps.append(int(q[1]) / 1000.0)
            flags.append(int(q[2].split("=")[1], 16))
    share = lambda bit: round(sum(1 for x in flags if x & bit) / len(flags), 3) if flags else None
    wifi = cfg["wifi"] or {"up": None, "down": None}
    return {
        **row_key(cfg, seed),
        "started": datetime.fromtimestamp(t0).isoformat(timespec="seconds"),
        "load_s": ld_s, "extract_s": ex_s, "load_J": ld_J, "extract_J": ex_J, "offline_s": off_s, "train_s": tr_s, "wait_s": wt_s, "comm_s": on_s - tr_s - wt_s, "e2e_s": off_s + on_s,
        "offline_J": off_J, "train_J": tr_J, "wait_J": wt_J, "comm_J": on_J - tr_J - wt_J, "e2e_J": off_J + on_J,
        "train_ms_per_round": 1000 * tr_s / rounds,
        "temp_start_C": before["temp_C"], "temp_end_C": after["temp_C"], "temp_max_C": max(temps + [after["temp_C"]]),
        "low_voltage_events": after["low_voltage"] - before["low_voltage"], "share_undervoltage": share(0x1), "share_freq_capped": share(0x2), "share_throttled": share(0x4), "share_soft_limit": share(0x8),
        "flags_before": before["throttled"], "flags_after": after["throttled"],
        "iface": before["iface"], "rx_MB": (after["rx"] - before["rx"]) / 1e6, "tx_MB": (after["tx"] - before["tx"]) / 1e6,
        "head_MB": 4e-6 * head_parameters(MODELS[cfg["model"]]["dim"], cfg["layers"]),
        "wifi_up_Mbps": wifi["up"], "wifi_down_Mbps": wifi["down"],
        "clock_rtt_ms": 1000 * rtt, "clock_drift_ms": 1000 * (offset1 - offset0), "power_gap_s": lost,
        "round_end_s": [round(t - t0, 4) for t in ends], "round_end_J": [round(energy_between(trace, t0, t), 4) for t in ends],
        "peer_offline_delay_s": cfg["delays"][0] if cfg["delays"] else None, "peer_round_delay_s": cfg["delays"][1] if cfg["delays"] else None,
    }


def run_usb(board, cfg, stem, args):
    """Edge TPU extraction of 2,000 images on the current USB port, image by image. No FL and no power meter."""
    weights = f"../models/{MODELS[cfg['model']]['FL-ETPU']}"
    board.sh(f"cd {board.repo}/federated_learning && find {data_dir(TRAIN_IMAGES)} -type f -exec cat {{}} + > /dev/null && cat {weights} > /dev/null", timeout=600)
    cool_down(board, args)
    board.sh(f"cd {board.repo}/federated_learning && {board.python} -u usb_timing.py --model {weights} --data_dir {data_dir(TRAIN_IMAGES)} "
             f"--images {TRAIN_IMAGES} --output ../usb_timing.csv", timeout=args.timeout)
    with open(stem + "_per_image.csv", "w") as fp:
        fp.write(board.sh(f"cat {board.repo}/usb_timing.csv") + "\n")
    with open(stem + "_per_image.csv") as fp:
        rows = list(csv.DictReader(fp))
    speed = board.edge_tpu_speed()
    if len(rows) != TRAIN_IMAGES or speed != cfg["usb"]:
        raise RuntimeError(f"Incomplete run: {len(rows)} images, USB speed {speed}")
    total = sum(float(r["total_ms"]) for r in rows)
    return dict(row_key(cfg, None), usb_Mbps=speed, started=datetime.now().isoformat(timespec="seconds"),
                preprocess_ms=statistics.mean(float(r["preprocess_ms"]) for r in rows), inference_ms=statistics.mean(float(r["inference_ms"]) for r in rows),
                extract_s=total / 1000, images_per_s=1000 * len(rows) / total)


def run_idle(board, cfg, stem, args):
    """Mean power of the idle board over one minute."""
    time.sleep(10)
    with open(stem + "_meter.log", "w") as log:
        meter = subprocess.Popen(meter_command(stem + "_power.txt"), stdout=log, stderr=subprocess.STDOUT)
        try:
            time.sleep(63)
            if meter.poll() is not None:
                raise RuntimeError("The power meter stopped early")
        finally:
            stop(meter)
    t, e, _ = load_trace(stem + "_power.txt")
    if not t or t[-1] - t[0] < 55:
        raise RuntimeError("The power trace is too short")
    watts = e[-1] / (t[-1] - t[0])
    if watts < 0.5:
        raise SetupError(f"The meter reads {watts:.2f} W. Connect it between the supply and the board.")
    return dict(row_key(cfg, None), edge_tpu=cfg["usb"] is not None, power_W=watts, started=datetime.now().isoformat(timespec="seconds"))


# ---------------------------------------------------------------- checks

def sha(path):
    with open(path, "rb") as fp:
        return hashlib.sha256(fp.read().replace(b"\r\n", b"\n")).hexdigest()


def check(board, exp, args):
    """Everything that can be verified before the long runs. Raises SetupError with all problems at once."""
    kind = exp.get("kind", "standard")
    federated, metered = kind not in ("usb", "idle"), kind not in ("usb", "accuracy")
    bad = []
    say(f"Checking {board.host} (this computer is {board.host_ip})")
    board.sh("true")
    name = board.sh("tr -d '\\0' < /proc/device-tree/model")
    found = [b for b in BOARDS if BOARDS[b]["match"] in name]
    if exp["board"] is None:
        if not found:
            raise SetupError(f"Unknown board: {name}")
        exp["board"] = found[0]
    spec = BOARDS[exp["board"]]
    if exp["board"] not in found:
        bad.append(f"This experiment needs a {spec['name']}, but the board says: {name}. Set PI_HOST or --pi_host.")
    fdir = f"{board.repo}/federated_learning"
    for fn in ("usb_timing.py",):
        with open(os.path.join(FL_DIR, fn), "rb") as fp:
            r = subprocess.run(board.argv(f"mkdir -p {board.repo}/features && cat > {fdir}/{fn}"), input=fp.read().replace(b"\r\n", b"\n"), timeout=30)
        if r.returncode != 0:
            raise SetupError(f"Cannot write to {fdir} on the board. Is the repo there? Set PI_REPO_DIR if it has another name.")
    for fn in ("fl_client.py", "softmax_regression.py"):
        remote = board.sh(f"sha256sum {fdir}/{fn}", check=False).split()
        if not remote or remote[0] != sha(os.path.join(FL_DIR, fn)):
            bad.append(f"{fn} on the board is missing or differs from this computer. Run `git pull` on both.")
    for m in exp["models"]:
        for a in exp.get("approaches", APPROACHES):
            fn = MODELS[m][a]
            remote = board.sh(f"sha256sum {board.repo}/models/{fn}", check=False, timeout=120).split()
            with open(os.path.join(ROOT, "models", fn), "rb") as fp:
                if not remote or remote[0] != hashlib.sha256(fp.read()).hexdigest():
                    bad.append(f"models/{fn} on the board is missing or different.")
    if exp["models"]:
        for size in exp.get("sizes", [TRAIN_IMAGES]):
            want = 2500 if size == TRAIN_IMAGES else size
            n = board.sh(f"cd {fdir} && find {data_dir(size)} -type f ! -name '.*' 2>/dev/null | wc -l", check=False).strip() or "0"
            if n != str(want):
                bad.append(f"The board has {n} images in {data_dir(size)}; expected {want}. Run benchmarks/prepare_data.py.")
    if federated:
        peer_data = os.path.join(FL_DIR, "data", "cifar10", "client2_data")
        n = sum(1 for _, _, fs in os.walk(peer_data) for x in fs if not x.startswith("."))
        if n != 2500:
            bad.append(f"This computer has {n} images in client2_data; expected 2500. Run benchmarks/prepare_data.py.")
    st = board.state()
    say(f"  {name}, {st['temp_C']:.1f} C, throttle flags {st['throttled']}, network interface {st['iface']}")
    if st["low_voltage"] or int(st["throttled"], 16) & 0x10001:
        say(f"  WARNING: the board reported low voltage {st['low_voltage']} time(s) since it started. This can slow the CPU. "
            "Use the official 27 W supply and a short, thick cable, then restart the board.")
    amps = board.sh("od -An -tu1 /proc/device-tree/chosen/power/max_current 2>/dev/null", check=False).split()
    if exp["board"] == "pi5" and metered and len(amps) == 4 and int(amps[2]) * 256 + int(amps[3]) < 5000:
        say(f"  WARNING: the Pi 5 sees a {(int(amps[2]) * 256 + int(amps[3])) / 1000:.0f} A supply instead of 5 A. Check the supply, the meter and every cable.")
    if federated and not st["iface"].startswith("wl"):
        bad.append(f"The board reaches this computer over {st['iface']}, not Wi-Fi. Unplug the network cable.")
    usb = board.edge_tpu_speed()
    exp["usb_found"] = usb
    if kind == "idle":
        say(f"  Edge TPU {'attached' if usb else 'not attached'}; this run measures the idle power in that state")
    elif kind == "unplugged" or args.no_edge_tpu:
        if usb:
            bad.append("Unplug the Edge TPU for this experiment.")
        if args.no_edge_tpu and args.approach != "FL-CPU":
            bad.append("--no_edge_tpu needs --approach FL-CPU.")
    elif usb != spec["usb"] and not (kind == "usb" and usb in (480, 5000)):
        bad.append(f"Edge TPU: expected {spec['usb']} Mbit/s USB, found {usb or 'no device'}. Check the port (blue = USB 3.0).")
    else:
        warm = ("from pycoral.utils.edgetpu import make_interpreter; "
                f"make_interpreter(\"../models/{MODELS['mobilenet']['FL-ETPU']}\", device=\":0\").allocate_tensors()")
        try:
            board.sh(f"cd {fdir} && {board.python} -c '{warm}'", timeout=120)
        except RuntimeError as e:
            bad.append(f"The Edge TPU does not start: {e}")
    if not federated:
        pass
    elif port_open(PORT):
        bad.append(f"Port {PORT} on this computer is in use. Stop the old Flower server.")
    else:
        try:
            wifi_speed(board)
        except (RuntimeError, OSError, ValueError, subprocess.TimeoutExpired) as e:
            bad.append(f"Wi-Fi test: {e}. Allow TCP port {PORT} from {board.ip} in the firewall of this computer (see the README).")
    _, rtt = board.clock_offset()
    say(f"  clock check round trip {1000 * rtt:.1f} ms")
    try:
        import hid
        if metered and not hid.enumerate(0x2E3C, 0x5558):
            bad.append("The FNB58 power meter is not connected to this computer.")
    except ImportError:
        bad.append("Python package hidapi is missing on this computer.")
    if kind in DELAYED:
        try:
            say("  peer delay from experiment 2 (Pi 3B, FL-CPU): %.2f s offline, %.4f s per round" % peer_delays())
        except SetupError as e:
            bad.append(str(e))
    if bad:
        raise SetupError("Fix these first:\n  - " + "\n  - ".join(bad))
    say("Setup is fine.")


# ---------------------------------------------------------------- experiments

def results(folder=OUT_DIR):
    rows = []
    for base, _, files in os.walk(folder):
        if os.path.basename(base) == "raw_logs":
            for fn in sorted(files):
                if fn.endswith("_result.json"):
                    with open(os.path.join(base, fn)) as fp:
                        rows.append(json.load(fp))
    return rows


def peer_delays(approach="FL-CPU"):
    """Offline time and head training per round of the Pi 3B with MobileNetV1 and a linear head (experiment 2)."""
    q = [r for r in results() if r["kind"] == "standard" and r["board"] == "pi3b"
         and r["model"] == "mobilenet" and r["layers"] == 0 and r["approach"] == approach]
    if len(q) < 5:
        raise SetupError(f"The delayed peer copies the Pi 3B's measured times: finish experiment 2 first ({len(q)} of 5 MobileNetV1 {approach} runs found).")
    return statistics.mean(r["offline_s"] for r in q), statistics.mean(r["train_s"] / r["rounds"] for r in q)


def run_experiment(board, number, args):
    exp = EXPERIMENTS[number]
    kind, rounds = exp.get("kind", "standard"), exp.get("rounds", 40)
    out = SMOKE_DIR if args.smoke else OUT_DIR
    if args.smoke:
        rounds = 2
    raw = os.path.join(out, f"{exp['board']}_{kind}", "raw_logs")
    os.makedirs(raw, exist_ok=True)
    os.makedirs(CACHE_DIR, exist_ok=True)
    if kind not in ("usb", "idle"):
        for m in exp["models"]:
            host_cache(m)
    run_kind = {"usb": run_usb, "idle": run_idle}.get(kind, run_once)
    usb = exp.get("usb_found")

    plan = []
    for m in exp["models"] or [None]:
        for layer in [x for x in exp.get("layers", [0]) if not args.layers or x in args.layers]:
            for epochs in exp.get("epochs", [LOCAL_EPOCHS]):
                for size in exp.get("sizes", [TRAIN_IMAGES]):
                    for peer in (["FL-CPU"] if kind in DELAYED else [None]):
                        for run in range(1, args.runs + 1):
                            apps = [a for a in exp.get("approaches", APPROACHES) if args.approach in (None, a)] if kind != "idle" else ["idle"]
                            plan.append((m, layer, epochs, size, peer, run, apps if run % 2 else apps[::-1]))
    if args.smoke:      # the first backbone and depth, for every epoch count, size and peer; one run of each approach
        first = set()
        plan = [p for p in plan if p[5] == 1 and p[:2] == plan[0][:2] and not (p[2:5] in first or first.add(p[2:5]))]
    total, done = sum(len(p[6]) for p in plan), 0
    for m, layer, epochs, size, peer, run, apps in plan:
        delays = peer_delays(peer) if peer else None
        wifi = None
        for order, a in enumerate(apps, 1):
            done += 1
            name = {"usb": f"{m}_usb{usb}", "idle": "with_edge_tpu" if usb else "without_edge_tpu"}.get(kind, f"{m}_L{layer}_E{epochs}_N{size}_{a}")
            stem = os.path.join(raw, f"{name}_run{run}")
            if os.path.exists(stem + "_result.json"):
                continue
            say(f"Run {done}/{total}: experiment {number}, {os.path.basename(stem)}")
            cfg = {"experiment": number, "kind": kind, "board": exp["board"], "model": m, "layers": layer, "approach": a, "run": run, "rounds": rounds,
                   "epochs": epochs, "n_train": size, "delays": delays, "order": order, "usb": usb}
            for attempt in range(1, 4):
                try:
                    if kind not in ("usb", "idle", "accuracy"):
                        wifi = wifi or wifi_speed(board)
                    row = run_kind(board, dict(cfg, wifi=wifi), stem, args)
                    break
                except SetupError:
                    raise
                except (RuntimeError, OSError, ValueError, KeyError, IndexError, subprocess.SubprocessError) as e:
                    say(f"  attempt {attempt} failed: {e}")
                    keep_failed(raw, stem, e)
                    if attempt == 3:
                        raise SetupError("Three attempts failed, so I stopped. Finished runs are saved; run the same command again to continue.")
                    time.sleep(20)
            with open(stem + "_result.json.tmp", "w") as fp:
                json.dump(row, fp, indent=1)
            os.replace(stem + "_result.json.tmp", stem + "_result.json")
            if kind == "accuracy":
                say(f"  test accuracy after round {rounds}: {100 * row['test_acc'][-1]:.1f}%")
            elif kind == "usb":
                say(f"  preprocessing {row['preprocess_ms']:.2f} ms + inference {row['inference_ms']:.2f} ms per image")
            elif kind == "idle":
                say(f"  {row['power_W']:.2f} W")
            else:
                say(f"  offline {row['offline_s']:.1f} s + training {row['train_s']:.1f} s + communication {row['comm_s']:.1f} s + waiting {row['wait_s']:.1f} s "
                    f"= {row['e2e_s']:.1f} s, {row['e2e_J']:.0f} J, max {row['temp_max_C']:.0f} C")
                if row["low_voltage_events"]:
                    say("  WARNING: low voltage during this run. Fix the power supply and repeat it.")
    if kind == "accuracy":
        os.makedirs(os.path.join(out, "features"), exist_ok=True)
        for m in exp["models"]:
            for a in APPROACHES:
                fn = feature_file(m, a)
                r = subprocess.run(board.argv(f"cat {board.repo}/{fn}"), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, timeout=600)
                if r.returncode != 0 and args.smoke:     # a smoke test runs only the first backbone
                    say(f"  smoke test: {fn} is not on the board, skipped")
                    continue
                if r.returncode != 0:
                    raise SetupError(f"Could not fetch {fn} from the board")
                with open(os.path.join(out, fn), "wb") as fp:
                    fp.write(r.stdout)
        say(f"  copied the features to {os.path.relpath(os.path.join(out, 'features'), ROOT)}")
    say("Experiment finished. Tables and figures: python benchmarks/make_paper_outputs.py")
    summary(args)


def keep_failed(raw, stem, error):
    """Failed attempts are kept, so the record shows every run that was started."""
    folder = os.path.join(raw, "failed", f"{os.path.basename(stem)}_{datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(folder, exist_ok=True)
    for fn in os.listdir(raw):
        if fn.startswith(os.path.basename(stem) + "_") and not fn.endswith("_result.json"):
            os.replace(os.path.join(raw, fn), os.path.join(folder, fn))
    with open(os.path.join(folder, "reason.txt"), "w") as fp:
        fp.write(str(error) + "\n")


# ---------------------------------------------------------------- summary

def summary(args):
    folder = SMOKE_DIR if getattr(args, "smoke", False) else OUT_DIR
    rows = [r for r in results(folder) if "e2e_s" in r]
    if not rows:
        return say("No timing runs to summarise yet.")
    keys = list(dict.fromkeys(k for r in rows for k in r if not isinstance(r[k], list)))     # older runs lack newer fields
    with open(os.path.join(folder, "all_runs.csv"), "w", newline="") as fp:
        w = csv.DictWriter(fp, keys)
        w.writeheader()
        w.writerows({k: round(r[k], 4) if isinstance(r.get(k), float) else r.get(k, "") for k in keys} for r in rows)

    mean = lambda q, k: statistics.mean(r[k] for r in q)

    def ms(q, k, d=2):
        v = [r[k] for r in q]
        return f"{statistics.mean(v):.{d}f} ± {statistics.stdev(v) if len(v) > 1 else 0:.{d}f}"
    groups = {}
    for r in rows:
        groups.setdefault((r["kind"], r["board"], r["model"], r["layers"], r["local_epochs"], r["n_train"]), {}).setdefault(r["approach"], []).append(r)
    order = sorted(groups, key=lambda k: (["standard", "epochs", "size", "rounds", "delayed", "unplugged"].index(k[0]), -int(k[1] == "pi5"), k[2] != "mobilenet", k[3], k[4], k[5]))
    label = lambda k: f"{BOARDS[k[1]]['name']}, {MODELS[k[2]]['name']}, L={k[3]}" + ("" if k[0] == "standard" else f" ({k[0]})") + (
        f", {k[4]} epoch(s)" if k[4] != LOCAL_EPOCHS else "") + (f", {k[5]} images" if k[5] != TRAIN_IMAGES else "")

    out = ["# Results", "", f"Mean ± sample standard deviation. Written {datetime.now():%Y-%m-%d %H:%M}.", "", "## Measured time and energy", "",
           "| Configuration | Approach | Runs | Offline (s) | Head training (s) | Communication (s) | Waiting (s) | End-to-end (s) | Offline (J) | Head training (J) | Communication (J) | Waiting (J) | End-to-end (J) | Training per round (ms) |",
           "|---" * 14 + "|"]
    for k in order:
        for a in APPROACHES:
            q = groups[k].get(a)
            if q:
                out.append("| " + " | ".join([label(k), a, str(len(q))] + [ms(q, c) for c in (
                    "offline_s", "train_s", "comm_s", "wait_s", "e2e_s", "offline_J", "train_J", "comm_J", "wait_J", "e2e_J")] + [ms(q, "train_ms_per_round", 1)]) + " |")

    out += ["", "## FL-ETPU against FL-CPU", "",
            "Measured: ratio of the mean end-to-end values. Range: lowest and highest ratio over the pairs. "
            "Predicted: the offline phase of FL-ETPU plus the online phase of FL-CPU. "
            "Energy as measured: on the Raspberry Pi 5, FL-CPU includes the idle draw of the connected Edge TPU, which "
            "make_paper_outputs.py subtracts for the paper.", "",
            "| Configuration | Pairs | Speedup, measured | Range | Speedup, predicted | Energy reduction, measured | Range | Energy reduction, predicted |",
            "|---" * 8 + "|"]
    for k in order:
        c = {r["run"]: r for r in groups[k].get("FL-CPU", [])}
        e = {r["run"]: r for r in groups[k].get("FL-ETPU", [])}
        both = sorted(set(c) & set(e))
        if not both or k[0] == "unplugged":
            continue
        C, E = [c[i] for i in both], [e[i] for i in both]
        cells = [label(k), str(len(both))]
        for u in ("s", "J"):
            pair = [c[i][f"e2e_{u}"] / e[i][f"e2e_{u}"] for i in both]
            total = mean(C, f"e2e_{u}")
            cells += [f"**{total / mean(E, f'e2e_{u}'):.2f}×**", f"{min(pair):.2f}–{max(pair):.2f}",
                      f"{total / (mean(E, f'offline_{u}') + total - mean(C, f'offline_{u}')):.2f}×"]
        out.append("| " + " | ".join(cells) + " |")

    un = [k for k in order if k[0] == "unplugged"]
    if un:
        out += ["", "## Edge TPU unplugged (FL-CPU)", "", "| Configuration | Plugged in (W) | Unplugged (W) | Difference (W) |", "|---" * 4 + "|"]
        for k in un:
            p = groups.get(("standard",) + k[1:], {}).get("FL-CPU")
            q = groups[k]["FL-CPU"]
            if p:
                a, b = mean(p, "e2e_J") / mean(p, "e2e_s"), mean(q, "e2e_J") / mean(q, "e2e_s")
                out.append(f"| {label(k)} | {a:.2f} | {b:.2f} | {a - b:.2f} |")

    out += ["", "## Conditions", "",
            "Data per round: bytes received plus sent by the board, divided by the rounds (it includes protocol overhead and the log stream). "
            "Expected: twice the head size. Low voltage: times the supply voltage dropped during a run. Frequency limited: share of 5-second samples with the CPU clock capped or throttled.", "",
            "| Configuration | Approach | Start (°C) | Max (°C) | Frequency limited | Low voltage | Wi-Fi up / down (Mbit/s) | Data per round (MB) | Expected (MB) |", "|---" * 9 + "|"]
    for k in order:
        for a in APPROACHES:
            q = groups[k].get(a)
            if not q:
                continue
            pc = lambda *ks: "%.0f%%" % (100 * statistics.mean(max(r[x] or 0 for x in ks) for r in q))
            wf = lambda x: "%.1f" % statistics.mean([r[x] for r in q if r[x]] or [0])
            out.append("| " + " | ".join([label(k), a, f"{min(r['temp_start_C'] for r in q):.0f}–{max(r['temp_start_C'] for r in q):.0f}",
                                          f"{max(r['temp_max_C'] for r in q):.0f}", pc("share_freq_capped", "share_throttled", "share_soft_limit"), str(sum(r["low_voltage_events"] for r in q)),
                                          f"{wf('wifi_up_Mbps')} / {wf('wifi_down_Mbps')}",
                                          f"{statistics.mean((r['rx_MB'] + r['tx_MB']) / r['rounds'] for r in q):.2f}", f"{2 * q[0]['head_MB']:.2f}"]) + " |")
    path = os.path.join(folder, "summary.md")
    with open(path, "w", encoding="utf-8") as fp:
        fp.write("\n".join(out) + "\n")
    say(f"Wrote {path} and all_runs.csv ({len(rows)} runs)")


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,
                                 description="All experiments of the paper that need a Raspberry Pi.",
                                 epilog="experiments:\n" + "\n".join(f"  {k:>2}  {v['what']}" for k, v in EXPERIMENTS.items()))
    ap.add_argument("command", choices=["list", "check", "run", "summary"])
    ap.add_argument("experiment", nargs="?", choices=list(EXPERIMENTS))
    ap.add_argument("--runs", type=int, default=5, choices=range(1, 6), help="repeats per configuration (default: 5)")
    ap.add_argument("--layers", type=int, nargs="+", help="only these head depths, e.g. --layers 3 12")
    ap.add_argument("--approach", choices=APPROACHES, help="only this approach; the other one can then be calculated (experiments 3 and 4)")
    ap.add_argument("--pi_host", default=PI_HOST, help="user@address of the board (default: PI_HOST)")
    ap.add_argument("--pi_python", default=PI_PYTHON, help="Python on the board (default: PI_PYTHON)")
    ap.add_argument("--no_edge_tpu", action="store_true", help="FL-CPU with the Edge TPU removed, e.g. on a board that cannot power it under load (use with --approach FL-CPU)")
    ap.add_argument("--max_temp", type=float, default=58.0, help="start a run at or below this temperature in C (default: 58)")
    ap.add_argument("--max_cool", type=float, default=1800.0, help="stop if cooling takes longer than this, in s (default: 1800)")
    ap.add_argument("--smoke", action="store_true", help="test: the first configuration, one run of each approach, 2 rounds; kept in results/smoke")
    ap.add_argument("--timeout", type=float, default=10800.0, help="longest allowed run in s (default: 10800)")
    args = ap.parse_args()
    try:
        if args.command == "list":
            print(f"{'#':>2}  {'experiment':<62}{'hours':>6}  used for")
            for k, v in EXPERIMENTS.items():
                print(f"{k:>2}  {v['what']:<62}{v['hours']:>6}  {v['for']}")
            return
        if args.command == "summary":
            return summary(args)
        if not args.experiment:
            ap.error("give the experiment number")
        keep_awake()
        if args.command == "run" and os.path.exists(os.path.join(OUT_DIR, "HOLD")):
            raise SetupError("On hold: delete results/HOLD to start experiments again.")
        board = Board(args.pi_host, args.pi_python, PI_REPO_DIR)
        check(board, EXPERIMENTS[args.experiment], args)
        if args.command == "run":
            run_experiment(board, args.experiment, args)
    except (SetupError, RuntimeError, OSError, subprocess.SubprocessError) as e:
        sys.exit(f"\nSTOPPED: {e}")
    except KeyboardInterrupt:
        sys.exit("\nStopped by you. Finished runs are saved; run the same command again to continue.")


if __name__ == "__main__":
    main()
