#!/usr/bin/env python3
"""Writes every result table and figure of the paper from the measured runs in results/.

    python benchmarks/make_paper_outputs.py

Output, in results/paper/:
  tables/*.tex    one LaTeX table each, with the labels used in the paper
  rows/*.tex      the rows of each table in the paper's layout (see paper_rows.py)
  figures/*.pdf   the result figures, with the file names used in the paper
  numbers.json    the numbers quoted in the text of the paper
  report.md       all tables in readable form and the numbers quoted in the text

A table without measurements is skipped and listed as missing. The only fixed numbers are the simulated round counts
of Table 15 (see simulate_noniid.py), which are marked as such.

The script reads the *_result.json file of every run in results/*/raw_logs/ and saves them together in
results/runs.json; features.json holds the feature comparison of Table 11. With these two files, the outputs can be
rebuilt without the full logs (raw_logs.zip) and the feature files.
"""
import argparse
import json
import math
import os
import statistics as st
import sys

import numpy as np

from run_experiments import APPROACHES, BOARDS, BOTH, FL_DIR, MODELS, OUT_DIR, feature_file, head_parameters, results

C, E = APPROACHES                       # FL-CPU, FL-ETPU
SHORT = {"pi3b": "Pi 3B", "pi5": "Pi 5"}
TEX = {C: r"\flcpu", E: r"\fletpu", "±": r"$\pm$", "×": r"$\times$", "α": r"$\alpha$", "%": r"\%", "−": "$-$", "–": "--"}
# Simulated rounds of Table 15, used unless simulate_noniid.py has been run (it writes results/noniid.json)
ROUNDS_IN_PAPER = {"mobilenet": {"IID": 13, "alpha = 0.5": 23, "alpha = 0.1": 172}, "inception_v3": {"IID": 6, "alpha = 0.5": 11, "alpha = 0.1": 36}}


class Missing(Exception):
    pass


ENERGY = ("e2e", "offline", "load", "extract", "train", "comm", "wait")
ATTACHED = ("standard", "epochs", "size", "delayed", "rounds")   # kinds whose FL-CPU runs had the Edge TPU connected


class Data:
    def __init__(self, rows):
        self.rows = list(rows)
        self.extra = self.extra_power()
        self.rows = [self.without_idle(r) for r in self.rows]

    def extra_power(self):
        """Power the connected but unused Edge TPU adds to FL-CPU, in W: one value per board, used for both backbones.

        Measured as the difference in average power between FL-CPU runs with the Edge TPU connected (experiment 1 or 2)
        and removed (experiment 7), averaged over the backbones, since the idle Edge TPU draws the same for both.
        Without experiment 7, the idle measurement (experiment 12) is used."""
        out = {}
        for b in BOARDS:
            diff = []
            for m in BOTH:
                q = {k: [r for r in self.rows if (r["kind"], r["board"], r["model"], r["layers"], r["approach"], r["local_epochs"], r["n_train"])
                         == (k, b, m, 0, C, 10, 2000)] for k in ("standard", "unplugged")}
                if all(q.values()):
                    diff.append(st.mean(r["e2e_J"] / r["e2e_s"] for r in q["standard"]) - st.mean(r["e2e_J"] / r["e2e_s"] for r in q["unplugged"]))
            w = st.mean(diff) if diff else self.idle(b)[0]
            if w is not None:
                out.update({(b, m): w for m in BOTH})
        return out

    def without_idle(self, r):
        """FL-CPU run with the idle draw of the connected Edge TPU subtracted; the measured values stay in *_J_with_idle."""
        w = self.extra.get((r["board"], r["model"]))
        if r.get("approach") != C or w is None or "e2e_J" not in r:
            return r
        if r["kind"] not in ATTACHED or r.get("edge_tpu") is False:     # measured without the Edge TPU
            return dict(r, idle_W=w)
        r = dict(r, idle_W=w, idle_W_subtracted=w)
        for k in ENERGY:
            if r.get(f"{k}_J") is not None and r.get(f"{k}_s") is not None:
                r[f"{k}_J_with_idle"] = r[f"{k}_J"]
                r[f"{k}_J"] = r[f"{k}_J"] - w * r[f"{k}_s"]
        if r.get("round_end_J"):
            r["round_end_J"] = [j - w * t for j, t in zip(r["round_end_J"], r["round_end_s"])]
        return r

    def get(self, approach, board="pi5", model="mobilenet", layers=0, kind="standard", epochs=10, n=2000, exp=""):
        q = [r for r in self.rows if (r["kind"], r["board"], r["model"], r["layers"], r["approach"], r["local_epochs"], r["n_train"])
             == (kind, board, model, layers, approach, epochs, n)]
        if not q:
            raise Missing(f"experiment {exp}" if exp else f"{kind}, {board}, {model}, L={layers}")
        return sorted(q, key=lambda r: r["run"])

    def pair(self, **kw):
        c, e = self.get(C, **kw), self.get(E, **kw)
        runs = {r["run"] for r in c} & {r["run"] for r in e}
        return [r for r in c if r["run"] in runs], [r for r in e if r["run"] in runs]

    def idle(self, board):
        """Extra idle power of the Edge TPU and idle power with it, in W (experiment 12); None if not measured."""
        q = {s: [r["power_W"] for r in self.rows if r["kind"] == "idle" and r["board"] == board and r["edge_tpu"] == s] for s in (True, False)}
        if q[True] and q[False]:
            return st.mean(q[True]) - st.mean(q[False]), st.mean(q[True]), True
        return None, None, False


def mean(q, k):
    return st.mean(r[k] for r in q)


def ms(q, k, d=2, f=1.0):
    v = [f * r[k] for r in q]
    return f"{st.mean(v):,.{d}f} ± {st.stdev(v) if len(v) > 1 else 0:,.{d}f}"


def x(v):
    return f"{v:.2f}×"


def online(q, u, with_idle=False):
    """Mean online cost per round (u = s or J). with_idle: energy with the idle draw of a connected Edge TPU, as in FL-ETPU."""
    w = (lambda r: r.get("idle_W", 0) * (r["e2e_s"] - r["offline_s"])) if with_idle and u == "J" else (lambda r: 0)
    return st.mean((r[f"e2e_{u}"] - r[f"offline_{u}"] + w(r)) / r["rounds"] for r in q)


def model_gain(c, e, rounds, u):
    """Cost model: both approaches share the online phase, measured with FL-CPU. FL-ETPU keeps its Edge TPU connected,
    so its online energy includes the idle draw that is excluded from FL-CPU."""
    return (mean(c, f"offline_{u}") + rounds * online(c, u)) / (mean(e, f"offline_{u}") + rounds * online(c, u, with_idle=True))


def t_cdf4(t):
    """Student t distribution with 4 degrees of freedom (five seeds)."""
    a = 1 + t * t / 4
    return 0.5 + 0.375 * t / math.sqrt(a) * (1 - t * t / (12 * a))


# ---------------------------------------------------------------- output

class Report:
    def __init__(self, folder):
        self.folder, self.md, self.missing, self.notes = folder, [], [], []
        for d in ("tables", "figures"):
            os.makedirs(os.path.join(folder, d), exist_ok=True)

    def table(self, label, title, caption, head, rows, note=""):
        self.md += [f"## {title}", "", f"`tables/{label}.tex`" + (f" · {note}" if note else ""), "",
                    "| " + " | ".join(head) + " |", "|---" * len(head) + "|"] + ["| " + " | ".join(r) + " |" for r in rows] + [""]

        def tex(s):
            for a, b in TEX.items():
                s = s.replace(a, b)
            return s
        body = [r"\begin{table}[H]", f"\\caption{{{caption}}}", f"\\label{{tab:{label}}}", r"\small", r"\setlength{\tabcolsep}{4pt}",
                r"\makebox[\linewidth][c]{%", r"\begin{tabular}{@{}" + "l" * sum(h in ("Board", "Backbone", "Approach", "Data", "Port", "Pi 3B", "Pi 5", "Pi 5 runs") for h in head)
                + "c" * sum(h not in ("Board", "Backbone", "Approach", "Data", "Port", "Pi 3B", "Pi 5", "Pi 5 runs") for h in head) + "@{}}", r"\toprule",
                " & ".join(r"\textbf{" + tex(h) + "}" for h in head) + r" \\", r"\midrule"]
        last = None
        for r in rows:
            if last is not None and r[0] != last:
                body.append(r"\midrule")
            last = r[0]
            body.append(" & ".join(tex(c) for c in r) + r" \\")
        body += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
        with open(os.path.join(self.folder, "tables", label + ".tex"), "w", encoding="utf-8", newline="\n") as fp:
            fp.write("\n".join(body) + "\n")

    def text(self, title, lines):
        self.md += [f"**{title}**", ""] + [f"- {s}" for s in lines] + [""]


# ---------------------------------------------------------------- tables

def overall(d, r):
    rows, rows3, rows_v, adj = [], [], [], []
    for b in ("pi3b", "pi5"):
        for m in BOTH:
            exp = "1" if b == "pi5" else "2"
            try:
                c, e = d.pair(board=b, model=m, exp=exp)
            except Missing as miss:
                r.missing.append(f"overall, breakdown, validation: {SHORT[b]}, {MODELS[m]['name']} ({miss})")
                continue
            red_adj = mean(c, "e2e_J") / mean(e, "e2e_J")
            raw = [z.get("e2e_J_with_idle", z["e2e_J"]) for z in c]
            red = st.mean(raw) / mean(e, "e2e_J")
            if "idle_W_subtracted" in c[0]:
                adj.append(f"{SHORT[b]}, {MODELS[m]['name']}: {x(red)} with the idle Edge TPU connected, {x(red_adj)} without its idle draw of {c[0]['idle_W_subtracted']:.2f} W ({100 * (1 - red_adj / red):.0f}% lower)")
            for a, q in ((C, c), (E, e)):
                gain = ["–", "–", "–"] if a == C else [x(mean(c, "e2e_s") / mean(e, "e2e_s")), x(red_adj), x(red)]
                rows.append([SHORT[b], MODELS[m]["name"], a, ms(q, "e2e_s"), ms(q, "e2e_J")] + gain)
                rows3.append([SHORT[b], MODELS[m]["name"], a, ms(q, "offline_s"), ms(q, "train_s"), ms(q, "comm_s"), f"{100 * mean(q, 'offline_s') / mean(q, 'e2e_s'):.0f}%",
                              f"{mean(q, 'offline_J') / mean(q, 'offline_s'):.1f}"])
            row = [SHORT[b], MODELS[m]["name"]]
            for u in ("s", "J"):
                got, want = mean(c, f"e2e_{u}") / mean(e, f"e2e_{u}"), model_gain(c, e, 40, u)
                row += [x(got), x(want), f"{100 * (want / got - 1):+.1f}%"]
            rows_v.append(row)
    if not rows:
        raise Missing("experiments 1 and 2")
    r.table("overall", "Overall performance", r"End-to-end execution time and energy of \flcpu and \fletpu, both measured (mean $\pm$ standard deviation over five runs). The energy of \flcpu excludes the idle draw of the connected Edge TPU; the last column includes it.",
            ["Board", "Backbone", "Approach", "Time (s)", "Energy (J)", "Speedup", "Energy reduction", "With idle Edge TPU"], rows)
    r.table("breakdown", "Breakdown", r"Breakdown of the measured end-to-end execution time, and average board power in the offline phase.",
            ["Board", "Backbone", "Approach", "Offline (s)", "Head training (s)", "Communication (s)", "Offline share", "Offline power (W)"], rows3)
    r.table("validation", "Cost model against measurement", r"Measured gains of \fletpu over \flcpu after 40 rounds, and the gains predicted by the cost model from the offline phases of both approaches and the online phase of \flcpu.",
            ["Board", "Backbone", "Speedup, measured", "Speedup, predicted", "Error", "Energy, measured", "Energy, predicted", "Error"], rows_v)
    r.text("For the text", adj)


def parameters(d, r):
    """Parameters of the cost model, measured in the runs of experiments 1 and 2 (L = 0, 2,000 images, 10 epochs, 40 rounds).
    All calculated values in the paper use them."""
    cols, rows = [], {k: [] for k in ("T_load", "t_img", "T_off", "E_off", "t_train", "t_comm", "t", "e", "P_idle", "P_wait")}
    for b in ("pi3b", "pi5"):
        for m in BOTH:
            try:
                c, e = d.pair(board=b, model=m, exp="1" if b == "pi5" else "2")
            except Missing as z:
                r.missing.append(f"parameters, {SHORT[b]}, {MODELS[m]['name']}: needs {z}")
                continue
            cols.append(f"{SHORT[b]}, {MODELS[m]['name']}")
            n, R = c[0]["n_train"], c[0]["rounds"]
            both = lambda f, fmt: f"{fmt.format(f(c))} / {fmt.format(f(e))}"
            rows["T_load"].append(both(lambda q: mean(q, "load_s"), "{:.2f}"))
            rows["t_img"].append(both(lambda q: 1e3 * (mean(q, "offline_s") - mean(q, "load_s")) / n, "{:.1f}"))
            rows["T_off"].append(both(lambda q: mean(q, "offline_s"), "{:.1f}"))
            rows["E_off"].append(both(lambda q: mean(q, "offline_J"), "{:.0f}"))
            rows["t_train"].append(f"{1e3 * mean(c, 'train_s') / R:.0f}")
            rows["t_comm"].append(f"{1e3 * (mean(c, 'comm_s') + mean(c, 'wait_s')) / R:.0f}")
            rows["t"].append(f"{online(c, 's'):.3f}")
            rows["e"].append(f"{online(c, 'J'):.2f}")
            rows["P_idle"].append(f"{c[0].get('idle_W', float('nan')):.2f}")
            try:
                rows["P_wait"].append(f"{wait_power(d, C):.2f} / {wait_power(d, E):.2f}" if b == "pi5" and m == "mobilenet" else "–")
            except Missing:
                rows["P_wait"].append("needs experiment 5" if b == "pi5" and m == "mobilenet" else "–")
    if not cols:
        raise Missing("experiments 1 and 2")
    names = {"T_load": "Loading the backbone, T_load (s), FL-CPU / FL-ETPU", "t_img": "Extraction per image, t_img (ms), FL-CPU / FL-ETPU",
             "T_off": "Offline phase, T_off (s), FL-CPU / FL-ETPU", "E_off": "Offline energy, E_off (J), FL-CPU / FL-ETPU",
             "t_train": "Head training per round (ms)", "t_comm": "Communication per round (ms)", "t": "Online time per round, t(0) (s)",
             "e": "Online energy per round of FL-CPU, e(0) (J)", "P_idle": "Idle draw of the connected Edge TPU, P_idle (W)",
             "P_wait": "Waiting power, P_wait (W), FL-CPU / FL-ETPU"}
    r.table("parameters", "Parameters of the cost model", r"Parameters of the cost model, measured in the runs of Table~\ref{tab:overall} ($L=0$, 2,000 images, 10 local epochs; per round: mean over 40 rounds). The energy of \flcpu excludes the idle draw of the Edge TPU; \fletpu adds $P_{\mathrm{idle}}\,t(L)$ to the online energy.",
            ["Parameter"] + cols, [[names[k]] + v for k, v in rows.items()])


def rounds(d, r):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.9))
    lines = []
    for ax, u, title in zip(axes, "sJ", ("Speedup", "Energy reduction")):
        ends = []
        for b in ("pi3b", "pi5"):
            for m in BOTH:
                try:
                    c, e = d.pair(board=b, model=m, exp="1" if b == "pi5" else "2")
                except Missing as z:          # draw the boards that are there
                    if u == "s":
                        r.missing.append(f"rounds, {SHORT[b]}, {MODELS[m]['name']}: needs {z}")
                    continue
                g = np.mean([q[f"round_end_{u}"] for q in c], 0) / np.mean([q[f"round_end_{u}"] for q in e], 0)
                ax.plot(range(1, len(g) + 1), g, color=COLOR[m], marker=MARK[m], markevery=[0, 9, 19, 29, 39], ms=4.5, lw=1.5,
                        ls="-" if b == "pi3b" else "--", label=f"{SHORT[b]}, {MODELS[m]['name']}")
                ends.append((g[-1], x(g[-1])))
                far = model_gain(c, e, 200, u)
                err = ""
                if u == "s":
                    pred = st.mean(abs(q["offline_s"] + 4 * (q["round_end_s"][9] - q["offline_s"]) - q["e2e_s"]) / q["e2e_s"] for q in c)
                    err = f"; first 10 rounds predict the 40-round time within {100 * pred:.1f}%"
                lines.append(f"{title}, {SHORT[b]}, {MODELS[m]['name']}: {x(g[0])} after 1 round, {x(g[9])} after 10, {x(g[-1])} after 40, {x(far)} after 200 (model){err}")
        style(ax, title, "Number of FL rounds")
        ax.set_xticks([1, 10, 20, 30, 40])
        ax.set_xlim(0, 47)
        end_labels(ax, 41, ends)
    save(r, fig, axes[0], "rounds_gains", 4, "Figure: gains after each round")
    r.text("For the text", lines)


def usb_extra(model, speed):
    """Runs of usb_timing.py kept as per-image CSV and summary JSON (results/pi5_usb/<model>_usb<speed>/)."""
    import csv
    import glob
    q = []
    for f in sorted(glob.glob(os.path.join(OUT_DIR, "pi5_usb", f"{model}_usb{speed}", "run*_per_image.csv"))):
        with open(f) as fp:
            z = list(csv.DictReader(fp))
        with open(f.replace("_per_image.csv", "_summary.json")) as fp:
            ex = json.load(fp)["extract_s"]
        q.append({"preprocess_ms": st.mean(float(y["preprocess_ms"]) for y in z), "inference_ms": st.mean(float(y["inference_ms"]) for y in z),
                  "images_per_s": len(z) / ex})
    return q


def usb(d, r):
    rows = []
    for m in BOTH:
        for speed, port in ((480, "USB 2.0"), (5000, "USB 3.0")):
            q = [z for z in d.rows if z["kind"] == "usb" and z["model"] == m and z["usb_Mbps"] == speed]
            if len(q) < 5:          # InceptionV3 on USB 2.0: the separate session in results/pi5_usb/inception_v3_usb480
                q = usb_extra(m, speed) or q
            if not q:
                raise Missing(f"experiment 11 on the {port} port")
            rows.append([MODELS[m]["name"], port, ms(q, "preprocess_ms"), ms(q, "inference_ms"), f"{mean(q, 'images_per_s'):.1f}"])
    r.table("usb", "USB port", r"Per-image offline extraction with \fletpu on the same Raspberry Pi~5 and Edge TPU, attached to a USB~2.0 or a USB~3.0 port (mean $\pm$ standard deviation over five runs of 2,000 images).",
            ["Backbone", "Port", "Preprocessing (ms)", "Inference (ms)", "Throughput (img/s)"], rows)


def epochs(d, r):
    rows = []
    for m in BOTH:
        for n in (1, 5, 10):
            c, e = d.pair(model=m, epochs=n, kind="standard" if n == 10 else "epochs", exp="1" if n == 10 else "8")
            rows.append([MODELS[m]["name"], str(n), ms(c, "train_ms_per_round", 1), x(mean(c, "e2e_s") / mean(e, "e2e_s")), x(mean(c, "e2e_J") / mean(e, "e2e_J"))])
    r.table("epochs", "Local epochs", r"Head-training time per round of \flcpu on the Raspberry Pi~5 for different numbers of local epochs, and the measured speedup and energy reduction of \fletpu after 40 rounds ($L=0$).",
            ["Backbone", "Local epochs", "Head training (ms/round)", "Speedup", "Energy reduction"], rows)


def compose(base, other):
    """Runs of an approach that was not run with this head: its own offline phase (experiment 1, same repeat) plus the
    online phase measured with the other approach. Both runs had the Edge TPU connected. If the idle draw has been removed
    from FL-CPU (base), it is also removed from the borrowed online phase; FL-ETPU (base) keeps it, as measured."""
    out, offline = [], {z["run"]: z for z in base}
    for z in other:
        b = offline.get(z["run"])
        if b:
            on_s = z["e2e_s"] - z["offline_s"]
            on_J = z["e2e_J"] - z["offline_J"] + z.get("idle_W", 0) * on_s - (b.get("idle_W", 0) if b["approach"] == C else 0) * on_s
            out.append(dict(b, layers=z["layers"], e2e_s=b["offline_s"] + on_s, e2e_J=b["offline_J"] + on_J))
    return out


def head_depth(d, r):
    import matplotlib.pyplot as plt
    rows, gain_rows, gains, absent = [], [], {m: [] for m in BOTH}, []
    for m in BOTH:
        for L in (0, 1, 3, 6, 9, 12):
            q = {}
            for a in APPROACHES:
                try:
                    q[a] = d.get(a, model=m, layers=L)
                except Missing:
                    pass
            if not q:
                if L == 0:
                    raise Missing("experiment 1")
                if L > 0:
                    absent.append(f"{MODELS[m]['name']} L={L}")
                continue
            for a in q:
                share = lambda u: f"{100 * (1 - mean(q[a], f'offline_{u}') / mean(q[a], f'e2e_{u}')):.0f}"
                rows.append([MODELS[m]["name"], str(L), f"{4e-6 * head_parameters(MODELS[m]['dim'], L):.2f}", a, ms(q[a], "train_s", 1), ms(q[a], "comm_s", 1), share("s"),
                             ms(q[a], "train_J", 0), ms(q[a], "comm_J", 0), share("J")])
            missing = [a for a in APPROACHES if a not in q]
            for a in missing:
                q[a] = compose(d.get(a, model=m, exp="1"), q[C if a == E else E])
            runs = {z["run"] for z in q[C]} & {z["run"] for z in q[E]}
            c, e = ([z for z in q[a] if z["run"] in runs] for a in APPROACHES)
            if not runs:
                raise Missing(f"matching repeats for {MODELS[m]['name']}, L={L}")
            s, j = (mean(c, f"e2e_{u}") / mean(e, f"e2e_{u}") for u in "sJ")
            gains[m].append((L, s, j, not missing))
            gain_rows.append([MODELS[m]["name"], str(L), x(s), x(j), f"{missing[0]} calculated" if missing else "both measured", str(len(runs))])
    if all(len(v) < 2 for v in gains.values()):
        raise Missing("experiments 3 and 4")
    if absent:
        r.missing.append("head_depth: experiments 3, 4 and 6 for " + ", ".join(absent))
    r.table("online", "Cost of the online phase", r"Measured cost of the online phase on the Raspberry Pi~5 over 40 rounds (mean $\pm$ standard deviation over five runs). Each round exchanges twice the head size. ``Share'' is the online share of the end-to-end cost.",
            ["Backbone", "L", "Head (MB)", "Approach", "Training (s)", "Comm. (s)", "Share (%)", "Training (J)", "Comm. (J)", "Share (%) "], rows)
    r.table("depth_gains", "Gains by head depth", r"Speedup and energy reduction of \fletpu over \flcpu on the Raspberry Pi~5 for different numbers of hidden layers $L$. ``Calculated'' combines the measured offline phase of that approach with the online phase measured with the other approach.",
            ["Backbone", "L", "Speedup", "Energy reduction", "Basis", "Runs"], gain_rows)
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.9))
    for ax, k, title in zip(axes, (1, 2), ("Speedup", "Energy reduction")):
        ends = []
        for m in BOTH:
            g = gains[m]
            ax.plot([v[0] for v in g], [v[k] for v in g], color=COLOR[m], marker=MARK[m], ms=5, lw=1.5, ls="-" if m == "mobilenet" else "--", label=MODELS[m]["name"])
            hollow = [v for v in g if not v[3]]
            if hollow:
                ax.plot([v[0] for v in hollow], [v[k] for v in hollow], color=COLOR[m], marker=MARK[m], mfc="white", ms=5, ls="none")
            ends.append((g[-1][k], x(g[-1][k])))
            ax.annotate(x(g[0][k]), (0, g[0][k]), xytext=(-7, 0), textcoords="offset points", fontsize=8, color=INK, ha="right", va="center")
        if any(not v[3] for m in BOTH for v in gains[m]):
            ax.plot([], [], color="#888888", marker="o", mfc="white", ms=5, ls="none", label="one approach calculated")
        style(ax, title, "Number of hidden layers $L$")
        ax.set_xticks(sorted({0, 3, 6, 9, 12} | {v[0] for m in BOTH for v in gains[m]}))
        ax.set_xlim(-3, 15)
        end_labels(ax, max(v[0] for m in BOTH for v in gains[m]) + .5, ends)
    save(r, fig, axes[0], "head_depth_gains", 3, "Figure: gains by head depth")


def accuracy(d, r):
    import matplotlib.pyplot as plt
    rows, curves = [], {}
    for L in (0, 1):
        for m in BOTH:
            c, e = d.pair(model=m, layers=L, kind="accuracy", exp="10")
            fin = [np.array([100 * z["test_acc"][-1] for z in q]) for q in (c, e)]
            curves[m, L] = [100 * np.array([z["test_acc"] for z in q]) for q in (c, e)]
            diff = fin[1] - fin[0]
            n, avg, sd = len(diff), diff.mean(), diff.std(ddof=1) if len(diff) > 1 else float("nan")
            if n != 5:
                raise Missing(f"all five seeds of experiment 10 ({n} found)")
            se = sd / math.sqrt(n)
            p2 = 0.0 if se == 0 else 1 - t_cdf4((2 - abs(avg)) / se)
            rows.append([MODELS[m]["name"], str(L)] + [f"{v.mean():.2f} ± {v.std(ddof=1):.2f}" for v in fin]
                        + [f"{avg:+.2f}", f"[{avg - 2.776 * se:+.2f}, {avg + 2.776 * se:+.2f}]", f"{p2:.4f}" if p2 >= 0.0001 else "<0.0001"])
    for L, label, title in ((0, "acc", "Model quality"), (1, "acc_l1", "Model quality with one hidden layer")):
        r.table(label, title, r"Final test accuracy of the global model after 40 rounds " + ("with the linear head" if L == 0 else "with one hidden layer of 512 neurons")
                + r" (mean $\pm$ standard deviation over five seeds), paired difference \fletpu minus \flcpu with 95\% CI, and $p$-value of the equivalence test (two one-sided $t$-tests) with a margin of $\pm2$~pp.",
                ["Backbone", "FL-CPU (%)", "FL-ETPU (%)", "Difference (pp)", "95% CI (pp)", "Equivalence p"], [[z[0]] + z[2:] for z in rows if z[1] == str(L)])
    for L, name, title in ((0, "accuracy_convergence", "Figure: accuracy after each round"),
                           (1, "accuracy_convergence_l1", "Figure: accuracy with one hidden layer")):
        fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.9))
        for ax, m in zip(axes, BOTH):
            for k, (a, col, mk, ls) in enumerate(((C, "#b5423f", "s", "--"), (E, "#3a76be", "o", "-"))):
                v = curves[m, L][k]
                t = np.arange(1, v.shape[1] + 1)
                ax.fill_between(t, v.mean(0) - v.std(0, ddof=1), v.mean(0) + v.std(0, ddof=1), color=col, alpha=.15, lw=0)
                ax.plot(t, v.mean(0), color=col, marker=mk, markevery=5, ms=4, lw=1.5, ls=ls, label=f"{a} (mean)")
            ax.fill_between([], [], [], color="#999999", alpha=.35, lw=0, label="±1 std over 5 seeds")
            style(ax, MODELS[m]["name"], "FL round", ratio=False)
            ax.set_xticks([1, 10, 20, 30, 40])
        axes[0].set_ylabel("Test accuracy (%)")
        save(r, fig, axes[0], name, 3, title)


def load_runs():
    """All finished runs, from the raw logs if they are here, otherwise from runs.json."""
    file, rows = os.path.join(OUT_DIR, "runs.json"), results()
    if not rows and os.path.exists(file):
        with open(file) as fp:
            return json.load(fp)
    with open(file, "w") as fp:
        fp.write("[\n" + ",\n".join(json.dumps(z) for z in rows) + "\n]\n")
    return rows


def compare_features():
    """CPU against Edge TPU features of the same images."""
    sys.path.insert(0, FL_DIR)
    from softmax_regression import create_classification_head
    rows = []
    for m in BOTH:
        z = []
        for a in APPROACHES:
            p = os.path.join(OUT_DIR, feature_file(m, a))
            if not os.path.exists(p):
                return None
            z.append(np.load(p))
        c, e, y = z[0]["embeddings"].astype(np.float32), z[1]["embeddings"].astype(np.float32), z[0]["labels"]
        assert (y == z[1]["labels"]).all()
        cos = (c * e).sum(1) / (np.linalg.norm(c, axis=1) * np.linalg.norm(e, axis=1))
        v = np.unique(c)
        step = np.diff(v)[np.diff(v) > 1e-6].min()             # one step of the 8-bit output
        k = np.rint(np.abs(c - e) / step)
        tr = np.random.default_rng(42).permutation(len(y))[:2000]
        head = create_classification_head(c.shape[1], 10, seed=42)
        head.train_with_sgd({"data_train": c[tr], "labels_train": y[tr], "data_val": c[:0], "labels_val": y[:0]}, 4000, 1e-2, batch_size=200, print_every=0, seed=42)
        rows.append([MODELS[m]["name"], f"{cos.mean():.4f}", f"{cos.min():.4f}", f"{100 * (k == 0).mean():.0f}%", f"{100 * (k <= 1).mean():.0f}%", f"{100 * (head.predict(c).argmax(1) == head.predict(e).argmax(1)).mean():.1f}%"])
    return rows


def features(d, r):
    file, rows = os.path.join(OUT_DIR, "features.json"), compare_features()
    if rows:
        with open(file, "w") as fp:
            json.dump(rows, fp, indent=1)
    elif os.path.exists(file):
        with open(file) as fp:
            rows = json.load(fp)
    else:
        raise Missing("experiment 10 (features)")
    r.table("features", "CPU and Edge TPU features", r"Features of the CPU and the Edge TPU for the same 2,500 images: cosine similarity per image, 8-bit values that are identical or at most one step apart, and images for which one linear head, trained on the CPU features, predicts the same class from both.",
            ["Backbone", "Mean cosine", "Lowest cosine", "Identical values", "Within one step", "Same prediction"], rows)


def gap(d, r):
    q = {(b, m, a): d.get(a, board=b, model=m, exp="1" if b == "pi5" else "2") for b in BOARDS for m in BOTH for a in APPROACHES}
    rows = [[a, b] + [x(mean(q["pi3b", m, a], k) / mean(q["pi5", m, b], k)) for m in BOTH for k in ("e2e_s", "e2e_J")] for a, b in ((C, C), (E, C), (E, E))]
    r.table("gap", "Gap between the boards", r"Gap between the Raspberry Pi~3B and the Raspberry Pi~5: end-to-end time and energy of the Raspberry Pi~3B relative to the Raspberry Pi~5 (computed from Table~\ref{tab:overall}). Values above $1\times$ mean that the Raspberry Pi~3B takes longer or consumes more.",
            ["Pi 3B", "Pi 5", "MobileNetV1, time", "MobileNetV1, energy", "InceptionV3, time", "InceptionV3, energy"], rows)


def wait_power(d, approach):
    q = d.get(approach, kind="delayed", exp="5")
    return sum(z["wait_J"] for z in q) / sum(z["wait_s"] for z in q)


def federation(d, r):
    rows, lines = [], []
    slow = d.get(C, board="pi3b", exp="2")
    for a in APPROACHES:
        q = d.get(a, kind="delayed", exp="5")
        for z in q:
            z["active_s"] = z["offline_s"] + z["train_s"]
        rows.append([a, ms(q, "e2e_s", 1), ms(q, "active_s", 1), ms(q, "comm_s", 1), ms(q, "wait_s", 1), ms(q, "e2e_J", 0)])
        own = d.get(a, exp="1")
        pred = max(mean(slow, "offline_s"), mean(own, "offline_s")) + 10 * max(online(slow, "s"), online(own, "s"))
        lines.append(f"{a}: the cost model predicts {pred:.1f} s, {100 * (pred / mean(q, 'e2e_s') - 1):+.1f}% against the measurement")
    lines.append(f"Power of the Pi 5 while waiting: {wait_power(d, C):.2f} W (FL-CPU), {wait_power(d, E):.2f} W (FL-ETPU)")
    r.table("fed", "Federation with a slower client", r"Federation of the Raspberry Pi~5 with a peer delayed to match a Raspberry Pi~3B running \flcpu (MobileNetV1, $L=0$, 10 rounds; mean $\pm$ standard deviation over five runs). Active processing covers the offline phase and head training.",
            ["Pi 5 runs", "Federation time (s)", "Active (s)", "Sending (s)", "Waiting (s)", "Energy of the Pi 5 (J)"], rows)
    r.text("For the text", lines)


def combo_model(d):
    """Cost model of a Pi 3B + Pi 5 federation: fed(choice, R) -> federation time and the energy of each board."""
    q = {b: {a: d.get(a, board=b, exp="1" if b == "pi5" else "2") for a in APPROACHES} for b in BOARDS}
    idle3 = d.idle("pi3b")
    if not idle3[2]:
        raise Missing("experiment 12")
    wait = {"pi5": {a: wait_power(d, a) for a in APPROACHES}, "pi3b": {C: idle3[1] - idle3[0], E: idle3[1]}}
    on = {b: {a: {u: online(q[b][C], u, with_idle=a == E) for u in "sJ"} for a in APPROACHES} for b in BOARDS}

    def fed(choice, R):
        off = {b: mean(q[b][choice[b]], "offline_s") for b in BOARDS}
        T = max(off.values()) + R * max(on[b][C]["s"] for b in BOARDS)
        return T, {b: mean(q[b][choice[b]], "offline_J") + R * on[b][choice[b]]["J"] + wait[b][choice[b]] * (T - off[b] - R * on[b][C]["s"]) for b in BOARDS}
    return fed, wait


def combos(d, r):
    fed, wait = combo_model(d)
    rows = []
    for a in APPROACHES:
        for b in APPROACHES:
            T, en = fed({"pi3b": a, "pi5": b}, 40)
            rows.append([a, b, f"{T:.0f}", f"{en['pi3b']:.0f}", f"{en['pi5']:.0f}"])
    r.table("combos", "Where to deploy the accelerator", r"Federation time and client energy predicted by the cost model for a federation of a Raspberry Pi~3B and a Raspberry Pi~5 (MobileNetV1, $L=0$, 40 rounds).",
            ["Pi 3B", "Pi 5", "Federation time (s)", "Energy Pi 3B (J)", "Energy Pi 5 (J)"], rows)
    base = {"pi3b": C, "pi5": C}
    r.text("Accelerating only the slowest client", [
        f"{R} rounds: federation {fed(base, R)[0]:.0f} s → {fed(dict(base, pi3b=E), R)[0]:.0f} s ({x(fed(base, R)[0] / fed(dict(base, pi3b=E), R)[0])})" for R in (10, 40, 200, 1000)]
        + [f"Waiting power: Pi 5 {wait['pi5'][C]:.2f} / {wait['pi5'][E]:.2f} W (FL-CPU / FL-ETPU, experiment 5), Pi 3B {wait['pi3b'][C]:.2f} / {wait['pi3b'][E]:.2f} W (idle power without / with the Edge TPU)"])


def long_rounds(d, r):
    """Experiment 13: 200 rounds on the Pi 5, against the cost model with the parameters of the 40-round runs."""
    rows, lines = [], []
    for m in BOTH:
        c, e = d.pair(model=m, kind="rounds", exp="13")
        c1, e1 = d.pair(model=m, exp="1")
        cells = [MODELS[m]["name"], str(len(c))]
        for u in "sJ":
            got, want = mean(c, f"e2e_{u}") / mean(e, f"e2e_{u}"), model_gain(c1, e1, 200, u)
            cells += [x(want), x(got)]
            lines.append(f"{MODELS[m]['name']}, {'speedup' if u == 's' else 'energy reduction'} after 200 rounds: model {x(want)}, measured {x(got)} ({100 * (want / got - 1):+.1f}%)")
        rows.append(cells)
    r.table("long_rounds", "200 rounds on the Raspberry Pi 5", r"Gains of \fletpu after 200 rounds on the Raspberry Pi~5 ($L=0$; five runs): predicted by the cost model from the 40-round runs, and measured.",
            ["Backbone", "Pairs", "Speedup, predicted", "Speedup, measured", "Energy reduction, predicted", "Energy reduction, measured"], rows)
    r.text("200 rounds", lines)


def noniid(d, r):
    p, sim = os.path.join(OUT_DIR, "noniid.json"), {}
    if os.path.exists(p):
        with open(p) as fp:
            sim = json.load(fp)
    new = bool(sim.get("models"))
    if not new:
        sim["models"] = {m: {k: {"rounds": v} for k, v in ROUNDS_IN_PAPER[m].items()} for m in BOTH}
    rows = []
    for m in BOTH:
        q = {b: d.pair(board=b, model=m, exp="1" if b == "pi5" else "2") for b in BOARDS}
        for name, v in sim["models"][m].items():
            R = v["rounds"]
            rows.append([MODELS[m]["name"], name.replace("alpha", "α"), str(R) if R else ">400"] + ([x(model_gain(*q[b], R, u)) for u in "sJ" for b in ("pi3b", "pi5")] if R else ["–"] * 4))
    r.table("noniid", "Non-IID data", r"Simulated number of rounds to reach the target accuracy (five seeds, up to 400 rounds), and the resulting speedup and energy reduction of \fletpu over \flcpu derived from the cost model ($L=0$).",
            ["Backbone", "Data", "Rounds", "Speedup, Pi 3B", "Speedup, Pi 5", "Energy, Pi 3B", "Energy, Pi 5"], rows,
            "" if new else "round counts from the simulation in the paper; gains from the measurements")
    if new and sim.get("replay"):
        r.text("For the text", [f"The simulation follows the measured accuracy of {MODELS[m]['name']} within {v['mean_abs_diff_pp']:.2f} pp per round on average ({v['runs']} runs)"
                                for m, v in sim["replay"].items()])


def dataset_size(d, r):
    rows = []
    for b in ("pi5", "pi3b"):
        for m in BOTH:
            c, e = d.pair(board=b, model=m, exp="1" if b == "pi5" else "2")
            row = [SHORT[b], MODELS[m]["name"]]
            for n in (500, 2000, 8000):
                def cost(q):       # loading and communication do not grow with the number of images
                    return mean(q, "offline_s") - mean(q, "extract_s") + n / 2000 * mean(q, "extract_s") + n / 2000 * mean(c, "train_s") + mean(c, "comm_s")
                got = "–"
                if b == "pi5":
                    p, z = (c, e) if n == 2000 else d.pair(model=m, kind="size", n=n, exp="9")
                    got = x(mean(p, "e2e_s") / mean(z, "e2e_s"))
                elif n == 2000:
                    got = x(mean(c, "e2e_s") / mean(e, "e2e_s"))
                row += [got, x(cost(c) / cost(e))]
            rows.append(row)
    r.table("size", "Dataset size", r"Speedup of \fletpu over \flcpu for different numbers of local training images ($L=0$, 40 rounds): measured, and predicted by the cost model from the measurement with 2,000 images.",
            ["Board", "Backbone", "500, measured", "500, predicted", "2,000, measured", "2,000, predicted", "8,000, measured", "8,000, predicted"], rows)


def one_layer(d, r):
    rows = []
    for m in BOTH:
        c, e = d.pair(model=m, layers=1, exp="6")
        zero = d.get(C, model=m, exp="1")
        rows.append([MODELS[m]["name"], f"{head_parameters(MODELS[m]['dim'], 1) / head_parameters(MODELS[m]['dim'], 0):.0f}×", ms(c, "train_ms_per_round", 0),
                     f"{mean(c, 'train_s') / mean(zero, 'train_s'):.0f}×", x(mean(c, "e2e_s") / mean(e, "e2e_s")), x(mean(c, "e2e_J") / mean(e, "e2e_J"))])
    r.table("one_layer", "One hidden layer", r"Head with one hidden layer of 512 neurons on the Raspberry Pi~5, compared with the linear head (measured, 40 rounds).",
            ["Backbone", "Head size", "Head training (ms/round)", "Training time", "Speedup", "Energy reduction"], rows)


def idle(d, r):
    rows = []
    for b in ("pi3b", "pi5"):
        q = {s: [z for z in d.rows if z["kind"] == "idle" and z["board"] == b and z["edge_tpu"] == s] for s in (True, False)}
        if not (q[True] and q[False]):
            raise Missing(f"experiment 12 on the {SHORT[b]}, with and without the Edge TPU")
        rows.append([SHORT[b], ms(q[False], "power_W"), ms(q[True], "power_W"), f"{mean(q[True], 'power_W') - mean(q[False], 'power_W'):.2f}"])
    r.table("idle", "Idle power", r"Idle power of the boards without and with the connected Edge TPU (mean $\pm$ standard deviation over five one-minute measurements).",
            ["Board", "Without Edge TPU (W)", "With Edge TPU (W)", "Difference (W)"], rows)


def unplugged(d, r):
    rows = []
    for m in BOTH:
        p, q = d.get(C, model=m, exp="1"), d.get(C, model=m, kind="unplugged", exp="7")
        e = d.get(E, model=m, exp="1")
        raw = [z.get("e2e_J_with_idle", z["e2e_J"]) for z in p]
        rows.append([MODELS[m]["name"], f"{st.mean(raw):,.2f} ± {st.stdev(raw):,.2f}", ms(p, "e2e_J"), ms(q, "e2e_J"), f"{p[0].get('idle_W_subtracted', 0):.2f}",
                     x(st.mean(raw) / mean(e, "e2e_J")), x(mean(q, "e2e_J") / mean(e, "e2e_J"))])
    r.table("unplugged", "FL-CPU with the Edge TPU removed", r"End-to-end energy of \flcpu on the Raspberry Pi~5: measured with the Edge TPU connected, the same runs with its idle draw subtracted, and measured with the Edge TPU removed; and the energy reduction of \fletpu with the Edge TPU connected and removed.",
            ["Backbone", "Connected (J)", "Idle draw subtracted (J)", "Removed (J)", "Idle draw (W)", "Energy reduction, connected", "Energy reduction, removed"], rows)


# ---------------------------------------------------------------- figure style

COLOR = {"mobilenet": "#3a76be", "inception_v3": "#9a4f90"}
MARK = {"mobilenet": "o", "inception_v3": "s"}
INK = "#333333"


def style(ax, title, xlabel, ratio=True):
    ax.set_title(title, fontsize=10)
    ax.set_xlabel(xlabel, fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9)
    if ratio:
        ax.axhline(1, color="#888888", lw=.8, ls=":")
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}×")


def end_labels(ax, at, ends):
    """Value labels beside the line ends, moved apart where they would overlap."""
    lo, hi = ax.get_ylim()
    need, prev = 0.075 * (hi - lo), None
    for v, text in sorted(ends):
        y = v if prev is None else max(v, prev + need)
        ax.text(at, y, text, fontsize=8, color=INK, va="center")
        prev = y


def save(r, fig, ax, name, cols, title):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=cols, frameon=False, fontsize=8.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92 if len(fig.axes) == 2 else 0.95))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(r.folder, "figures", f"{name}.{ext}"), dpi=200)
    r.md += [f"## {title}", "", f"![{title}](figures/{name}.png)", ""]


# ---------------------------------------------------------------- main

def quality(d, r):
    """Runs that should not go into the paper as they are."""
    groups = {}
    for z in d.rows:
        if "e2e_s" in z:
            groups.setdefault((z["kind"], z["board"], z["model"], z["layers"], z["local_epochs"], z["n_train"], z["approach"]), []).append(z)
    bad = []
    for k, q in sorted(groups.items(), key=str):
        name = f"{k[0]}, {SHORT[k[1]]}, {MODELS[k[2]]['name']}, L={k[3]}, {k[4]} epochs, {k[5]} images, {k[6]}"
        if len(q) != 5:
            bad.append(f"{name}: {len(q)} of 5 runs")
        if sum(z["low_voltage_events"] for z in q):
            bad.append(f"{name}: low voltage reported in {sum(z['low_voltage_events'] > 0 for z in q)} run(s)")
        hot = st.mean(max(z["share_freq_capped"] or 0, z["share_throttled"] or 0, z["share_soft_limit"] or 0) for z in q)
        if hot > 0.02:
            bad.append(f"{name}: CPU slowed down by heat or voltage in {100 * hot:.0f}% of the samples (max {max(z['temp_max_C'] for z in q):.0f} C); report it")
    wifi = [z[k] for z in d.rows for k in ("wifi_up_Mbps", "wifi_down_Mbps") if z.get(k)]
    if wifi:
        r.text("Wi-Fi", [f"Throughput before the runs: {st.mean(wifi):.0f} Mbit/s on average, {min(wifi):.0f}–{max(wifi):.0f}"])
    for b in BOARDS:
        if any(z["board"] == b for z in d.rows) and not d.idle(b)[2]:
            bad.append(f"{SHORT[b]}: idle power not measured yet (experiment 12)")
    return bad


def main():
    p = argparse.ArgumentParser(description="Write every result table and figure of the paper.")
    p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"], "pdf.fonttype": 42})
    os.makedirs(OUT_DIR, exist_ok=True)
    d = Data(load_runs())
    r = Report(os.path.join(OUT_DIR, "paper"))
    r.text("Idle draw subtracted from FL-CPU", [f"{SHORT[b]}, {MODELS[m]['name']}: {w:.2f} W" for (b, m), w in sorted(d.extra.items())] or ["none"])
    for part in (overall, parameters, rounds, usb, epochs, head_depth, accuracy, gap, federation, combos, long_rounds, noniid, idle, unplugged, dataset_size, one_layer, features):
        try:
            part(d, r)
        except Missing as m:
            r.missing.append(f"{part.__name__}: needs {m}")
    import paper_rows                   # the rows of every table in the paper's layout, and the numbers quoted in its text
    paper_rows.Rows(d, sys.modules[__name__]).write(r.folder)
    bad = quality(d, r)
    top = ["# Tables and figures", "", "Written by `benchmarks/make_paper_outputs.py`. Do not edit; run the script again instead.", ""]
    top += (["**Still missing**", ""] + [f"- {m}" for m in r.missing] + [""]) if r.missing else []
    top += (["**Check before using the numbers**", ""] + [f"- {m}" for m in bad] + [""]) if bad else []
    with open(os.path.join(r.folder, "report.md"), "w", encoding="utf-8", newline="\n") as fp:
        fp.write("\n".join(top + r.md))
    print(f"Wrote {os.path.join(r.folder, 'report.md')}")
    for m in r.missing:
        print("  missing -", m)
    for m in bad:
        print("  check   -", m)


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
