#!/usr/bin/env python3
"""Rows of every result table in the paper, in the paper's own layout.

Called by make_paper_outputs.py, which writes them to results/paper/rows/<label>.tex: everything between the first
\\midrule and the \\bottomrule of the table with that \\label. A value that still needs an experiment is written as
\\pend{E#}. sync_paper.py copies the rows into the paper, or with --check, lists where the paper differs.

Values that the paper quotes in its text are written to results/paper/numbers.json; sync_paper.py --check also
reports which of them it cannot find in the paper.
"""
import json
import math
import os
import statistics as st

from run_experiments import APPROACHES, BOTH, MODELS, head_parameters

C, E = APPROACHES
TEXNAME = {"pi3b": "Pi~3B", "pi5": "Pi~5"}
EXP = {"pi3b": "2", "pi5": "1"}


def P(tag):
    return f"\\pend{{{tag}}}"


def pm(q, k, d=2, f=1.0):
    v = [f * z[k] for z in q]
    return f"{st.mean(v):,.{d}f} $\\pm$ {st.stdev(v) if len(v) > 1 else 0:,.{d}f}"


def mean(q, k):
    return st.mean(z[k] for z in q)


def xx(v, bold=False):
    s = f"{v:.2f}$\\times$"
    return f"\\textbf{{{s}}}" if bold else s


def pct(v):
    return f"${v:+.1f}$\\%"


def p_bound(p):
    """Smallest one-digit bound b with p < b (e.g., 0.00223 -> 0.003), for statements of the form p < b."""
    d = max(1, -math.floor(math.log10(p))) if p > 0 else 3
    b = math.ceil(p * 10 ** d) / 10 ** d
    if b <= p:
        b += 10 ** -d
    return f"{b:.{d}f}"


def row(cells):
    return " & ".join(cells) + " \\\\"


class Rows:
    def __init__(self, d, model):
        self.d, self.M = d, model          # model = the make_paper_outputs module (for Missing, online, compose, wait_power)
        self.tables, self.numbers = {}, []

    # ------------------------------------------------------------------ helpers
    def get(self, a, **kw):
        try:
            return self.d.get(a, **kw)
        except self.M.Missing:
            return None

    def pair(self, **kw):
        c, e = self.get(C, **kw), self.get(E, **kw)
        if c and e:                         # pair the repeats only once both approaches are complete
            runs = {z["run"] for z in c} & {z["run"] for z in e}
            if len(runs) >= 5:
                return [z for z in c if z["run"] in runs], [z for z in e if z["run"] in runs]
        return c, e

    def full(self, q, n=5):
        return q is not None and len(q) >= n

    def number(self, key, value, where):
        self.numbers.append({"key": key, "value": value, "where": where})

    def predict(self, c, e, rounds=40, n_factor=1.0, e_factor=1.0):
        """Cost model with the measured parameters: loading the backbone and communication stay, extraction scales with
        the number of images, head training with images and epochs. FL-ETPU adds the idle draw of its Edge TPU online."""
        R = c[0]["rounds"]
        out = []
        for u in "sJ":
            on = n_factor * e_factor * mean(c, f"train_{u}") / R + (mean(c, f"comm_{u}") + mean(c, f"wait_{u}")) / R
            t_on = n_factor * e_factor * mean(c, "train_s") / R + (mean(c, "comm_s") + mean(c, "wait_s")) / R
            cost = {}
            for a, q in ((C, c), (E, e)):
                load = mean(q, f"load_{u}")
                cost[a] = load + n_factor * (mean(q, f"offline_{u}") - load) + rounds * on
            if u == "J":
                cost[E] += c[0].get("idle_W", 0) * rounds * t_on
            out.append(cost[C] / cost[E])
        return out

    # ------------------------------------------------------------------ tables
    def overall(self):
        lines = []
        for b in ("pi3b", "pi5"):
            for i, m in enumerate(BOTH):
                c, e = self.pair(board=b, model=m, exp=EXP[b])
                lb = f"\\multirow{{4}}{{*}}{{{TEXNAME[b]}}}" if i == 0 else ""
                lm = f"\\multirow{{2}}{{*}}{{{MODELS[m]['name']}}}"
                cell = lambda q, k: pm(q, k) if self.full(q) else P("E" + EXP[b])
                lines.append(row([lb, lm, "\\flcpu", cell(c, "e2e_s"), cell(c, "e2e_J"), "--", "--"]))
                if self.full(c) and self.full(e):
                    s, j = mean(c, "e2e_s") / mean(e, "e2e_s"), mean(c, "e2e_J") / mean(e, "e2e_J")
                    g = [xx(s, True), xx(j, True)]
                    self.number(f"speedup {b} {m}", f"{s:.2f}", "Section 6.1, abstract, conclusions")
                    self.number(f"energy reduction {b} {m}", f"{j:.2f}", "Section 6.1, abstract, conclusions")
                else:
                    g = [P("E" + EXP[b])] * 2
                lines.append(row(["", "", "\\fletpu", cell(e, "e2e_s"), cell(e, "e2e_J")] + g))
            if b == "pi3b":
                lines.append("\\midrule")
        self.tables["tab:overall"] = lines

    def validation(self):
        """Table 3: FL-ETPU measured against its estimate from its offline phase and the online phase of FL-CPU (L = 0).
        The same check for every head depth measured with both approaches is quoted in Section 6.3."""
        estimate = lambda c, e, u: mean(e, f"offline_{u}") + c[0]["rounds"] * self.M.online(c, u, with_idle=u == "J")
        lines, self.dev = [], {}
        for b in ("pi3b", "pi5"):
            for i, m in enumerate(BOTH):
                c, e = self.pair(board=b, model=m, exp=EXP[b])
                lead = [f"\\multirow{{2}}{{*}}{{{TEXNAME[b]}}}" if i == 0 else "", MODELS[m]["name"]]
                cells = []
                if self.full(c) and self.full(e):
                    for u in "sJ":
                        est, meas = estimate(c, e, u), mean(e, f"e2e_{u}")
                        cells += [pm(e, f"e2e_{u}", 1), f"{est:,.1f}", pct(100 * (est / meas - 1))]
                        dev = self.dev.setdefault(b, {"s": 0, "J": 0})
                        dev[u] = max(dev[u], abs(round(100 * (est / meas - 1), 1)))
                else:
                    cells = [P("E" + EXP[b])] * 6
                lines.append(row(lead + cells))
            if b == "pi3b":
                lines.append("\\midrule")
        self.tables["tab:validation"] = lines
        # Deeper heads on the Pi 5, at every depth where both approaches are measured
        worst, depths = {"s": 0, "J": 0}, []
        for L in (1, 3, 6, 9, 12):
            q = {m: self.pair(model=m, layers=L) for m in BOTH}
            if not all(self.full(c) and self.full(e) for c, e in q.values()):
                continue
            depths.append(L)
            for c, e in q.values():
                for u in "sJ":
                    worst[u] = max(worst[u], abs(round(100 * (estimate(c, e, u) / mean(e, f"e2e_{u}") - 1), 1)))
        if depths:
            where = "at every head depth" if depths == [1, 3, 6, 9, 12] else "at " + " and ".join(f"$L = {L}$" for L in depths)
            self.number("cost model at deeper heads, pi5", f"{worst['s']:.1f}\\% in time and {worst['J']:.1f}\\% in energy {where}", "Section 6.3")

    def model_params(self):
        cols = []
        for b in ("pi3b", "pi5"):
            for m in BOTH:
                c, e = self.pair(board=b, model=m, exp=EXP[b])
                cols.append((b, m, c if self.full(c) else None, e if self.full(e) else None))
        tag = lambda b: P("E" + EXP[b])

        def both(f, fmt):
            out = []
            for b, m, c, e in cols:
                if c is None and e is None:
                    out.append(tag(b))
                else:
                    out.append(f"{fmt.format(f(c)) if c else tag(b)} / {fmt.format(f(e)) if e else tag(b)}")
            return out

        def cpu(f, fmt):
            return [fmt.format(f(c)) if c else tag(b) for b, m, c, e in cols]
        n = 2000
        lines = [
            row(["Loading time, $T_{\\mathrm{load}}$ (s)"] + both(lambda q: mean(q, "load_s"), "{:.2f}")),
            row(["Loading energy, $E_{\\mathrm{load}}$ (J)"] + both(lambda q: mean(q, "load_J"), "{:,.1f}")),
            row(["Extraction per image, $t_{\\mathrm{img}}$ (ms)"] + both(lambda q: 1e3 * (mean(q, "offline_s") - mean(q, "load_s")) / n, "{:.1f}")),
            row(["Offline phase, $T_{\\mathrm{off}}$ (s)"] + both(lambda q: mean(q, "offline_s"), "{:.1f}")),
            row(["Offline energy, $E_{\\mathrm{off}}$ (J)"] + both(lambda q: mean(q, "offline_J"), "{:,.0f}")),
            "\\midrule",
            row(["Head training, $N E_{\\mathrm{loc}}\\, t_{\\mathrm{train}}(0)$ (ms)"] + cpu(lambda q: 1e3 * mean(q, "train_s") / q[0]["rounds"], "{:.0f}")),
            row(["Head-training energy, $N E_{\\mathrm{loc}}\\, e_{\\mathrm{train}}(0)$ (J)"] + cpu(lambda q: mean(q, "train_J") / q[0]["rounds"], "{:.2f}")),
            # communication only, as defined in Section 5.4 (without waiting for the other client)
            row(["Communication, $t_{\\mathrm{comm}}(0)$ (ms)"] + cpu(lambda q: 1e3 * mean(q, "comm_s") / q[0]["rounds"], "{:.0f}")),
            row(["Online time, $t(0)$ (s)"] + cpu(lambda q: self.M.online(q, "s"), "{:.3f}")),
            row(["Online energy, $e(0)$ (J)"] + cpu(lambda q: self.M.online(q, "J"), "{:.2f}")),
            "\\midrule",
        ]
        idle = []
        for b, m, c, e in cols:
            w = self.d.extra.get((b, m))
            idle.append(f"{w:.2f}" if w is not None else P("E12" if b == "pi3b" else "E7"))
        lines.append(row(["Idle draw of the Edge TPU, $P_{\\mathrm{idle}}$ (W)"] + idle))
        wait = []
        for b, m, c, e in cols:
            if m != "mobilenet":
                wait.append("--")
            elif b == "pi3b":
                ok = self.d.idle("pi3b")
                wait.append(f"{ok[1] - ok[0]:.2f} / {ok[1]:.2f}" if ok[2] else P("E12"))
            else:
                try:
                    wait.append(f"{self.M.wait_power(self.d, C):.2f} / {self.M.wait_power(self.d, E):.2f}")
                except self.M.Missing:
                    wait.append(P("E5"))
        lines.append(row(["Waiting power, $P_{\\mathrm{wait}}$ (W)"] + wait))
        self.tables["tab:modelparams"] = lines

    def breakdown(self):
        lines = []
        for b in ("pi3b", "pi5"):
            for i, m in enumerate(BOTH):
                c, e = self.pair(board=b, model=m, exp=EXP[b])
                for k, (a, q) in enumerate(((C, c), (E, e))):
                    lb = f"\\multirow{{4}}{{*}}{{{TEXNAME[b]}}}" if i == 0 and k == 0 else ""
                    lm = f"\\multirow{{2}}{{*}}{{{MODELS[m]['name']}}}" if k == 0 else ""
                    v = [pm(q, "offline_s"), pm(q, "train_s"), pm(q, "comm_s")] if self.full(q) else [P("E" + EXP[b])] * 3
                    lines.append(row([lb, lm, "\\flcpu" if a == C else "\\fletpu"] + v))
            if b == "pi3b":
                lines.append("\\midrule")
        self.tables["tab:breakdown"] = lines

    def usb(self):
        lines = []
        for m in BOTH:
            for k, (speed, port) in enumerate(((480, "USB~2.0"), (5000, "USB~3.0"))):
                q = [z for z in self.d.rows if z["kind"] == "usb" and z["model"] == m and z.get("usb_Mbps") == speed]
                if len(q) < 5:          # fewer than five runs of experiment 11: the separate session of the same script
                    q = self.M.usb_extra(m, speed)
                lm = f"\\multirow{{2}}{{*}}{{{MODELS[m]['name']}}}" if k == 0 else ""
                lines.append(row([lm, port, pm(q, "preprocess_ms"), pm(q, "inference_ms"), f"{mean(q, 'images_per_s'):.1f}"]) if q else row([lm, port] + [P("E11")] * 3))
            if m == BOTH[0]:
                lines.append("\\midrule")
        self.tables["tab:usb"] = lines

    def epochs(self):
        lines, dev = [], []
        for m in BOTH:
            c, e = self.pair(model=m, exp="1")
            for k, ep in enumerate((1, 5, 10)):
                lm = f"\\multirow{{3}}{{*}}{{{MODELS[m]['name']}}}" if k == 0 else ""
                pc, pe = (c, e) if ep == 10 else self.pair(model=m, kind="epochs", epochs=ep, exp="8")
                s, j = self.predict(c, e, e_factor=ep / 10)
                if self.full(pc) and self.full(pe):
                    tr = pm(pc, "train_ms_per_round", 1)
                    ms = xx(mean(pc, "e2e_s") / mean(pe, "e2e_s"))
                    mj = xx(mean(pc, "e2e_J") / mean(pe, "e2e_J"))
                    dev += [abs(mean(pc, "e2e_s") / mean(pe, "e2e_s") / s - 1), abs(mean(pc, "e2e_J") / mean(pe, "e2e_J") / j - 1)]
                else:
                    tr = ms = mj = P("E8")
                lines.append(row([lm, str(ep), tr, xx(s), ms, xx(j), mj]))
                self.number(f"epochs {m} {ep} predicted speedup", f"{s:.2f}", "Section 6.2")
            if m == BOTH[0]:
                lines.append("\\midrule")
        self.tables["tab:epochs"] = lines
        if len(dev) == 12:
            self.number("epochs largest deviation from the cost model", f"{100 * max(dev):.1f}\\%", "Section 6.2")

    def size(self):
        lines, dev = [], []
        for m in BOTH:
            c, e = self.pair(model=m, exp="1")
            for k, n in enumerate((500, 2000, 8000)):
                lm = f"\\multirow{{3}}{{*}}{{{MODELS[m]['name']}}}" if k == 0 else ""
                pc, pe = (c, e) if n == 2000 else self.pair(model=m, kind="size", n=n, exp="9")
                s, j = self.predict(c, e, n_factor=n / 2000)
                ok = self.full(pc) and self.full(pe)
                ms = xx(mean(pc, "e2e_s") / mean(pe, "e2e_s")) if ok else P("E9")
                mj = xx(mean(pc, "e2e_J") / mean(pe, "e2e_J")) if ok else P("E9")
                if ok and n != 2000:
                    dev += [abs(mean(pc, "e2e_s") / mean(pe, "e2e_s") / s - 1), abs(mean(pc, "e2e_J") / mean(pe, "e2e_J") / j - 1)]
                lines.append(row([lm, f"{n:,}", xx(s), ms, xx(j), mj]))
                self.number(f"size {m} {n} predicted speedup", f"{s:.2f}", "Section 6.2")
            if m == BOTH[0]:
                lines.append("\\midrule")
        self.tables["tab:size"] = lines
        if len(dev) == 8:
            self.number("size largest deviation from the cost model", f"{100 * max(dev):.1f}\\%", "Section 6.2")

    def long_rounds(self):
        """Experiment 13: 200 rounds on the Pi 5, against the cost model with the parameters of the 40-round runs."""
        dev = []
        for m in BOTH:
            c, e = self.pair(model=m, kind="rounds", exp="13")
            c1, e1 = self.pair(model=m, exp="1")
            if not (self.full(c) and self.full(e) and self.full(c1) and self.full(e1)):
                return
            got = {u: mean(c, f"e2e_{u}") / mean(e, f"e2e_{u}") for u in "sJ"}
            dev += [abs(self.M.model_gain(c1, e1, 200, u) / got[u] - 1) for u in "sJ"]
            self.number(f"after 200 rounds measured pi5 {m}", f"{got['s']:.2f}", "Section 6.2")

    def online(self):
        lines = []
        for m in BOTH:
            base_c = self.get(C, model=m, exp="1")
            for k, L in enumerate((0, 1, 3, 6, 9, 12)):
                lm = f"\\multirow{{6}}{{*}}{{{MODELS[m]['name']}}}" if k == 0 else ""
                e = self.get(E, model=m, layers=L)
                c = self.get(C, model=m, layers=L)
                if not self.full(e) or not base_c:
                    lines.append(row([lm, str(L), f"{4e-6 * head_parameters(MODELS[m]['dim'], L):.2f}"] + [P("E3" if m == "mobilenet" else "E4")] * 6))
                    continue
                if not self.full(c):
                    c = self.M.compose(base_c, e)
                share = lambda q, u: 100 * (1 - mean(q, f"offline_{u}") / mean(q, f"e2e_{u}"))
                lines.append(row([lm, str(L), f"{4e-6 * head_parameters(MODELS[m]['dim'], L):.2f}", pm(e, "train_s", 1), pm(e, "comm_s", 1),
                                  f"{share(c, 's'):.0f}\\,/\\,{share(e, 's'):.0f}", pm(e, "train_J", 0), pm(e, "comm_J", 0),
                                  f"{share(c, 'J'):.0f}\\,/\\,{share(e, 'J'):.0f}"]))
            if m == BOTH[0]:
                lines.append("\\midrule")
        self.tables["tab:online"] = lines

    def accuracy(self):
        """Table of the linear head; the one-hidden-layer runs only give the accuracy change quoted in Section 6.3."""
        lines, means, p2 = [], {}, []
        for m in BOTH:
            for k, L in enumerate((0, 1)):
                fin = None
                c, e = self.pair(model=m, layers=L, kind="accuracy", exp="10")
                if self.full(c) and self.full(e):
                    fin = [[100 * z["test_acc"][-1] for z in sorted(q, key=lambda z: z["run"])] for q in (c, e)]
                if not fin:
                    if L == 0:
                        lines.append(row([MODELS[m]["name"]] + [P("E10")] * 5))
                    continue
                means[m, L] = [st.mean(v) for v in fin]
                if L:
                    continue
                diff = [b - a for a, b in zip(*fin)]
                avg, se = st.mean(diff), st.stdev(diff) / math.sqrt(len(diff))
                p = 1 - self.M.t_cdf4((2 - abs(avg)) / se) if se else 0.0
                p1 = 1 - self.M.t_cdf4((1 - abs(avg)) / se) if se else 0.0
                f = lambda v: f"{st.mean(v):.2f} $\\pm$ {st.stdev(v):.2f}"
                p2.append(p)
                lines.append(row([MODELS[m]["name"], f(fin[0]), f(fin[1]), f"${avg:+.2f}$", f"$[{avg - 2.776 * se:+.2f}, {avg + 2.776 * se:+.2f}]$",
                                  "$<0.001$" if p < 0.001 else f"{p:.3f}"]))
                self.p1 = max(getattr(self, "p1", 0), p1)
        self.tables["tab:acc"] = lines
        if len(p2) == 2:                # quoted as "p < bound": round up, never down
            self.number("equivalence with a margin of 2 pp, largest p (upper bound)", p_bound(max(p2)), "Section 6.4")
        d = [abs(means[m, 1][i] - means[m, 0][i]) for m in BOTH for i in (0, 1) if (m, 0) in means and (m, 1) in means]
        if len(d) == 4:
            self.number("one hidden layer, largest change of the mean accuracy (pp)", f"{max(d):.1f}", "Section 6.3 (about 1 percentage point)")

    def features(self):
        rows = self.M.compare_features()
        saved = os.path.join(self.M.OUT_DIR, "features.json")
        if not rows and os.path.exists(saved):      # without the feature files: the comparison saved by make_paper_outputs.py
            rows = json.load(open(saved))
        lines = []
        for z in rows or []:
            lines.append(row([z[0], z[1], f"{float(z[2]):.3f}", z[3].rstrip("%"), z[4].rstrip("%"), z[5].rstrip("%")]))
        if not rows:
            lines = [row([MODELS[m]["name"]] + [P("E10")] * 5) for m in BOTH]
        self.tables["tab:features"] = lines

    def gap(self):
        q = {}
        for b in ("pi3b", "pi5"):
            for m in BOTH:
                c, e = self.pair(board=b, model=m, exp=EXP[b])
                q[b, m] = (c, e) if self.full(c) and self.full(e) else None
        lines = []
        for a3, a5 in ((C, C), (E, C), (E, E)):
            cells = []
            for m in BOTH:
                for k in ("e2e_s", "e2e_J"):
                    if q["pi3b", m] and q["pi5", m]:
                        cells.append(xx(mean(q["pi3b", m][a3 == E], k) / mean(q["pi5", m][a5 == E], k)))
                    else:
                        cells.append(P("E2"))
            lines.append(row(["\\flcpu" if a3 == C else "\\fletpu", "\\flcpu" if a5 == C else "\\fletpu"] + cells))
        self.tables["tab:gap"] = lines

    def federation(self):
        lines = []
        for a in APPROACHES:
            q = self.get(a, kind="delayed", exp="5")
            if self.full(q):
                act = [{"x": z["offline_s"] + z["train_s"]} for z in q]
                lines.append(row(["\\flcpu" if a == C else "\\fletpu", pm(q, "e2e_s", 1), pm(act, "x", 1), pm(q, "comm_s", 1), pm(q, "wait_s", 1), pm(q, "e2e_J", 0)]))
            else:
                lines.append(row(["\\flcpu" if a == C else "\\fletpu"] + [P("E5")] * 5))
        self.tables["tab:fed"] = lines
        q = {a: self.get(a, kind="delayed", exp="5") for a in APPROACHES}
        slow, own = self.get(C, board="pi3b", exp="2"), self.get(C, board="pi5", exp="1")
        if all(self.full(q[a]) for a in APPROACHES) and self.full(slow) and self.full(own):
            S = "Section 6.5"
            for a in APPROACHES:
                self.number(f"federation time measured, Pi 5 {a}", f"{mean(q[a], 'e2e_s'):.1f}~s", S)
            act = {a: mean(q[a], "offline_s") + mean(q[a], "train_s") for a in APPROACHES}
            self.number("active processing saved on the Pi 5 in the federation", f"{act[C] - act[E]:.1f}~s", S)
            w = {a: self.M.wait_power(self.d, a) for a in APPROACHES}
            self.number("waiting power pi5", f"{w[C]:.2f}~W with \\flcpu and {w[E]:.2f}~W with \\fletpu", S)
            j = {a: mean(q[a], "e2e_J") for a in APPROACHES}
            self.number("energy change of the Pi 5 in the federation", f"{100 * abs(j[E] / j[C] - 1):.0f}\\% (from {j[C]:.0f}~J to {j[E]:.0f}~J)", S)
            pred = max(mean(slow, "offline_s"), mean(own, "offline_s")) + 10 * max(self.M.online(slow, "s"), self.M.online(own, "s"))
            dev = max(abs(pred / mean(q[a], "e2e_s") - 1) for a in APPROACHES)
            self.number("Eq. fed prediction of the federation time", f"{100 * dev:.1f}\\% ({pred:.1f}~s)", S)

    def combos(self):
        lines, pi5 = [], {}
        try:
            q = {b: {a: self.d.get(a, board=b, exp=EXP[b]) for a in APPROACHES} for b in ("pi3b", "pi5")}
            idle3 = self.d.idle("pi3b")
            if not idle3[2]:
                raise self.M.Missing("experiment 12")
            wait = {"pi3b": {C: idle3[1] - idle3[0], E: idle3[1]}}
            try:
                wait["pi5"] = {a: self.M.wait_power(self.d, a) for a in APPROACHES}
            except self.M.Missing:      # the Pi 5's waiting power comes from experiment 5
                wait["pi5"] = None
        except self.M.Missing:
            q = None
        for a3, a5 in ((C, C), (C, E), (E, C), (E, E)):
            lead = ["\\flcpu" if a3 == C else "\\fletpu", "\\flcpu" if a5 == C else "\\fletpu"]
            if q is None:
                lines.append(row(lead + [P("E2"), P("E2"), P("E2, E5")]))
                continue
            choice = {"pi3b": a3, "pi5": a5}
            on = {b: {a: {u: self.M.online(q[b][C], u, with_idle=a == E) for u in "sJ"} for a in APPROACHES} for b in q}
            off = {b: mean(q[b][choice[b]], "offline_s") for b in q}
            R = 40
            T = max(off.values()) + R * max(on[b][C]["s"] for b in q)
            en = {b: mean(q[b][choice[b]], "offline_J") + R * on[b][choice[b]]["J"] + wait[b][choice[b]] * (T - off[b] - R * on[b][C]["s"]) for b in q if wait[b]}
            lines.append(row(lead + [f"{T:.0f}", f"{en['pi3b']:,.0f}", f"{en['pi5']:,.0f}" if "pi5" in en else P("E5")]))
            if "pi5" in en:
                pi5[a3, a5] = en["pi5"]
            if a5 == C:
                self.number(f"federation time predicted, Pi 3B {a3}, Pi 5 FL-CPU", f"{T:.0f}~s", "Section 6.5")
        self.tables["tab:combos"] = lines
        S = "Section 6.5"
        if (C, C) in pi5 and (C, E) in pi5:
            self.number("combos: energy change of the Pi 5 when only the Pi 5 is accelerated", f"{100 * abs(pi5[C, E] / pi5[C, C] - 1):.0f}\\%", S)

    def noniid(self):
        sim, self.skew = {}, {}
        p = os.path.join(self.M.OUT_DIR, "noniid.json")
        if os.path.exists(p):
            sim = json.load(open(p)).get("models", {})
        lines = []
        for m in BOTH:
            counts = sim.get(m) and {k: v["rounds"] for k, v in sim[m].items()} or self.M.ROUNDS_IN_PAPER[m]
            pairs = {b: self.pair(board=b, model=m, exp=EXP[b]) for b in ("pi3b", "pi5")}
            for k, (name, label) in enumerate((("IID", "IID"), ("alpha = 0.5", "$\\alpha = 0.5$"), ("alpha = 0.1", "$\\alpha = 0.1$"))):
                R = counts[name]
                lm = f"\\multirow{{3}}{{*}}{{{MODELS[m]['name']}}}" if k == 0 else ""
                cells = []
                for u in "sJ":
                    for b in ("pi3b", "pi5"):
                        c, e = pairs[b]
                        cells.append(xx(self.M.model_gain(c, e, R, u)) if R and self.full(c) and self.full(e) else P("E" + EXP[b]))
                lines.append(row([lm, label, str(R) if R else ">400"] + cells))
            for b, (c, e) in pairs.items():
                if counts["IID"] and counts["alpha = 0.5"] and self.full(c) and self.full(e):
                    drop = max(100 * (1 - self.M.model_gain(c, e, counts["alpha = 0.5"], u) / self.M.model_gain(c, e, counts["IID"], u)) for u in "sJ")
                    self.skew[b] = max(self.skew.get(b, 0), drop)
            if m == BOTH[0]:
                lines.append("\\midrule")
        self.tables["tab:noniid"] = lines
        for b, v in self.skew.items():
            self.number(f"moderate skew, largest drop of the gains {b}", ("less than 10\\%" if v < 10 else f"up to {v:.0f}\\%") if b == "pi5" else f"up to {v:.0f}\\%", "Section 6.6")

    # ------------------------------------------------------------------ numbers in the text
    def text(self):
        """Values the paper quotes in its text, formatted as they appear there."""
        N, d, M = self.number, self.d, self.M
        if hasattr(self, "p1"):
            N("equivalence with a margin of 1 pp, largest p (upper bound)", p_bound(self.p1), "Section 6.4")
        f1 = lambda v: f"{v:.1f}"
        f2 = lambda v: f"{v:.2f}"
        # Section 5: idle power, temperature, Wi-Fi
        for b in ("pi3b", "pi5"):
            q = {s: [z["power_W"] for z in d.rows if z["kind"] == "idle" and z["board"] == b and z["edge_tpu"] == s] for s in (True, False)}
            for s, name in ((False, "without"), (True, "with")):
                if q[s]:
                    N(f"idle power {b} {name} Edge TPU", f"{st.mean(q[s]):.2f}~$\\pm$~{st.stdev(q[s]):.2f}", "Section 5.4")
            if q[True] and q[False]:
                N(f"idle draw {b}", f"{st.mean(q[True]) - st.mean(q[False]):.2f}", "Section 5.4")
        if ("pi5", BOTH[0]) in d.extra:     # the Pi 3B's comes from experiment 12 and is in tab:modelparams
            N("extra power pi5, both backbones", f"{d.extra['pi5', BOTH[0]]:.2f}~W", "Section 5.4")
        for m in BOTH:
            c, u = self.get(C, model=m, exp="1"), self.get(C, model=m, kind="unplugged", exp="7")
            if c and u:
                N(f"corrected vs removed {m}", f"{100 * (mean(c, 'e2e_J') / mean(u, 'e2e_J') - 1):.1f}%", "Section 5.4 (at most 0.7%)")
        runs = [z for z in d.rows if z["board"] == "pi5" and z["kind"] in ("standard", "unplugged") and "temp_max_C" in z]
        if runs:
            N("max temperature pi5", f"{max(z['temp_max_C'] for z in runs):.0f}~\\textdegree C", "Section 5.2")
        runs = [z for z in d.rows if z["board"] == "pi3b" and z["kind"] == "standard" and "temp_max_C" in z]
        if runs:
            N("max temperature pi3b", f"{max(z['temp_max_C'] for z in runs):.0f}~\\textdegree C", "Section 5.2")
        for b, dev in getattr(self, "dev", {}).items():
            N(f"validation, largest deviation {b}", f"{dev['s']:.1f}\\% in time and {dev['J']:.1f}\\% in energy", "Section 6.1")
        for b in ("pi5", "pi3b"):
            wifi = [z[k] for z in d.rows if z["board"] == b for k in ("wifi_up_Mbps", "wifi_down_Mbps") if z.get(k)]
            if wifi:
                N(f"Wi-Fi throughput {b}", f"{st.mean(wifi):.0f}~Mbit/s", "Section 5.2 (average)")
        # Section 6.1
        for b in ("pi3b", "pi5"):
            for m in BOTH:
                c, e = self.pair(board=b, model=m, exp=EXP[b])
                if self.full(c) and self.full(e):
                    N(f"offline speedup {b} {m}", f2(mean(c, "offline_s") / mean(e, "offline_s")), "Section 6.1")
                    N(f"offline share of FL-CPU {b} {m}", f"{100 * mean(c, 'offline_s') / mean(c, 'e2e_s'):.0f}", "Section 6.1")
                    if m == "mobilenet":
                        N(f"offline phase FL-ETPU {b} {m}", f1(mean(e, "offline_s")) + "~s", "Section 6.1")
                        N(f"online phase FL-ETPU {b} {m}", f1(mean(e, "e2e_s") - mean(e, "offline_s")) + "~s", "Section 6.1")
                    N(f"offline saving {b} {m}", f"{mean(c, 'offline_s') - mean(e, 'offline_s'):.0f}~s", "Section 6.2")
                    N(f"online cost per round {b} {m}", f"{M.online(c, 's'):.2f}~s", "Section 6.2")
                for a, q in ((C, c), (E, e)) if m == "mobilenet" else ():
                    if self.full(q):
                        N(f"offline power {a} {b} {m}", f"{mean(q, 'offline_J') / mean(q, 'offline_s'):.1f}~W", "Section 6.1")
                if self.full(e) and m == "inception_v3":
                    N(f"Edge TPU time per image {b} {m}", f"{1e3 * (mean(e, 'offline_s') - mean(e, 'load_s')) / 2000:.0f}~ms", "Section 6.1")
                if self.full(c) and self.full(e):
                    for R in ((1, 10, 40) if b == "pi3b" else (1, 40)):
                        g = [st.mean(z[f"round_end_{u}"][R - 1] for z in c) / st.mean(z[f"round_end_{u}"][R - 1] for z in e) for u in "sJ"]
                        N(f"after {R} rounds {b} {m}", f"{f2(g[0])}x / {f2(g[1])}x" if b == "pi3b" and m == "mobilenet" else f"{f2(g[0])}x", "Section 6.2")
                    N(f"after 200 rounds {b} {m}", f2(M.model_gain(c, e, 200, "s")), "Section 6.2")
                    err = max(abs(z["offline_s"] + z["rounds"] * (z["round_end_s"][9] - z["offline_s"]) / 10 - z["e2e_s"]) / z["e2e_s"] for z in c)
                    N(f"10-round calibration error {b} {m}", f"{100 * err:.1f}%", "Section 6.2 (within 1%)")
        c, e = self.pair(board="pi3b", model="mobilenet", exp="2")
        if self.full(c) and self.full(e):
            N("head training FL-ETPU vs FL-CPU pi3b mobilenet", f"{100 * (mean(e, 'train_s') / mean(c, 'train_s') - 1):.0f}\\%", "Section 6.1")
        c, e = self.pair(board="pi3b", model="inception_v3", exp="2")
        if self.full(c) and self.full(e):
            N("end-to-end saving pi3b inception_v3", f"{(mean(c, 'e2e_s') - mean(e, 'e2e_s')) / 60:.1f} minutes (from {mean(c, 'e2e_s'):,.1f}~s to {mean(e, 'e2e_s'):,.1f}~s)", "Section 6.1")
            N("energy saving pi3b inception_v3", f"{(mean(c, 'e2e_J') - mean(e, 'e2e_J')) / 1e3:.1f}~kJ (from {mean(c, 'e2e_J') / 1e3:.1f}~kJ to {mean(e, 'e2e_J') / 1e3:.1f}~kJ)", "Section 6.1")
        ratio = []
        for m in BOTH:
            for a in APPROACHES:
                q3, q5 = self.get(a, board="pi3b", model=m, exp="2"), self.get(a, board="pi5", model=m, exp="1")
                if self.full(q3) and self.full(q5):
                    ratio.append(mean(q3, "train_s") / mean(q5, "train_s"))
        if ratio:
            N("head training pi3b vs pi5, L=0", f"{min(ratio):.1f}--{max(ratio):.1f}", "Section 6.3")
        # Section 6.3
        for m in BOTH:
            base = self.get(C, model=m, exp="1")
            for L in (0, 1, 3, 6, 9, 12):
                e, c = self.get(E, model=m, layers=L), self.get(C, model=m, layers=L)
                if not (self.full(e) and base):
                    continue
                if not self.full(c):
                    c = M.compose(base, e)
                if L in (0, 1, 12) or (L == 3 and m == "mobilenet"):
                    N(f"gains L={L} {m}", f"{f2(mean(c, 'e2e_s') / mean(e, 'e2e_s'))}x / {f2(mean(c, 'e2e_J') / mean(e, 'e2e_J'))}x" if L != 3 else f"{f2(mean(c, 'e2e_J') / mean(e, 'e2e_J'))}x", "Section 6.3")
                if L in (0, 12):
                    N(f"head training L={L} {m}", f1(mean(e, "train_s")) + "~s", "Section 6.3")
                if L in (0, 12) and m == "mobilenet":
                    N(f"communication L={L} {m}", f1(mean(e, "comm_s")) + "~s", "Section 6.3")
                if L:
                    N(f"communication / training L={L} {m}", f"time {100 * mean(e, 'comm_s') / mean(e, 'train_s'):.0f}%, energy {100 * mean(e, 'comm_J') / mean(e, 'train_J'):.0f}%", "Section 6.3 (71--94%, 48--68%)")
                    N(f"offline saving L={L} {m}", f"{mean(c, 'offline_s') - mean(e, 'offline_s'):.0f}~s", "Section 6.3")
            c1, e1, c0 = self.get(C, model=m, layers=1), self.get(E, model=m, layers=1), self.get(C, model=m, exp="1")
            if self.full(c1) and c0:
                N(f"one hidden layer, head size {m}", f"{head_parameters(MODELS[m]['dim'], 1) / head_parameters(MODELS[m]['dim'], 0):.0f}x", "Section 6.3 (more than 50 times)")
                N(f"one hidden layer, training time {m}", f"{mean(c1, 'train_s') / mean(c0, 'train_s'):.0f}x", "Section 6.3 (about 15 times)")
            for L in (1, 12):
                c, e = self.get(C, model=m, layers=L), self.get(E, model=m, layers=L)
                if self.full(c) and self.full(e):
                    on = lambda q, u: mean(q, f"e2e_{u}") - mean(q, f"offline_{u}")
                    N(f"online time FL-CPU vs FL-ETPU L={L} {m}", f"{100 * (on(c, 's') / on(e, 's') - 1):+.1f}%", "Section 6.3 (less than 3%)")
        return

    # ------------------------------------------------------------------ output
    def write(self, folder):
        for f in (self.overall, self.validation, self.model_params, self.breakdown, self.usb, self.epochs, self.size, self.long_rounds, self.online,
                  self.accuracy, self.features, self.gap, self.federation, self.combos, self.noniid, self.text):
            f()
        os.makedirs(os.path.join(folder, "rows"), exist_ok=True)
        for label, lines in self.tables.items():
            with open(os.path.join(folder, "rows", label.replace("tab:", "") + ".tex"), "w", encoding="utf-8", newline="\n") as fp:
                fp.write(f"% rows of \\label{{{label}}}, written by make_paper_outputs.py\n" + "\n".join(lines) + "\n")
        with open(os.path.join(folder, "numbers.json"), "w", encoding="utf-8", newline="\n") as fp:
            json.dump(self.numbers, fp, indent=1)
