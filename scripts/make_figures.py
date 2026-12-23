"""Build figures and the EEG summary from saved experiment results."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from eegdiff.bands import FREQS, occupancy  # noqa: E402
from eegdiff.config import BANDS, N_TIMES, RESULTS, ROOT, SFREQ, TARGETS  # noqa: E402

FIG = ROOT / "figures"
COLOR = {"x": "#257de0", "eps": "#f47230", "v": "#00b894"}
MARK = {"x": "o", "eps": "s", "v": "^"}
NAME = {"x": "clean (x)", "eps": "noise (ε)", "v": "velocity (v)"}
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"
ORDERED_BANDS = ("8-13", "8-30", "4-40")
VARIANCE_SCALINGS = {"unit_in_band": "Unit in-band variance", "unit_average": "Unit average variance"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.titlesize": 9, "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200,
                     "savefig.bbox": "tight"})


def load(folder="runs"):
    runs, refs = {}, {}
    for f in sorted((RESULTS / folder).glob("*.json")):
        r = json.loads(f.read_text())
        if f.name.startswith("reference_"):
            refs[r["band"]] = r
        else:
            runs[r["arch"], r["band"], r["target"], r["seed"]] = r
    return runs, refs


def values(runs, arch, band, target, metric, nfe=50, part="test"):
    out = []
    for (a, b, t, _), r in sorted(runs.items()):
        if (a, b, t) == (arch, band, target):
            m = r["metrics"][str(nfe)].get(part)
            if m is not None:
                out.append(leak(m, band) if metric == "leak" else m[metric])
    return np.array(out)


def leak(m, band):
    """Leaked energy per out-of-band dimension, in units of the data's variance per dimension."""
    return m["variance"] * m["oob"] / (1 - occupancy(BANDS[band]))


def lines(ax, xs, get, log=False):
    """Mean line over seeds, with every seed as a faint marker."""
    for t in TARGETS:
        pts = [(i, get(x, t)) for i, x in enumerate(xs)]
        pts = [(i, v) for i, v in pts if len(v)]
        if not pts:
            continue
        ax.plot([i for i, _ in pts], [v.mean() for _, v in pts], color=COLOR[t], marker=MARK[t], lw=2, ms=6,
                mec="white", mew=1, label=NAME[t], zorder=3)
        for i, v in pts:
            ax.scatter([i] * len(v), v, color=COLOR[t], marker=MARK[t], s=10, alpha=0.45, lw=0, zorder=2)
    ax.set_xticks(range(len(xs)), [str(x) for x in xs])
    ax.margins(x=0.1)
    if log:
        ax.set_yscale("log")
    else:
        ax.set_ylim(bottom=0)


def floor(ax, y, text="real vs real"):
    ax.axhline(y, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.annotate(text, (1, y), xycoords=("axes fraction", "data"), ha="right", va="bottom", fontsize=7, color=INK2)


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("figures/" + name + ".png")


def read_csv(name):
    path = RESULTS / f"{name}.csv"
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def fig_toy():
    toy = [json.loads(f.read_text()) for f in sorted((RESULTS / "toy").glob("*.json"))]
    if not toy:
        return
    dims = sorted({r["D"] for r in toy})
    fig, axes = plt.subplots(3, len(dims), figsize=(1.0 * len(dims), 3.1), sharex=True, sharey=True)
    for i, t in enumerate(TARGETS):
        for j, D in enumerate(dims):
            ax = axes[i, j]
            for r in toy:
                if (r["D"], r["target"], r["seed"]) == (D, t, 0):
                    ax.scatter(*np.array(r["points"]).T, s=1.5, color=COLOR[t], lw=0)
            ax.set(xlim=(-2.8, 2.8), ylim=(-2.8, 2.8), xticks=[], yticks=[], aspect="equal")
            if i == 0:
                ax.set_title(f"D = {D}")
        axes[i, 0].set_ylabel(NAME[t], color=INK)
    save(fig, "e0_toy_samples")
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4))
    for ax, k, title in ((axes[0], "sw1", "Distance to real data in the 2-D plane"),
                         (axes[1], "off_plane", "Share of energy off the plane")):
        lines(ax, dims, lambda D, t: np.array([r[k] for r in toy if (r["D"], r["target"]) == (D, t)]), log=k == "sw1")
        ax.set(title=title, xlabel="observed dimension D")
    floor(axes[0], np.mean([r["sw1_floor"] for r in toy]))
    axes[1].legend()
    fig.tight_layout()
    save(fig, "e0_toy_metrics")


def fig_rank_ablation():
    rows = read_csv("e5_rank_ablation")
    if not rows:
        return
    fig, axes = plt.subplots(2, 3, figsize=(7.6, 4.8), sharex=True, sharey=True)
    for i, (scale, label) in enumerate(VARIANCE_SCALINGS.items()):
        for j, band in enumerate(ORDERED_BANDS):
            ax = axes[i, j]
            for target in TARGETS:
                points = sorted((int(r["rank"]), float(r["excess_v_loss"])) for r in rows
                                if (r["scale"], r["band"], r["target"]) == (scale, band, target))
                rank, loss = zip(*points)
                ax.plot(rank, loss, color=COLOR[target], marker=MARK[target], label=NAME[target],
                        lw=1.6, ms=4, mec="white", mew=0.4)
            ax.set_yscale("symlog", linthresh=0.01)
            ax.set(ylim=(-0.004, None), xticks=[32, 128, 256, 384, N_TIMES])
            if i == 0:
                k = round(occupancy(BANDS[band]) * N_TIMES)
                ax.set_title(f"{band} Hz · {k}/{N_TIMES} dimensions")
        axes[i, 0].set_ylabel(f"{label}\nExcess v-loss")
    fig.supxlabel("Predictor rank", fontsize=9)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    save(fig, "e5_rank_ablation")


def fig_gaussian_sampling():
    rows = read_csv("e6_sampling")
    if not rows:
        return
    values = {(r["scale"], r["band"], int(r["rank"]), r["target"]): r
              for r in rows if int(r["steps"]) == 50}
    bands = ORDERED_BANDS
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.7), sharex=True, sharey=True)
    metrics = {"relative_w2_sq": "Raw samples", "inband_w2_sq": "After band projection"}
    for i, (scale, label) in enumerate(VARIANCE_SCALINGS.items()):
        for j, (metric, title) in enumerate(metrics.items()):
            ax = axes[i, j]
            for target in TARGETS:
                ys = [float(values[scale, b, 128, target][metric]) for b in bands]
                ax.plot(bands, ys, color=COLOR[target], marker=MARK[target], lw=1.7, label=NAME[target])
            baseline = [float(values[scale, b, N_TIMES, "x"][metric]) for b in bands]
            ax.plot(bands, baseline, ls="--", lw=1, color=INK2, label="Full rank")
            ax.set_yscale("log")
            ax.margins(x=0.14)
            if i == 0:
                ax.set_title(title)
        axes[i, 0].set_ylabel(f"{label}\nRelative squared W₂")
    fig.supxlabel("Band (Hz)", fontsize=9)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4)
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    save(fig, "e6_sampling")


def fig_patch_geometry():
    rows = read_csv("e7_patch_geometry")
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.7))
    metrics = {"effective_rank_fraction": "Effective rank / patch length", "rank_for_99pct": "Rank for 99% of energy"}
    for ax, (metric, label) in zip(axes, metrics.items()):
        for band, color in zip((*ORDERED_BANDS, "white"), (*COLOR.values(), INK2)):
            pts = sorted((int(r["patch_length"]), float(r[metric])) for r in rows if r["band"] == band)
            lengths, ys = zip(*pts)
            ax.plot(lengths, ys, color=color, marker="o", lw=1.7, ms=4,
                    label="White noise" if band == "white" else f"{band} Hz")
        ax.set(xlabel="Patch length (samples)", title=label, xticks=lengths, ylim=(0, None))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    save(fig, "e7_patch_geometry")


def fig_projector_ablation():
    rows = [r for r in read_csv("e8_projector_ablation") if int(r["rank"]) == 128]
    if not rows:
        return
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.3, 3.1))
    last = {r["band"]: r for r in rows if int(r["steps"]) == 50}
    wide = sorted((r for r in rows if r["band"] == "4-40"), key=lambda r: int(r["steps"]))
    steps = [int(r["steps"]) for r in wide]
    styles = (
        ("fixed", "Fixed projector", "#6c4b9b", "o"),
        ("last_switch", "Final switch only", "#ba713b", "s"),
        ("balanced", "Balanced schedule", "#147d77", "^"),
    )
    for policy, label, color, marker in styles:
        left.plot(ORDERED_BANDS, [float(last[b][f"oob_{policy}"]) for b in ORDERED_BANDS],
                  label=label, color=color, marker=marker, lw=1.7, ms=5)
        if policy != "last_switch":  # Both switching schedules attain the lower bound in this band.
            right.plot(steps, [float(r[f"w2_sq_{policy}"]) for r in wide],
                       color=color, marker=marker, lw=1.7, ms=5)
    left.plot(ORDERED_BANDS, [float(last[b]["oob_lower"]) for b in ORDERED_BANDS],
              label="Lower bound", color=INK2, marker="o", mfc="none", ms=8, ls="none")
    left.set(title="Leakage at 50 evaluations", xlabel="Band (Hz)",
             ylabel="Leaked / reference energy", yscale="log")
    right.set(title="Sample error at 4–40 Hz", xlabel="DDIM evaluations",
              ylabel="Relative squared W₂", xticks=steps, ylim=(0, None))
    fig.legend(*left.get_legend_handles_labels(), loc="upper center", ncol=4)
    fig.tight_layout(rect=(0, 0, 1, 0.89))
    save(fig, "e8_projector_ablation")


def fig_sweep(runs, refs, name, xs, key, xlabel, first):
    """Three metrics against one swept setting; `key(x)` gives (arch, band)."""
    if not any(len(values(runs, *key(x), t, "oob")) for x in xs for t in TARGETS):
        return
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5))
    titles = {"oob": "Energy outside the band", "leak": "Leak per out-of-band dimension",
              "spectral": "Spectral distance, in band", "detect": "Detectability, in band"}
    for ax, m in zip(axes, (first, "spectral", "detect")):
        lines(ax, xs, lambda x, t: values(runs, *key(x), t, m), log=m in ("oob", "leak"))
        ax.set(title=titles[m], xlabel=xlabel)
    band = {key(x)[1] for x in xs}
    if len(band) == 1 and (ref := refs.get(band.pop())):
        floor(axes[1], ref["metrics"]["spectral"])
        floor(axes[2], ref["metrics"]["detect"])
    axes[2].set_ylim(0.45, 1.02)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.09))
    fig.tight_layout()
    save(fig, name)


def fig_overview(runs, refs):
    """Leak and in-band spectral distance against patch length, band and token width, in one figure."""
    sweeps = [("patch length (width 256)", (4, 16, 32), lambda x: (f"patch{x}", "4-40")),
              ("band in Hz (patch 32, width 256)", ("4-40", "8-30", "8-13"), lambda x: ("patch32", x)),
              ("token width (patch 32)", (256, 512, 768), lambda x: ("patch32" if x == 256 else f"patch32w{x}", "4-40"))]
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.0), sharey="row")
    for col, (xlabel, xs, key) in enumerate(sweeps):
        for row, m in enumerate(("leak", "spectral")):
            lines(axes[row, col], xs, lambda x, t: values(runs, *key(x), t, m), log=True)
        axes[1, col].plot(range(3), [refs[key(x)[1]]["metrics"]["spectral"] for x in xs], color=INK2, lw=1, ls="--")
        axes[1, col].set_xlabel(xlabel)
    axes[0, 0].set_ylabel("leak per out-of-\nband dimension")
    axes[1, 0].set_ylabel("spectral distance\nin band")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.05))
    fig.tight_layout()
    save(fig, "overview")


def fig_width_theory():
    """Measured validation loss against the loss predicted from patch covariance and token width."""
    path = RESULTS / "e10_width_theory.csv"
    if not path.exists():
        return
    rows = [{**r, "p": float(r["predicted_excess"]), "m": float(r["measured_loss"])} for r in csv.DictReader(open(path))]
    base = {b: min(r["m"] - r["p"] for r in rows if r["band"] == b) for b in {r["band"] for r in rows}}
    configs = list(dict.fromkeys((r["arch"], r["band"]) for r in rows))
    fig, ax = plt.subplots(figsize=(7.4, 2.7))
    for i, c in enumerate(configs):
        for r in (r for r in rows if (r["arch"], r["band"]) == c):
            x, t = i + {"x": -0.22, "eps": 0, "v": 0.22}[r["target"]], r["target"]
            ax.plot([x - 0.09, x + 0.09], [base[c[1]] + r["p"]] * 2, color=INK, lw=1.8, zorder=2,
                    label="predicted" if i == 0 and t == "v" else None)
            ax.plot(x, r["m"], color=COLOR[t], marker=MARK[t], ms=6.5, mec="white", mew=0.8, ls="", zorder=3,
                    label=NAME[t] if i == 0 else None)
        r = next(r for r in rows if (r["arch"], r["band"]) == c)
        ax.text(i, 0.057, f"signal {r['directions_99']}\nnoise {r['numbers_per_patch']}\nwidth {r['width']}", ha="center",
                va="bottom", fontsize=7, color=INK2)
    for i in (4.5, 5.5):
        ax.axvline(i, color=GRID, lw=1)
    ax.set_xticks(range(len(configs)), [f"{b} Hz\npatch {a.split('w')[0][5:]}" for a, b in configs])
    ax.set(yscale="log", ylabel="validation v-loss", ylim=(0.055, 13))
    ax.grid(axis="x", visible=False)
    h, l = ax.get_legend_handles_labels()
    order = [l.index(n) for n in (*NAME.values(), "predicted")]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save(fig, "e10_width_theory")


def fig_long(long):
    """E11: validation loss over 20,000 steps, with the floors that E10 calculates from the token width."""
    path = RESULTS / "e10_width_theory.csv"
    if not long or not path.exists():
        return
    rows = [r for r in csv.DictReader(open(path)) if r["band"] == "4-40"]
    base = min(float(r["measured_loss"]) - float(r["predicted_excess"]) for r in rows)
    fig, axes = plt.subplots(1, 2, figsize=(3.6, 2.2))
    for ax, arch in zip(axes, ("patch32", "patch32w768")):
        for t in TARGETS:
            c = [r["curve"] for (a, _, tt, _), r in sorted(long.items()) if (a, tt) == (arch, t)]
            if not c:
                continue
            st = np.array([p["step"] for p in c[0]]) / 1000
            for q in c:
                ax.plot(st, [p["val"] for p in q], color=COLOR[t], lw=0.6, alpha=0.4)
            ax.plot(st, np.mean([[p["val"] for p in q] for q in c], 0), color=COLOR[t], lw=1.8, label=NAME[t])
            floor_ = base + float(next(r["predicted_excess"] for r in rows if (r["arch"], r["target"]) == (arch, t)))
            ax.axhline(floor_, color=COLOR[t], lw=0.9, ls=(0, (2, 2)))
        ax.axvline(5, color=INK2, lw=0.7, ls=":")
        ax.set(title=f"width {256 if arch == 'patch32' else 768}", yscale="log" if arch == "patch32" else "linear")
    axes[1].set_ylim(0.68, 0.8)
    axes[0].set_ylabel("validation v-loss")
    fig.supxlabel("training steps (thousands)", fontsize=9, color=INK2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08), fontsize=7.5,
               handlelength=1.2, columnspacing=1.0)
    fig.tight_layout()
    save(fig, "e11_long_training")


def fig_theory_column():
    """Column-width summary of E5 (loss against rank) and E8 (equal loss, different samples)."""
    rank_rows, proj = read_csv("e5_rank_ablation"), [r for r in read_csv("e8_projector_ablation") if int(r["rank"]) == 128]
    if not rank_rows or not proj:
        return
    fig, axes = plt.subplots(2, 2, figsize=(3.7, 3.7))
    for ax, band in zip(axes[0], ("8-13", "4-40")):
        for t in TARGETS:
            pts = sorted((int(r["rank"]), float(r["excess_v_loss"])) for r in rank_rows
                         if (r["scale"], r["band"], r["target"]) == ("unit_in_band", band, t))
            ax.plot(*zip(*pts), color=COLOR[t], marker=MARK[t], lw=1.5, ms=4, mec="white", mew=0.4, label=NAME[t])
        ax.set_yscale("symlog", linthresh=0.01)
        ax.set(title=f"{band} Hz", xlabel="rank", xticks=[128, 256, 384, 512], ylim=(-0.004, 25), yticks=[0, 0.01, 0.1, 1, 10])
        ax.tick_params(labelsize=7.5)
    axes[0, 0].set_ylabel("extra v-loss")
    styles = (("fixed", "same directions", "#6c4b9b", "o"), ("balanced", "varied directions", "#147d77", "D"))
    for key, label, color, mark in styles:
        rows = {r["band"]: r for r in proj if int(r["steps"]) == 50}
        axes[1, 0].plot(ORDERED_BANDS, [float(rows[b][f"oob_{key}"]) for b in ORDERED_BANDS], color=color, marker=mark, lw=1.5, ms=4, label=label)
        wide = sorted((r for r in proj if r["band"] == "4-40"), key=lambda r: int(r["steps"]))
        axes[1, 1].plot([int(r["steps"]) for r in wide], [float(r[f"w2_sq_{key}"]) for r in wide], color=color, marker=mark, lw=1.5, ms=4)
    axes[1, 0].set(yscale="log", xlabel="band (Hz)", ylabel="leaked energy")
    axes[1, 1].set(xlabel="sampling steps", ylim=(0, None), title="total error, 4-40 Hz")
    axes[1, 0].set_title("leakage, 50 steps")
    for ax in axes[1]:
        ax.tick_params(labelsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.4)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=7.5, handlelength=1.4, columnspacing=1)
    y = axes[1, 0].get_position().y1
    fig.legend(*axes[1, 0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=7.5, handlelength=1.4,
               bbox_to_anchor=(0.5, y + 0.045))
    save(fig, "theory_column")


def fig_steps_column(runs):
    """E4 at column width: spectral distance against sampling steps for narrow and wide tokens."""
    fig, axes = plt.subplots(1, 2, figsize=(3.7, 2.0), sharey=True)
    for ax, arch, w in zip(axes, ("patch32", "patch32w768"), (256, 768)):
        lines(ax, (5, 10, 25, 50), lambda n, t: values(runs, arch, "4-40", t, "spectral", n), log=True)
        ax.set(title=f"width {w}", xlabel="sampling steps")
    axes[0].set_ylabel("spectral distance")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=7.5, handlelength=1.4, columnspacing=1)
    save(fig, "steps_column")


def fig_spectra_long(runs, long, refs):
    """Spectra of the width-768 models after 5,000 and 20,000 steps (mean of seeds)."""
    fig, axes = plt.subplots(1, 2, figsize=(3.7, 2.2), sharey=True)
    for ax, src, title in zip(axes, (runs, long), ("5,000 steps", "20,000 steps")):
        ax.axvspan(*BANDS["4-40"], color=GRID, alpha=0.6, lw=0)
        real = np.array(refs["4-40"]["psd"])
        real[(FREQS < 4) | (FREQS > 40)] = np.nan
        ax.plot(FREQS, real, color=INK, lw=1.8, label="real")
        for t in TARGETS:
            p = [r["psd"] for (a, b, tt, _), r in src.items() if (a, b, tt) == ("patch32w768", "4-40", t)]
            ax.plot(FREQS[1:], np.mean(p, 0)[1:], color=COLOR[t], lw=1.1, label=NAME[t])
        ax.set(title=title, xlabel="frequency (Hz)", yscale="log")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("mean power")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, fontsize=7.5, handlelength=1.2, columnspacing=0.9)
    save(fig, "spectra_long")


def fig_steps(runs):
    if not runs:
        return
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.5))
    for ax, m, title in zip(axes, ("oob", "spectral", "detect"),
                            ("Energy outside the band", "Spectral distance, in band", "Detectability, in band")):
        lines(ax, (5, 10, 25, 50), lambda n, t: values(runs, "patch32", "4-40", t, m, n), log=m == "oob")
        ax.set(title=title, xlabel="sampling steps")
    axes[2].set_ylim(0.45, 1.02)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.09))
    fig.tight_layout()
    save(fig, "e4_sampling_steps")


def fig_curves(runs):
    archs = [a for a in ("patch4", "patch16", "patch32", "unet") if any(k[0] == a for k in runs)]
    if not archs:
        return
    fig, axes = plt.subplots(1, len(archs), figsize=(1.95 * len(archs) + 0.6, 2.5), sharey=True, squeeze=False)
    for ax, arch in zip(axes[0], archs):
        for t in TARGETS:
            c = [r["curve"] for k, r in runs.items() if k[:3] == (arch, "4-40", t)]
            if c:
                st = [p["step"] / 1000 for p in c[0]]
                ax.plot(st, np.mean([[p["val"] for p in q] for q in c], 0), color=COLOR[t], lw=2, label=NAME[t])
                ax.plot(st, np.mean([[p["train"] for p in q] for q in c], 0), color=COLOR[t], lw=1, ls=":")
        ax.set(title=arch, xlabel="training steps (thousands)", yscale="log")
    axes[0, 0].set_ylabel("v-loss (solid: validation)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.09))
    fig.tight_layout()
    save(fig, "learning_curves")


def fig_spectra(runs, refs):
    bands = [b for b in ("4-40", "8-30", "8-13") if b in refs and ("patch32", b, "x", 0) in runs]
    if not bands:
        return
    fig, axes = plt.subplots(1, len(bands), figsize=(2.5 * len(bands), 2.6), sharey=True, squeeze=False)
    for ax, b in zip(axes[0], bands):
        ax.axvspan(*BANDS[b], color=GRID, alpha=0.6, lw=0)
        real = np.maximum(refs[b]["psd"], 1e-3)
        real[(FREQS < BANDS[b][0]) | (FREQS > BANDS[b][1])] = np.nan
        ax.plot(FREQS, real, color=INK, lw=2, label="real (test subjects)")
        for t in TARGETS:
            if r := runs.get(("patch32", b, t, 0)):
                ax.plot(FREQS[1:], r["psd"][1:], color=COLOR[t], lw=1.2, label=NAME[t])
        ax.set(title=f"{b} Hz", xlabel="frequency (Hz)", yscale="log")
        ax.grid(axis="x", visible=False)
    axes[0, 0].set_ylabel("mean power")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.09))
    fig.tight_layout()
    save(fig, "spectra")


def fig_waves(runs, refs):
    if "4-40" not in refs or ("patch32", "4-40", "x", 0) not in runs:
        return
    rows = [("real", refs["4-40"]["examples"], INK)] + [
        (NAME[t], runs["patch32", "4-40", t, 0]["examples"], COLOR[t]) for t in TARGETS if ("patch32", "4-40", t, 0) in runs]
    fig, axes = plt.subplots(len(rows), 1, figsize=(3.6, 0.62 * len(rows) + 0.4), sharex=True)
    for ax, (name, ex, c) in zip(axes, rows):
        ax.plot(np.arange(512) / SFREQ, ex[0][0], color=c, lw=0.7)
        ax.set_ylabel(name, color=INK, fontsize=8)
    axes[-1].set_xlabel("time after cue (s)")
    fig.tight_layout()
    save(fig, "example_trials")


def table(runs, refs, name="summary", title="Results on test subjects, 50 sampling steps"):
    cols = ["oob", "leak", "spectral", "detect", "lat_d", "nn_ratio"] + (["decode"] if name != "summary" else [])
    out = ["# " + title, "", "Mean over seeds [min, max].", "",
           "| arch | band | target | seeds | " + " | ".join(cols) + " |", "|" + "---|" * (4 + len(cols))]
    groups = defaultdict(int)
    for a, b, t, _ in runs:
        groups[a, b, t] += 1
    for (a, b, t), n in sorted(groups.items()):
        v = [values(runs, a, b, t, c) for c in cols]
        out.append(f"| {a} | {b} | {t} | {n} | " + " | ".join(
            f"{x.mean():.3g} [{x.min():.3g}, {x.max():.3g}]" if len(x) else "failed" for x in v) + " |")
    out += ["", "Real validation subjects against real test subjects (best achievable values):", "",
            "| band | " + " | ".join(c for c in cols if c != "leak") + " | trials train/val/test |", "|" + "---|" * (len(cols) + 1)]
    for b, r in refs.items():
        out.append(f"| {b} | " + " | ".join(f"{r['metrics'][c]:.3g}" for c in cols if c != "leak") +
                   f" | {r['n']['train']}/{r['n']['val']}/{r['n']['test']} |")
    (RESULTS / f"{name}.md").write_text("\n".join(out) + "\n")
    print(f"results/{name}.md")


if __name__ == "__main__":
    runs, refs = load()
    fig_toy()
    fig_rank_ablation()
    fig_gaussian_sampling()
    fig_patch_geometry()
    fig_projector_ablation()
    fig_sweep(runs, refs, "e1_patch_length", (4, 16, 32), lambda p: (f"patch{p}", "4-40"), "patch length (samples)", "oob")
    fig_sweep(runs, refs, "e2_bandwidth", ("4-40", "8-30", "8-13"), lambda b: ("patch32", b), "band (Hz)", "leak")
    fig_sweep(runs, refs, "e3_architecture", ("patch32", "unet"), lambda a: (a, "4-40"), "architecture", "oob")
    fig_sweep(runs, refs, "e9_width", (256, 512, 768), lambda w: ("patch32" + (f"w{w}" if w > 256 else ""), "4-40"),
              "token width", "oob")
    fig_overview(runs, refs)
    fig_width_theory()
    fig_steps(runs)
    fig_steps_column(runs)
    fig_theory_column()
    fig_curves(runs)
    fig_spectra(runs, refs)
    fig_waves(runs, refs)
    table(runs, refs)
    long, long_refs = load("long")
    if long:
        fig_long(long)
        fig_spectra_long(runs, long, refs)
        table(long, long_refs, "summary_long", "E11-E12: 20,000 training steps, test subjects, 50 sampling steps")
