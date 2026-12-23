"""Print the results table of the report from results/runs (used by build.py)."""
import json
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parents[1] / "results/runs"
ROWS = [("Patch 4, width 256", "patch4", "4-40"), ("Patch 16, width 256", "patch16", "4-40"), ("Patch 32, width 256", "patch32", "4-40"),
        ("Patch 32, width 512", "patch32w512", "4-40"), ("Patch 32, width 768", "patch32w768", "4-40"), ("U-Net", "unet", "4-40"),
        ("Patch 32, width 256", "patch32", "8-30"), ("Patch 32, width 256", "patch32", "8-13")]


def table():
    """Means over seeds with half the seed range; bold when the lowest target's seed range lies below both other ranges."""
    out = []
    for name, arch, band in ROWS:
        cells = []
        for metric, scale, digits in (("oob", 100, 1), ("spectral", 1, 2), ("detect", 1, 3)):
            v = [np.array([json.loads((RUNS / f"{arch}_{band}_{t}_s{s}.json").read_text())["metrics"]["50"]["test"][metric] * scale
                           for s in range(3)]) for t in ("x", "eps", "v")]
            best = int(np.argmin([a.mean() for a in v]))
            clear = all(v[best].max() < a.min() for i, a in enumerate(v) if i != best)
            for i, a in enumerate(v):
                mean, half = f"{a.mean():.{digits}f}", f"{(a.max() - a.min()) / 2:.{digits}f}".lstrip("0")
                cells.append((f"<b>{mean}</b>" if clear and i == best else mean) + f'<span class="pm">±{half}</span>')
        out.append(f"<tr><td>{name}</td><td>{band.replace('-', '–')}</td>" + "".join(f'<td class="n">{c}</td>' for c in cells) + "</tr>")
    return "\n".join(out)


if __name__ == "__main__":
    print(table())


def table_long():
    """E11-E12 rows: 20,000-step models, with the 5,000-step loss for comparison. Bold as in table()."""
    long, out = RUNS.parent / "long", []
    cols = (("oob", 100, 2, min), ("spectral", 1, 2, min), ("detect", 1, 3, min), ("decode", 1, 3, max))
    for width, arch in ((256, "patch32"), (768, "patch32w768")):
        seeds = [s for s in range(3) if all((long / f"{arch}_4-40_{t}_s{s}.json").exists() for t in ("x", "eps", "v"))]
        runs = {t: [json.loads((long / f"{arch}_4-40_{t}_s{s}.json").read_text()) for s in seeds] for t in ("x", "eps", "v")}
        best = {}
        for metric, scale, digits, pick in cols:
            v = {t: np.array([r["metrics"]["50"]["test"][metric] * scale for r in runs[t]]) for t in runs}
            b = pick(v, key=lambda t: v[t].mean())
            others = [v[t] for t in v if t != b]
            clear = all(v[b].max() < o.min() for o in others) if pick is min else all(v[b].min() > o.max() for o in others)
            best[metric] = b if clear and len(seeds) > 1 else None
        for t, name in (("x", "clean"), ("eps", "noise"), ("v", "velocity")):
            old = np.mean([json.loads((RUNS / f"{arch}_4-40_{t}_s{s}.json").read_text())["curve"][-1]["val"] for s in seeds])
            new = np.mean([r["curve"][-1]["val"] for r in runs[t]])
            cells = [f"{old:.2f}", f"{new:.2f}"]
            for metric, scale, digits, _ in cols:
                a = np.array([r["metrics"]["50"]["test"][metric] * scale for r in runs[t]])
                mean = f"{a.mean():.{digits}f}"
                half = f"{(a.max() - a.min()) / 2:.{digits}f}".lstrip("0")
                cells.append((f"<b>{mean}</b>" if best[metric] == t else mean) + (f'<span class="pm">±{half}</span>' if len(seeds) > 1 else ""))
            out.append(f"<tr><td>{width}</td><td>{name}</td>" + "".join(f'<td class="n">{c}</td>' for c in cells) + "</tr>")
    return "\n".join(out)
