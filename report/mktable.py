"""Print the results table of the report from results/runs (used by build.py)."""
import json
from pathlib import Path

import numpy as np

RUNS = Path(__file__).resolve().parents[1] / "results/runs"
ROWS = [("Patch 4, width 256", "patch4", "4-40"), ("Patch 16, width 256", "patch16", "4-40"), ("Patch 32, width 256", "patch32", "4-40"),
        ("Patch 32, width 512", "patch32w512", "4-40"), ("Patch 32, width 768", "patch32w768", "4-40"), ("U-Net", "unet", "4-40"),
        ("Patch 32, width 256", "patch32", "8-30"), ("Patch 32, width 256", "patch32", "8-13")]


def table():
    """Means over seeds; bold when the lowest target's seed range lies below both other ranges."""
    out = []
    for name, arch, band in ROWS:
        cells = []
        for metric, scale, digits in (("oob", 100, 1), ("spectral", 1, 2), ("detect", 1, 3)):
            v = [np.array([json.loads((RUNS / f"{arch}_{band}_{t}_s{s}.json").read_text())["metrics"]["50"]["test"][metric] * scale
                           for s in range(3)]) for t in ("x", "eps", "v")]
            best = int(np.argmin([a.mean() for a in v]))
            clear = all(v[best].max() < a.min() for i, a in enumerate(v) if i != best)
            cells += [f"<b>{a.mean():.{digits}f}</b>" if clear and i == best else f"{a.mean():.{digits}f}" for i, a in enumerate(v)]
        out.append(f"<tr><td>{name}</td><td>{band.replace('-', '–')}</td>" + "".join(f'<td class="n">{c}</td>' for c in cells) + "</tr>")
    return "\n".join(out)


if __name__ == "__main__":
    print(table())
