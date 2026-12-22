"""E0: reproduce the toy experiment of Li & He (2025): a 2-D spiral hidden in D dimensions.

  python scripts/run_toy.py               # 4 dimensions x 3 targets x 3 seeds, resumable
Metrics use the known projection P: sliced Wasserstein distance to fresh data in the 2-D plane, and the
share of sample energy that lies off the plane.
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from eegdiff.config import RESULTS, TARGETS  # noqa: E402
from eegdiff.diffusion import sample, v_loss  # noqa: E402
from eegdiff.models import ToyMLP  # noqa: E402


def spiral(n, g):
    r = torch.rand(n, generator=g).sqrt()
    th = 3 * np.pi * r
    x = torch.stack([r * th.cos(), r * th.sin()], 1) + 0.01 * torch.randn(n, 2, generator=g)
    return x / 0.5  # roughly unit variance per axis


def sliced_w1(a, b, n_dir=128):
    th = np.linspace(0, np.pi, n_dir, endpoint=False)
    d = np.stack([np.cos(th), np.sin(th)])
    return float(np.abs(np.sort(a @ d, 0) - np.sort(b @ d, 0)).mean())


def run(D, target, seed, steps, out):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(1000 + seed)
    P = torch.linalg.qr(torch.randn(D, 2, generator=g))[0]
    model = ToyMLP(D)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    curve, t0 = [], time.time()
    for i in range(steps):
        loss = v_loss(model, spiral(1024, g) @ P.T, None, target)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if i % (steps // 50) == 0:
            curve.append(float(loss.detach()))
    n = 4000
    xs = sample(model, (n, D), None, target, steps=100, seed=seed)
    z, real = (xs @ P).numpy(), spiral(n, g).numpy()
    rec = dict(D=D, target=target, seed=seed, steps=steps, sw1=sliced_w1(z, real),
               sw1_floor=sliced_w1(spiral(n, g).numpy(), real),
               off_plane=float(((xs - xs @ P @ P.T) ** 2).sum() / (xs ** 2).sum()), curve=curve,
               seconds=time.time() - t0, points=np.round(z[:1000], 3).tolist() if seed == 0 else None)
    out.write_text(json.dumps(rec))
    print(f"D={D} {target} seed {seed}: SW1 {rec['sw1']:.3f} (floor {rec['sw1_floor']:.3f}), "
          f"off-plane {rec['off_plane']:.3f}, {rec['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--dims", type=int, nargs="+", default=[2, 8, 16, 512])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", type=Path, default=RESULTS / "toy")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    a.out.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        for D in a.dims:
            for target in TARGETS:
                f = a.out / f"D{D}_{target}_s{seed}.json"
                if not f.exists():
                    run(D, target, seed, a.steps, f)
