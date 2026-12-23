"""Train and evaluate EEG diffusion runs (E1-E4). Finished runs are skipped, so it can be restarted.

  python scripts/train.py --exp e1 e2            # the main grid
  python scripts/train.py --exp e3               # U-Net check
  python scripts/train.py --runs patch32:4-40:x:0 --steps 500     # single run  arch:band:target:seed
Each run writes results/runs/<arch>_<band>_<target>_s<seed>.json: settings, learning curves, and metrics at
5, 10, 25 and 50 sampling steps (E4) against validation and test subjects.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from eegdiff.config import BANDS, N_TIMES, RESULTS, TARGETS  # noqa: E402
from eegdiff.data import load_band  # noqa: E402
from eegdiff.diffusion import T_MAX, T_MIN, sample, v_loss  # noqa: E402
from eegdiff.metrics import decoding_accuracy, detectability, evaluate, power  # noqa: E402
from eegdiff.models import build  # noqa: E402

SEEDS = (0, 1, 2)
GRID = {  # patch32 / 4-40 is shared by E1 and E2 and trained once
    "e1": [(f"patch{p}", "4-40") for p in (4, 16, 32)],
    "e2": [("patch32", b) for b in ("4-40", "8-13", "8-30")],
    "e3": [("unet", "4-40")],
    "e9": [("patch32w512", "4-40"), ("patch32w768", "4-40")],
}
NFE = (5, 10, 25, 50)


def device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


@torch.no_grad()
def val_loss(model, X, y, target, dev):
    """v-loss on fixed validation trials, times and noise: identical for every run on the same band."""
    g = torch.Generator().manual_seed(0)
    t = T_MIN + (T_MAX - T_MIN) * (torch.arange(len(X)) + 0.5) / len(X)
    t, eps = t[torch.randperm(len(X), generator=g)], torch.randn(X.shape, generator=g)
    return float(np.mean([float(v_loss(model, X[i:i + 128].to(dev), y[i:i + 128].to(dev), target,
                                       t[i:i + 128].to(dev), eps[i:i + 128].to(dev)))
                          for i in range(0, len(X), 128)]))


def run(arch, band, target, seed, data, args, out):
    dev, t0 = args.device, time.time()
    torch.manual_seed(seed)
    model = build(arch).to(dev)
    ema = copy.deepcopy(model).requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    warm = min(500, args.steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / warm))
    amp = dev == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    X, y = (torch.as_tensor(a).to(dev) for a in data["train"])
    Xv, yv = (torch.as_tensor(a[:1024]) for a in data["val_shuffled"])
    g = torch.Generator().manual_seed(seed)  # same batches for every target at a given seed
    curve, run_loss = [], 0.0
    for step in range(1, args.steps + 1):
        ix = torch.randint(0, len(X), (args.batch,), generator=g).to(dev)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            loss = v_loss(model, X[ix], y[ix], target)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        decay = min(0.999, step / (step + 10))
        with torch.no_grad():
            torch._foreach_lerp_(list(ema.parameters()), list(model.parameters()), 1 - decay)
        run_loss = run_loss + loss.detach()
        if step % max(1, args.steps // 20) == 0:
            curve.append(dict(step=step, train=float(run_loss) / max(1, args.steps // 20),
                              val=val_loss(ema, Xv, yv, target, dev)))
            run_loss = 0.0
    train_s = time.time() - t0
    rec = dict(arch=arch, band=band, target=target, seed=seed, steps=args.steps, batch=args.batch, lr=args.lr,
               params=sum(p.numel() for p in model.parameters()), curve=curve, train_seconds=train_s,
               device=torch.cuda.get_device_name() if amp else dev, metrics={})
    ys = np.arange(args.samples) % 2
    for nfe in args.nfe:
        t1, parts = time.time(), []
        for i in range(0, args.samples, 250):
            c = torch.as_tensor(ys[i:i + 250]).to(dev)
            parts.append(sample(ema, (len(c), 22, N_TIMES), c, target, nfe, seed=1000 * seed + i, device=dev).cpu())
        Xs = torch.cat(parts).numpy()
        sec = time.time() - t1
        rec["metrics"][nfe] = dict(sample_seconds=sec, finite=bool(np.isfinite(Xs).all()))
        if rec["metrics"][nfe]["finite"]:
            for part in ("val", "test"):
                rec["metrics"][nfe][part] = evaluate(Xs, ys, *data[part], data["train"][0], BANDS[band])
    rec["psd"] = power(Xs).mean((0, 1)).tolist()       # at the last NFE, for the spectra figure
    rec["examples"] = np.round(Xs[:4, [7, 11]], 3).tolist()  # C3 and C4 of four samples
    rec["total_seconds"] = time.time() - t0
    out.write_text(json.dumps(rec))
    m = rec["metrics"][args.nfe[-1]].get("val", {})
    print(f"{out.stem}: val loss {curve[-1]['val']:.4f} oob {m.get('oob', np.nan):.4f} spectral {m.get('spectral', np.nan):.3f} "
          f"detect {m.get('detect', np.nan):.3f} ({train_s:.0f}s train, {rec['total_seconds']:.0f}s total)", flush=True)


def reference(band, data, out):
    """Real-vs-real values of every metric: validation subjects stand in for generated samples."""
    (Xv, yv), (Xt, yt), (Xtr, ytr) = data["val"], data["test"], data["train"]
    m = evaluate(Xv, yv, Xt, yt, Xtr, BANDS[band])
    p = np.random.default_rng(0).permutation(len(Xtr))[:2000]  # real vs real: disjoint trials, same subjects
    m["detect"] = detectability(Xtr[p[:1000]], Xtr[p[1000:]], BANDS[band])
    # decoder trained on as many real training trials as a run generates, and on all of them
    m["decode"] = decoding_accuracy(Xtr[p[:1000]], ytr[p[:1000]], Xt, yt)
    m["decode_all_train"] = decoding_accuracy(Xtr, ytr, Xt, yt)
    out.write_text(json.dumps(dict(band=band, n={k: len(data[k][1]) for k in ("train", "val", "test")},
                                   metrics=m,
                                   psd=power(Xt).mean((0, 1)).tolist(),
                                   examples=np.round(Xt[:4, [7, 11]], 3).tolist())))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", choices=list(GRID), default=[])
    ap.add_argument("--runs", nargs="+", default=[], help="arch:band:target:seed")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--samples", type=int, default=1000)
    ap.add_argument("--nfe", type=int, nargs="+", default=list(NFE))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--device", default=device())
    ap.add_argument("--shard", default="0/1", help="i/n: do every n-th run, starting at i (parallel processes)")
    ap.add_argument("--out", type=Path, default=RESULTS / "runs")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    # Seed is the outer loop: an interrupted session still leaves complete comparisons.
    todo = [(a, b, t, s) for s in args.seeds for e in args.exp for a, b in GRID[e] for t in TARGETS]
    todo += [(a, b, t, int(s)) for a, b, t, s in (r.split(":") for r in args.runs)]
    i, n = map(int, args.shard.split("/"))
    cache = {}
    for arch, band, target, seed in todo[i::n]:
        f = args.out / f"{arch}_{band}_{target}_s{seed}.json"
        if f.exists():
            continue
        if band not in cache:
            d = load_band(band)
            p = np.random.default_rng(0).permutation(len(d["val"][1]))
            d["val_shuffled"] = (d["val"][0][p], d["val"][1][p])
            if not (ref := args.out / f"reference_{band}.json").exists():
                reference(band, d, ref)
            cache = {band: d} if args.device != "cuda" else {**cache, band: d}
        run(arch, band, target, seed, cache[band], args, f)
