# Working on this project

## Workflow, from data to figures

```
scripts/preprocess.py     PhysioNet recordings -> data/physionet.npz         (once per machine; not in git)
        |
eegdiff/data.py           load_band(band): split by subject -> band-limit -> align
        |
scripts/train.py          one run = arch : band : target : seed
        |                 train (one v-loss for every target) -> sample at 5/10/25/50 steps -> metrics
        v
results/runs/*.json       one file per run, committed to git
        |
scripts/make_figures.py   figures/*.png and results/summary.md               (never edit these by hand)
        |
report
```

`scripts/run_toy.py` (E0) is separate: it needs no EEG data and writes `results/toy/*.json`.

**The idea in one paragraph.** A noisy trial is `x_t = a*x0 + s*eps`. The network output is read as x0, eps or
`v = a*eps - s*x0`, then converted to v, and the loss is always the error in v. So only the meaning of the
output differs between runs. Start with `eegdiff/diffusion.py` (about 80 lines), then `bands.py`, then
`PatchTransformer` in `models.py`.

## First steps

1. Accept the GitHub invitation, clone the repo and run `pip install -r requirements.txt`.
2. Run `python -m pytest tests`. This needs no data.
3. Read `HYPOTHESES.md` to see what each experiment tests.
4. Run `python scripts/preprocess.py`, then a quick trial:
   `python scripts/train.py --runs patch32:4-40:x:0 --steps 200 --samples 200 --out results/smoke`
5. For full runs, open `notebooks/run_on_colab.ipynb` on a Colab GPU.

## How to add something

| To add | Change | Then |
|---|---|---|
| **An experiment** | Add `"e5": [(arch, band), ...]` to `GRID` in `scripts/train.py` | `python scripts/train.py --exp e5`; plot it with one `fig_sweep(...)` call at the end of `make_figures.py` |
| **A band** | Add it to `BANDS` in `eegdiff/config.py` | Use its name in `GRID` or `--runs` |
| **A prediction target** | Add it to `TARGETS` in `config.py` and its conversion to `to_v` in `diffusion.py` | Extend the conversion and oracle tests; add a colour, marker and name in `make_figures.py` |
| **A model** | Write it in `models.py` with `forward(x, t, cls)` returning the shape of `x`, and add it to `build` | Add its name to `test_models_keep_shape_and_use_time_and_class` |
| **A metric** | Write it in `metrics.py` and add it to the dictionary returned by `evaluate` | Add it to `cols` in `table()`. Old result files lack it, so those runs must be repeated |

## Rules that keep the comparison fair

- Runs that are compared use the same `--steps`, `--batch` and `--lr`, and seeds 0, 1, 2.
- Choose settings on validation subjects only. Test subjects are for reported numbers.
- Write a new hypothesis in `HYPOTHESES.md` before running it. List changes made after seeing results.
- A finished run is skipped if its JSON file exists. After changing the method, write to a new `--out` folder
  so that old and new results never mix.

## Sharing changes

```bash
git switch -c my-experiment
python -m pytest tests
git add -A && git commit -m "Add E5: ..."
git push -u origin my-experiment      # then open a pull request
```

Commit code, result JSON files and figures. `data/` and `*.pt` files are ignored by git.
Record what each person did, because the report has to list individual contributions.
