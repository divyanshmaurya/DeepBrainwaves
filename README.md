# DeepBrainwaves: Training Diffusion Models on Brain-Computer Interface Signals

Deep Learning Project 3, Fall 2026. Team: Divyansh Maurya (dm6602) and Akarsh Malik (am15764).

**Clean signal, noise or velocity: what should a diffusion model of brain-computer interface (BCI) EEG predict?**

A diffusion network can be asked to output the clean signal (x), the noise (eps), or a mix of both, the
velocity (v). [Li & He, "Back to Basics" (CVPR 2026)](https://arxiv.org/abs/2511.13720) argue that x is the
right choice when data occupy a small part of a high-dimensional space, because noise does not. Band-pass
filtered EEG is a clean test of that idea: a signal limited to a frequency band lies in a linear subspace whose
dimension is known, and changing the band changes it. **Does the best target depend on patch length and on
how much of the signal space the data fill?**

Hypotheses and the analysis plan were written before training on EEG: [HYPOTHESES.md](HYPOTHESES.md).

## Experiments

| | Question | Runs |
|---|---|---|
| E0 | Does the paper's toy result reproduce? 2-D spiral hidden in 2, 8, 16, 512 dimensions | 4 x 3 targets x 3 seeds |
| E1 | Patch length 4, 16, 32 at 4-40 Hz | 3 x 3 targets x 3 seeds |
| E2 | Band 4-40, 8-30, 8-13 Hz at patch 32 | 2 more x 3 x 3 |
| E3 | 1-D U-Net instead of a patch transformer | 1 x 3 x 3 |
| E4 | 5, 10, 25, 50 sampling steps | no extra training |
| E5 | Can a rank bottleneck alone change the best target? Gaussian subspaces with EEG band dimensions | 3 bands × 6 ranks × 3 targets × 2 variance scalings |
| E6 | Does the denoising ranking carry through DDIM sampling? | 3 bands × 2 ranks × 3 targets × 2 variance scalings × 4 step counts |
| E7 | How many directions matter inside a band-limited patch? | 3 bands and a white-noise control × 3 patch lengths |
| E9 | Does clean prediction recover when tokens are wide enough for the signal? Width 256, 512, 768 | 2 more x 3 x 3 |
| E8 | Can equally optimal velocity predictors produce different samples? | 60 rank, band and step settings with exact leakage bounds |
| E10 | Do patch covariance and token width alone predict the measured losses? | no extra training; added after seeing E1-E9 |
| E11 | Do the conclusions hold with four times longer training (20,000 steps)? | patch 32, widths 256 and 768, 3 targets, up to 3 seeds |
| E12 | Can a standard motor-imagery decoder learn from the generated trials? | the E11 models; no extra training |

Within each training comparison, the targets share one loss (v-loss), network, optimiser, noise range,
batches and starting noise. Only the meaning of the network output changes. E5 uses the same loss and noise
schedule. [Target conversions](eegdiff/diffusion.py)

## Results

Report: [report/report.pdf](report/report.pdf). All numbers: [results/summary.md](results/summary.md).

**Which target is best depends on whether its output fits through the token width.** At patch 32 and width 256, clean
prediction leaks least but loses in-band signal at 4-40 Hz, and noise prediction fails. At width 768, more than the 704
numbers in a patch, noise prediction recovers and velocity is best after 5,000 steps. With 20,000 steps (E11) the narrow
limits stay, but at width 768 all three targets work and the ranking depends on the metric
([results/summary_long.md](results/summary_long.md)). A calculation from the patch covariance and the width alone (E10) matches these losses closely.
Result files are rounded to six digits and keep example trials only for a few runs.

![Measured and predicted losses](figures/e10_width_theory.png)

**E5 synthetic denoising.** At predictor rank 128, clean prediction reaches Bayes risk in the
42-dimensional 8–13 Hz subspace. Velocity has lower excess v-loss in the 290-dimensional 4–40 Hz
subspace. This reversal holds under both variance scalings. The result applies to population
denoising with a linear rank constraint. E1–E4 test sample quality on EEG.
[Method and results](results/e5_rank_ablation.md) · [Numerical results](results/e5_rank_ablation.csv)

**E6 synthetic sampling.** At rank 128 and 50 DDIM evaluations, velocity is closer to the raw
reference distribution in the widest band, even though clean prediction has zero leakage.
In the intermediate band, final band projection reverses the clean-versus-velocity ranking.
[Method and results](results/e6_sampling.md) · [Numerical results](results/e6_sampling.csv)

**E7 local patch geometry.** All tested patches are full rank in the band-projected white-noise
model. For a 32-sample patch, six directions carry 99% of the temporal energy at 8–13 Hz, compared
with 20 at 4–40 Hz. This distinguishes patch-level energy concentration from full-trial occupancy.
[Method and results](results/e7_patch_geometry.md) · [Numerical results](results/e7_patch_geometry.csv)

**E8 equal-loss predictors.** In the 4–40 Hz surrogate, changing which directions the rank-128
velocity predictor corrects cuts DDIM leakage by **382×** at 50 evaluations. Both schedules
minimize exactly the same population denoising loss. The two schedules attain opposite ends of
an analytic leakage bound. [Proof and results](results/e8_projector_ablation.md) ·
[Numerical results](results/e8_projector_ablation.csv)

## Data

[PhysioNet EEG Motor Movement/Imagery](https://physionet.org/content/eegmmidb/1.0.0/): left- and right-fist
trials, executed and imagined, 22 channels, 4 s at 128 Hz. Subjects not recorded at 160 Hz are skipped and
trials above 10 SD are dropped. Subjects are split 70/15/15 % into train/validation/test. Each trial is
band-limited with an FFT mask, then Euclidean-aligned per subject (no labels used).

## Setup and reproduction

Python 3.10 or newer.

```bash
pip install -r requirements.txt
python -m pytest tests
python scripts/preprocess.py          # downloads the data, writes data/physionet.npz (about 0.2 GB)
python scripts/run_toy.py --steps 5000        # E0, CPU
python scripts/run_rank_ablation.py          # E5, CPU, no data download
python scripts/run_gaussian_followups.py     # E6–E7, CPU, no data download
python scripts/run_projector_ablation.py     # E8, CPU, no data download
python scripts/train.py --exp e1 e2 e3 e9     # E1-E4 and E9, 5.6 h of runs, 1.5 h in 4 processes on an A100; finished runs are skipped
python scripts/train.py --steps 20000 --out results/long \
    --runs patch32:4-40:{x,eps,v}:{0,1,2} patch32w768:4-40:{x,eps,v}:{0,1,2}   # E11-E12 (bash brace expansion)
python scripts/run_width_theory.py    # E10, CPU, needs the data and the finished runs
python scripts/make_figures.py        # figures/ and results/summary.md from the saved results
```

On Colab, use [notebooks/run_on_colab.ipynb](notebooks/run_on_colab.ipynb).

## Workflow and adding to the project

Data, training, results and figures are separate steps: `preprocess.py` -> `train.py` -> `results/runs/*.json`
-> `make_figures.py`. **New to the project? Read [CONTRIBUTING.md](CONTRIBUTING.md).** It explains the workflow,
the first steps, and how to add an experiment, band, target, model or metric.

## Layout

```
eegdiff/    bands.py (exact band projection), data.py, alignment.py, diffusion.py, models.py, metrics.py
scripts/    preprocessing, training, synthetic experiments, figure generation
tests/      conversions between targets, sampler, band projection, splits, models, metrics
results/    one JSON per run: settings, learning curves, metrics at each number of sampling steps
```

## Model and training settings

| | |
|---|---|
| Transformer | 6 blocks, width 256, 4 heads, adaLN-Zero, linear patch embedding |
| U-Net | base width 48, multipliers 1-2-4, no attention |
| Diffusion | variance preserving, cosine; signal and noise scales kept >= 0.05; uniform time sampling |
| Optimiser | AdamW, lr 3e-4, weight decay 0.01, 5,000 steps, batch 128, gradient clipping 1.0, EMA 0.999 |
| Sampling | deterministic DDIM, 1,000 trials per run, no guidance |

Training steps, parameter counts, device and run time are stored in every result file.

## Credits

- **Method:** Li & He, 2025. No code from the authors was used.
- **Coding LLMs:** Claude (Anthropic) helped write the core library, E0-E4, E9-E12 and the report. Codex (OpenAI) helped
  write the theory experiments E5-E8. The authors are responsible for the code and results.
