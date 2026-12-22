# E5 · Prediction targets under a linear rank bottleneck

Clean prediction can be optimal in a narrow subspace and lose to velocity as the subspace widens,
even when both predictors minimize the same v-loss. At rank 128 this reversal occurs between the
synthetic subspaces matched to the 8–13 Hz and 4–40 Hz bands, under both variance normalizations.

![Six panels show excess loss against predictor rank for three subspace dimensions and two variance scalings.](../figures/e5_rank_ablation.png)

## Design

After the nonlinear spiral experiment E0, we asked whether limited rank alone can reproduce an
occupancy-dependent target preference. We used zero-mean Gaussian signals in 512 dimensions with
42, 178, or 290 active directions. These counts come from the real Fourier dimensions of the
repo's three EEG bands. Rotating the covariance leaves the experiment unchanged because the noise
is isotropic and matrix rank is invariant. The design and hypotheses were recorded before running
E5. [Analysis plan](../HYPOTHESES.md#e5-follow-up-rank-limited-gaussian-denoising) ·
[Li & He, Back to Basics](https://arxiv.org/abs/2511.13720)

In the primary analysis the variance in every active direction was one. The second scaling used
variance `512 / k` in each of the `k` active directions to match the unit average variance of
aligned EEG. For each target and predictor rank, we solved population regression separately at
each diffusion time. The outcome is the increase in mean squared v-error per dimension relative
to the Bayes predictor. We integrated over the same uniform time distribution and cosine schedule
as training, with the same minimum signal and noise scales of 0.05.

## Results

| Variance scaling | Band | Active dimensions | Clean | Noise | Velocity |
|---|---|---:|---:|---:|---:|
| Unit in-band | 8–13 Hz | 42 | **0** | 10.079 | 0.334 |
| Unit in-band | 8–30 Hz | 178 | 1.225 | 9.813 | **0.201** |
| Unit in-band | 4–40 Hz | 290 | 3.970 | 9.594 | **0.092** |
| Unit average | 8–13 Hz | 42 | **0** | 9.891 | 0.367 |
| Unit average | 8–30 Hz | 178 | 3.641 | 9.577 | **0.276** |
| Unit average | 4–40 Hz | 290 | 7.149 | 9.410 | **0.124** |

The table reports time-averaged excess v-loss at rank 128. All 108 conditions and the midpoint
checks are in the [numerical results](e5_rank_ablation.csv).

- **H5a held.** Clean prediction reaches Bayes risk once its rank can represent the active
  subspace. Noise requires rank 512 throughout this design, where all three targets attain Bayes
  risk. With unit in-band variance, velocity's conditional mean vanishes in the active subspace.
  Under that scaling the 290-dimensional case needs only 222 directions for velocity to reach
  Bayes risk. The tested rank of 256 is enough.
- **H5b held at rank 128.** The narrow-to-wide reversal persisted when we equated average signal
  variance. At the intermediate bandwidth with unit in-band variance, the ordering also depends
  on the noise level. Clean has lower excess at the midpoint (0.098 versus 0.201), while velocity
  has lower excess when we average over time. Converting clean predictions to velocity scales
  errors by the inverse noise scale, which raises the cost of omitted signal directions at low noise.
- **Numerical check.** For each of three seeds we used 4,096 draws at the noise midpoint, paired
  across targets and conditions. Every positive midpoint estimate was within 0.57% of its
  population value, and all analytically zero cases returned zero. Tests also compare the
  eigenbasis calculation with a full SVD after rotating the covariance.

## Population solution

In a direction with clean variance `λ`, the noisy coordinate has variance `c = a² λ + s²`.
The cross-covariance of that coordinate with the raw target is `a λ` for clean, `s` for noise,
and `a s (1 − λ)` for velocity. The conditional mean multiplies the noisy coordinate by its
cross-covariance divided by `c`. Because all targets are converted using the same noisy input,
the shared v-loss scales raw prediction errors by magnitudes `1/s`, `1/a`, and `1`, respectively.

Whitening the noisy input turns the excess loss into the squared Frobenius error of a diagonal
matrix approximation. Each direction's squared singular value is its squared cross-covariance
times the squared conversion scale, divided by `c`. By the Eckart–Young theorem, a rank-`r`
predictor retains the `r` largest values. The sum of the omitted values, divided by 512, is
its excess v-loss. [Eckart–Young theorem](https://www.math.ucla.edu/~njhu/notes/nla/eig/svd/)

## Scope

The rank constraint acts on a whole-trial linear map in a single-channel surrogate. This
experiment matches the band dimensions and the diffusion schedule, while the EEG models share
parameters across noise levels, use multichannel signals, and generate trials through iterative
sampling. The denoising result gives a mechanism for a target-by-capacity interaction. EEG leakage
and sample quality remain questions for E1–E4.

E6 propagates these Gaussian predictors through DDIM. E7 measures how global band support translates
to local patch geometry. [E6 sampling](e6_sampling.md) · [E7 patch geometry](e7_patch_geometry.md)

From the repository root, run `python scripts/run_rank_ablation.py` to regenerate the CSV and
`python scripts/make_figures.py` to regenerate the figure.
