# E6 · Denoising targets through the DDIM sampler

The best target depends on how sample quality is measured. At rank 128, clean prediction generated
zero out-of-band energy in every band, while velocity generated samples closer to the reference
Gaussian in the widest band. In the intermediate band, final band projection changed the preferred
target from clean to velocity under both variance scalings.

![Raw and projected sample error against bandwidth for clean, noise and velocity prediction.](../figures/e6_sampling.png)

## Method

We used the population-optimal linear denoisers from E5 at ranks 128 and 512. Each DDIM step applies
a diagonal linear map in the covariance eigenbasis, so a standard Gaussian initialization stays
Gaussian. We multiplied the coordinate gains through the repository's DDIM grid and used the
resulting standard deviations to evaluate the output distribution. We checked the analytic map
against the production sampler on identical starting draws. [E5 rank ablation](e5_rank_ablation.md) ·
[E6 analysis plan](../HYPOTHESES.md#e6-follow-up-sample-quality-under-the-same-rank-bottleneck) ·
[Song et al., DDIM](https://arxiv.org/abs/2010.02502)

At each time, retained directions use the Bayes clean estimate in all three parameterizations.
In omitted directions the raw prediction is zero. The implied clean estimate is zero for clean
prediction, `x_t / a` for noise, and `a x_t` for velocity. We use a stable ordering of the
Fourier-coordinate indices to resolve equal costs. The resulting experiment isolates a particular
population minimizer when the optimal rank-constrained map is nonunique.

The error is squared Gaussian Wasserstein distance divided by total reference variance. For
covariances diagonal in the same basis, the squared distance sums the squared differences between
coordinate standard deviations. The sum separates into in-band error and leaked energy outside the
band. Final projection removes the leakage term. [Gaussian Wasserstein formula](https://www.gpeyre.com/ot4ml/compact/CourseOT-compact.pdf#page=133)

## Results

| Variance scaling | Band | Clean, raw | Velocity, raw | Clean, projected | Velocity, projected |
|---|---|---:|---:|---:|---:|
| Unit in-band | 8–13 Hz | **0.00053** | 7.772 | **0.00053** | **0.00053** |
| Unit in-band | 8–30 Hz | **0.281** | 1.105 | 0.281 | **0.00053** |
| Unit in-band | 4–40 Hz | 0.559 | **0.310** | 0.559 | **0.00053** |
| Unit average | 8–13 Hz | **0.00232** | 0.645 | **0.00232** | 0.00787 |
| Unit average | 8–30 Hz | **0.281** | 0.467 | 0.281 | **0.083** |
| Unit average | 4–40 Hz | 0.559 | **0.245** | 0.559 | **0.070** |

These are the rank-128 results at 50 evaluations. Noise prediction has the highest error at this rank
in every condition in the sweep. The [CSV](e6_sampling.csv) gives all 144 conditions, including
the absolute leakage term relative to reference energy and the fraction of generated energy
outside the band.

- **H6a held.** At full rank all targets have identical gains. From 5 to 50 evaluations, full-rank
  error decreases in all six band and scaling conditions. At rank 128 in the 42-dimensional band,
  clean prediction matches the full-rank sampler at every step count.
- **H6b held.** In the widest band, velocity beats clean on in-band and total error under both scalings.
  Under unit in-band variance, the Bayes velocity output vanishes inside the band, so a rank-limited
  velocity predictor still gets every in-band direction right up to the shared sampling error.
  Clean prediction must use raw output rank to recover those directions.
- **More steps can worsen total error.** In the widest band under unit in-band variance, going
  from 5 to 50 evaluations lowers rank-128 velocity's in-band error from 0.059 to 0.00053 and raises
  its leaked energy from 0.186 to 0.309. Total error rises from 0.245 to 0.310. On omitted
  velocity directions, every intermediate step multiplies the state by the cosine of the angle
  change. A finer time grid attenuates those unwanted directions less.

The calculation assumes Gaussian data and a new optimal linear map at every noise level. The
original EEG experiments use trained nonlinear models with shared parameters. E6 gives a
controlled example of how the sampler and the metric can change the conclusion drawn from E5.

E8 varies the tie-breaking schedule within the unit-in-band velocity model and bounds the leakage
over all equally optimal linear predictors. [E8 proof and results](e8_projector_ablation.md)

Run `python scripts/run_gaussian_followups.py` to regenerate the CSV and
`python scripts/make_figures.py` to regenerate the figure.
