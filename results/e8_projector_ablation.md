# E8 · One optimal denoising loss, different DDIM sample distributions

At rank 128 in the 4–40 Hz Gaussian surrogate, two predictors that minimize the same population
v-loss at every noise level differ in DDIM leakage by **382×** at 50 evaluations. The fixed-projector
schedule attains the worst possible leakage among the optima. Switching its projector at the
final evaluation attains the best possible leakage. Both use the same rank budget, noise schedule,
number of evaluations and initial distribution.

![At equal v-loss, time-varying projectors reduce leakage and reverse the sampling-step trend in the widest band.](../figures/e8_projector_ablation.png)

## Equal-loss predictors

We use E5's Gaussian model with unit variance in its `k` active signal directions and zero
variance in its `m = 512 − k` remaining directions. At each noise level, the conditional
mean of velocity vanishes in-band and is `(a/s) x_t` out of band. For any rank-`r`
orthogonal projector `P(t)` within the out-of-band subspace, the predictor
`(a/s) P(t) x_t` is population-optimal among rank-`r` linear velocity predictors. Its
per-coordinate v-loss is `[k + a² (m − r)] / 512`. Averaging over the symmetric time
interval replaces `a²` with one half. [E5 analysis](e5_rank_ablation.md) ·
[E8 analysis plan](../HYPOTHESES.md#e8-follow-up-sampler-sensitivity-to-equally-optimal-velocity-predictors)

To see why these are all the optima for `0 < r < m`, whiten the input and write the
unconstrained regression map as `C = a P_oob`. If a candidate matrix `B` has its row
space in the projector `Q`, its excess risk before dimension normalization is
`||C(I − Q)||_F² + ||CQ − B||_F²`. The first term is minimized when `Q` has rank `r`
and lies entirely in the out-of-band subspace. The second is then zero exactly when
`B = CQ`. Undoing the whitening gives `(a/s) Q`.

The evaluated schedules use coordinate projectors, which let us propagate DDIM output exactly.
The fixed schedule always corrects the same directions. The final-switch schedule uses one
projector until the final evaluation, then changes it to correct as many new directions as
possible. The balanced schedule reserves the terminally removed directions and distributes the
earlier corrections among directions that will survive. It assigns the strongest corrections
first, choosing the least attenuated survivors at each assignment. Coordinate masks at
adjacent evaluation times can also be joined by continuously differentiable planar rotations
that preserve rank and optimality at every intervening time.

## Leakage bounds

Write `θ_i = π t_i / 2`. At each intermediate DDIM update, corrected out-of-band directions
shrink by `q_i = sin(θ_{i+1}) / sin(θ_i)`. Omitted directions shrink by
`b_i = cos(θ_i − θ_{i+1})`, where `0 < q_i < b_i`. Thus the update matrix is
`A_i = b_i I + (q_i − b_i) P_i`. The final clean estimate multiplies by
`a_f (I − P_f)`, which kills the final corrected directions. [Song et al., DDIM](https://arxiv.org/abs/2010.02502)

Let `d = m − r` be the number of final surviving directions, and let `h = min(r, d)`.
For standard Gaussian initialization, expected leaked energy is the squared Frobenius norm
of the final linear map. Define `U = d a_f² ∏ b_i²`. Then every sequence of rank-`r`
orthogonal projectors, including noncommuting projectors, satisfies

```text
U × [∏ (q_i / b_i)²]^(h/d)  ≤  expected leaked energy  ≤  U
```

- **Upper bound.** Each intermediate map has operator norm `b_i`. Applying all of them can
  multiply the norm of each of the `d` final surviving directions by at most `∏ b_i`.
  A fixed projector attains this bound because its omitted directions survive every step.
- **Lower bound.** Propagate an orthonormal basis for the final surviving subspace backward
  through the transposed intermediate maps. For any orthonormal basis `V` of the current
  `d`-dimensional span, the squared volume multiplier at step `i` is
  `det(Vᵀ A_i² V)`. The matrix `Vᵀ P_i V` has eigenvalues in `[0, 1]` and at most
  `h` nonzero eigenvalues. The volume multiplier is therefore at least
  `q_i^(2h) b_i^(2(d − h))`. Factoring the transported basis by thin QR after each
  multiplication shows that these volume bounds multiply. The arithmetic mean of the
  final squared singular values is at least their geometric mean, giving the lower bound.
  [Gram determinant and volume](https://people.math.harvard.edu/~knill/teaching/math21b2010/21b_text.pdf#page=24)
- **Attainability.** If `r ≥ d`, choose the earlier projector to include every final
  surviving direction. Each then receives all the `q_i` factors and the lower bound is
  attained. For `r < d`, the balanced schedule provides an achievable value above the
  lower bound. The interval between them certifies how far the construction could be
  from optimal.

## Results

The table reports expected leaked energy divided by reference energy at rank 128 and 50
evaluations. Leak reduction is fixed leakage divided by balanced leakage.

| Band | Shared v-loss | Fixed | Final switch | Balanced | Lower bound | Leak reduction |
|---|---:|---:|---:|---:|---:|---:|
| 8–13 Hz | 0.4160 | 7.772 | 4.871 | 0.839901 | 0.839900 | 9.3× |
| 8–30 Hz | 0.5488 | 1.105 | 0.420 | 0.0274765 | 0.0274765 | 40.2× |
| 4–40 Hz | 0.6582 | 0.309 | 0.000810 | 0.000810 | 0.000810 | 381.8× |

- **H8a held.** At 4–40 Hz and rank 128, the 94 final surviving directions all fit in the
  earlier rank budget. A single final switch achieves the best possible leakage. At the
  other two bands, the balanced schedule is within one part per million of the lower bound
  at rank 128 and 50 evaluations. Some low-step settings have a substantially wider interval.
- **H8b held.** In the 8–30 Hz surrogate, fixed-projector velocity has higher raw sample error
  than clean prediction (1.105 versus 0.281 in relative squared W₂). Balanced velocity
  has lower raw error (0.0280), reversing that comparison at the same velocity training loss.
- **H8c held.** In the 4–40 Hz surrogate, increasing from 5 to 50 evaluations moves fixed
  velocity's total error from 0.245 to 0.310. For the final-switch schedule, it goes from
  0.0597 to 0.00134. Each surviving direction receives the product of the selected factors,
  which telescopes to the ratio of the final and initial noise scales, so its leakage is
  independent of the number of intermediate steps.

The [CSV](e8_projector_ablation.csv) includes the full 60-condition sweep. Tests exercise the
production DDIM sampler and v-loss on identical inputs, verify both attainable bounds, and
check the inequalities numerically for random noncommuting projector schedules.

The result establishes that an optimal shared v-loss and a per-time rank constraint do not
identify a sampled distribution in this Gaussian experiment. The proposed schedules are
constructed using the known band subspace and the sampler grid. Which time-varying
representations a trained EEG network learns remains an empirical question.

Run `python scripts/run_projector_ablation.py` to regenerate the CSV and
`python scripts/make_figures.py` to regenerate the figure.
