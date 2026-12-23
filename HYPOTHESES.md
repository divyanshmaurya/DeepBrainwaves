# Hypotheses and analysis plan

Written before any diffusion model was trained on EEG in this project. (A 1,000-step trial of the toy
experiment E0 had already been run.) Changes made after seeing EEG results are listed at the bottom.

**Question.** Real EEG that is band-pass filtered fills only part of the signal space. Does a diffusion model
of such signals work better when the network predicts the clean signal (x) rather than noise (eps) or
velocity (v), and does the advantage depend on how small that part is?

| | Prediction | Test |
|---|---|---|
| H0 | The toy result of Li & He (2025) reproduces: all targets work at D = 2, only x works at D = 512 | E0 |
| H1 | x leaks less energy outside the band than v, and v less than eps; the gap grows with patch length | E1: patch 4, 16, 32 at 4-40 Hz |
| H2 | The gap between x and v/eps grows as the band narrows (56.6 %, 34.8 %, 8.2 % of dimensions occupied) | E2: patch 32 |
| H3 | A U-Net, whose skip connections carry noise from input to output, shrinks the gap | E3 |
| H4 | x keeps its quality with fewer sampling steps than eps and v | E4: 5, 10, 25, 50 steps |

- **Primary metric:** out-of-band energy fraction (`oob`) at 50 steps. For comparisons *between* bands we use
  leaked energy per out-of-band dimension, because the number of such dimensions differs.
- **Secondary metrics:** spectral distance, detectability, C3/C4 lateralisation, nearest-neighbour ratio. They
  are computed after removing out-of-band energy, so they can disagree with the primary metric.
- **Held fixed across targets:** network, v-loss, noise levels, optimiser, steps, batches, starting noise.
- **Seeds:** 0, 1, 2. We report the mean and every seed. Three seeds are too few for significance tests, so
  we call a difference clear only if the seed ranges do not overlap.
- **Data use:** models train on training subjects. Settings may be chosen on validation subjects only.
  Reported numbers use test subjects.
- **If time runs out:** drop E3, then patch 16 and band 8-30. Never drop seeds.

## Changes after seeing results

See the outcomes at the end. E10 was added after E1-E9.

## E5 follow-up: rank-limited Gaussian denoising

Added after E0 and before running E5. This is a synthetic follow-up to the bottleneck explanation for
E0 and the occupancy question in H2. It uses no EEG trials.

- Use a 512-dimensional Gaussian supported on a subspace with the exact dimension of each EEG band.
  Give every in-band direction variance 1 in the primary analysis. Repeat with variance scaled to
  give unit average variance across all 512 directions, as in the aligned EEG trials.
- At each noise level, solve for the best linear predictor of each raw target at ranks 32, 64, 128,
  256, 384 and 512. Use the experiment's shared v-loss. The primary outcome is population excess
  v-loss above the full-rank Bayes predictor, averaged over the training time distribution.
- **H5a:** Clean prediction reaches Bayes risk when the model rank reaches the subspace dimension.
  Noise prediction requires full ambient rank. All three targets reach the same risk at full rank.
- **H5b:** At rank 128 under the primary scaling, clean has lower excess loss than velocity for the
  8–13 Hz subspace. Test whether velocity has lower excess loss for the 4–40 Hz subspace and whether
  the ordering persists with unit average variance.
- Check the population calculation at the noise midpoint using paired Gaussian draws and seeds 0, 1
  and 2. The population result has no seed variation. The Monte Carlo check tests the implementation.

## E6 follow-up: sample quality under the same rank bottleneck

Added after E5 and before running E6. Use the E5 population predictors at ranks 128 and 512, both
variance scalings, and all three bands. Use the same DDIM time grid and standard Gaussian
initialization as E4, at 5, 10, 25 and 50 evaluations. Propagate the final sample distribution
exactly. Verify the calculation against the repository sampler.

- At 50 evaluations, compare squared Gaussian Wasserstein distance divided by reference energy.
  Report the contribution from in-band covariance error and the contribution from out-of-band
  energy. Repeat the comparison after final projection onto the known band. Inspect both
  contributions across the E4 step counts.
- **H6a:** At full rank all targets produce the same distribution, and in-band error is smaller at
  50 evaluations than at 5. Rank-128 clean prediction matches the full-rank sample distribution
  when the signal dimension is at most 128.
- **H6b:** For the widest band under unit in-band variance, velocity has lower in-band error than
  clean prediction at rank 128. Test whether its advantage survives when out-of-band energy
  is included and under the unit-average variance scaling.

## E7 follow-up: geometry of local EEG patches

Added before running E7. Restrict the full-trial orthogonal band projector to contiguous patches of
length 4, 16 and 32. Treat it as the covariance of band-projected white noise and compare its
eigenvalues with white noise. Report exact rank, participation ratio divided by patch length,
and the number of components retaining 99% of signal energy. Also report energy lost by a rank
equal to half the patch length.

- **H7a:** Every tested patch is algebraically full rank, including the narrowest band. Global
  occupancy therefore does not give the fraction of patch directions that are exactly empty.
- **H7b:** At patch length 32, narrower bands have lower normalized participation ratio. For
  the 8–13 Hz band this ratio is smaller at length 32 than at length 4.

## E8 follow-up: sampler sensitivity to equally optimal velocity predictors

Added after E6 and E7 and before running E8. Use the E5 unit-in-band Gaussian models and the E6
DDIM step counts. Keep the population training objective fixed, and change only which equally
optimal rank-limited velocity predictor is used at each time.

- Compare a fixed projector, a projector that changes only at the final evaluation, and a
  schedule that balances attenuation among the final surviving directions. Evaluate the shared
  v-loss, expected leaked energy relative to reference energy, and total relative squared
  Wasserstein error. Report analytic bounds for all optimal time-varying linear projectors.
- Use rank 128 as the primary comparison across the three bands. Sweep ranks 32, 64, 128, 192,
  256 and 384 where the rank is below the number of out-of-band dimensions.
- **H8a:** The fixed projector attains the upper leakage bound. A schedule that corrects every
  final surviving direction at every earlier step attains the lower bound when rank is at least
  half the out-of-band dimension.
- **H8b:** At 50 evaluations, changing projectors reduces leakage at rank 128 in all three bands
  at identical population loss. Check whether the intermediate-band comparison to E6 clean
  prediction reverses for raw samples.
- **H8c:** In the widest band at rank 128, more DDIM evaluations increase total error for the
  fixed projector and decrease it for the schedule that attains the lower bound.

## Changes before any full EEG run

- **Settings, fixed 22 December, 18:40.** 5,000 steps at batch 128 on a Colab A100, for every run. We first planned
  to use a laptop with smaller patches dropped, and stopped after one run when the A100 became available.
- **Link to E5-E6.** The Gaussian theory gives H2 a sharper form that E2 can test: clean should win on every
  metric in the 8-13 Hz band, while at 4-40 Hz velocity may match the in-band signal better although it leaks more.

- Detectability now compares generated trials with trials of the *training* subjects (reference: two disjoint
  sets of real training trials). In a 200-step code check, real validation against real test subjects scored
  0.98, because the classifier recognised the people, so the metric could not show generation errors.
- **E9, width ablation, added at the same time.** Before writing it we had seen only clean-prediction pilots at
  4-40 Hz: three 500-step speed tests and one 4,000-step laptop run (patch 32). In the pilots, clean prediction at
  patch 32 stopped improving early. E7 suggests a reason: 99 % of a 32-sample patch's energy needs about 20 temporal
  directions at 4-40 Hz, so about 20 x 22 channels = 440 numbers per token, more than the width of 256. At
  8-30 Hz it is about 308, at 8-13 Hz about 132, and for patches of 16 samples about 242. **H9:** clean prediction
  is limited by whether the *signal* fits through the token width. It should improve sharply when the width rises
  from 256 to 512 and 768 at 4-40 Hz, and do well at width 256 when the signal fits (8-13 Hz, patch 16, patch 4).
  Noise needs all 704 numbers, so eps should gain less at 512 than at 768.

## Outcomes (test subjects, 50 steps, 3 seeds)

| | Outcome |
|---|---|
| H0 | Supported. |
| H1 | Partly. The gap between velocity and clean grows with patch length, but the order x < v < eps holds only at patch 32. At patch 4 velocity leaks ten times less than clean. |
| H2 | Supported for leaked energy per dimension (v - x: 0.34, 0.56, 0.67; eps far above both). The sharper form failed: at 8-13 Hz clean has the lower loss and leak, but velocity has a slightly lower spectral distance. |
| H3 | Supported. With the U-Net clean and velocity leak the same (1.3 %) and noise 5 %. |
| H4 | Not supported. At 5 steps the in-band error of clean prediction is worse than that of velocity in both patch-32 models. |
| H9 | Supported. Clean prediction's loss falls from 2.83 to 0.71 at width 512; noise prediction needs 768. Not foreseen: velocity is then clearly best. |

**E10, added after seeing E1-E9.** The noise losses at patch 16 / width 256 and patch 32 / width 512 were almost equal, and
both have 73 % of the numbers they need. E10 computes the smallest possible extra loss from the patch covariance and the width.
It has no parameter fitted to the models, but it was derived after seeing the results, so it is an explanation and not a test.

## E11 and E12: longer training and a decoding test

Written on 22 December at 20:33, after E1-E10 and before either experiment was run. Both use patch 32 at 4-40 Hz with
token widths 256 and 768, the three targets, 20,000 steps instead of 5,000, and otherwise the settings of E1.
Seeds 0, 1, 2 in that order; if time runs out we report the seeds that finished and say so.

- **H11 (longer training).** The limits in E10 come from the width, not from training length. So at width 256 the
  validation loss of noise prediction stays above 8.6 and that of clean prediction above 2.4 (the E10 floors), and the
  order of the targets in the results table does not change: at width 256 clean prediction leaks least and velocity
  has the lowest spectral distance; at width 768 velocity is best on leakage, spectral distance and detectability.
- **E12 (decoding).** A standard left- versus right-fist decoder (common spatial patterns, 8-30 Hz, linear discriminant
  analysis) is trained on the 1,000 generated trials of a run and tested on real test subjects. Trained on 1,000 real
  training trials it scores 0.617 (four random subsets: 0.616 to 0.645; all 6,238 trials: 0.634; shuffled labels: 0.476).
  **H12:** noise prediction at width 256 gives chance (0.5); velocity at width 768 is highest and within 0.03 of the
  real-data value. Differences below about 0.03 are within the noise of this test.

### Outcomes of E11 and E12 (3 seeds, test subjects, 50 sampling steps)

- **H11: supported at width 256, not at width 768.** Losses at width 256: noise 8.69, clean 2.83, both above the floors. Clean
  still leaks least and velocity still has the lowest spectral distance (noise now leaks a smaller share than velocity). At width 768 velocity keeps the lowest leakage and spectral distance, but noise
  prediction has the best detectability (0.862 against 0.910). Clean prediction overfits (validation loss 0.70 near step 8,000, 0.73 at the end).
- **H12: first part supported, second not.** Noise prediction at width 256 is at chance (0.505). At width 768 velocity (0.635) is within
  0.03 of real data but not highest: clean 0.639, noise 0.635.
- This weakens the note under H9: velocity's clear lead at width 768 holds after 5,000 steps, not after 20,000.
