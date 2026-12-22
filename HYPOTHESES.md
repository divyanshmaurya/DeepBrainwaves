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

None yet.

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

## Changes before any full EEG run

- Detectability now compares generated trials with trials of the *training* subjects (reference: two disjoint
  sets of real training trials). In a 200-step code check, real validation against real test subjects scored
  0.98, because the classifier recognised the people, so the metric could not show generation errors.
