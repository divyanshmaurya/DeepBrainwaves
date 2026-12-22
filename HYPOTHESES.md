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

## Changes before any full EEG run

- Detectability now compares generated trials with trials of the *training* subjects (reference: two disjoint
  sets of real training trials). In a 200-step code check, real validation against real test subjects scored
  0.98, because the classifier recognised the people, so the metric could not show generation errors.
