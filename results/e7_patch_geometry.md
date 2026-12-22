# E7 · How band-limited energy concentrates inside a patch

Every contiguous patch tested here has full algebraic rank under band-projected white noise. The
energy can still be highly concentrated. For a 32-sample patch at 8–13 Hz, six directions retain 99%
of the energy. The corresponding counts are 14 at 8–30 Hz, 20 at 4–40 Hz, and 32 in white noise.

![Effective rank fraction and rank for 99 percent of energy, by patch length and band.](../figures/e7_patch_geometry.png)

## Method

We start with white noise over a 512-sample trial and apply the repository's exact FFT band mask.
The trial covariance is the band projector. To obtain the covariance inside a contiguous patch of
length `p`, we select the corresponding `p` rows of the active orthonormal Fourier basis and
multiply the resulting matrix by its conjugate transpose. Every patch location has the same
spectrum because the full-trial covariance is circulant. [E7 analysis plan](../HYPOTHESES.md#e7-follow-up-geometry-of-local-eeg-patches)

The patch basis has one column per active positive or negative frequency. Up to scaling each
column by a nonzero phase, its rows contain successive powers of distinct Fourier roots.
The Vandermonde rank is therefore the smaller of the patch length and the number of active
frequencies. For energy statistics we use squared singular values of the patch basis. The
participation ratio is the square of their sum divided by the sum of their squares. It equals
`p` for equal eigenvalues and falls toward one as energy concentrates in a single direction.

## Results

| Band | Global support | Exact patch rank at length 32 | Effective rank fraction | Rank for 99% energy | Energy discarded at rank 16 |
|---|---:|---:|---:|---:|---:|
| 8–13 Hz | 42 / 512 | 32 | 11.4% | 6 | < 0.01% |
| 8–30 Hz | 178 / 512 | 32 | 38.1% | 14 | 0.016% |
| 4–40 Hz | 290 / 512 | 32 | 59.8% | 20 | 12.2% |
| White noise | 512 / 512 | 32 | 100% | 32 | 50.0% |

Both predictions held. Global occupancy understates the algebraic rank fraction of every tested
patch. At 8–13 Hz the effective rank fraction decreases from 41.9% at length 4 to 11.4% at length
32. This is a change in concentration across directions. Exact rank remains equal to patch length.
See the [CSV](e7_patch_geometry.csv) for all 12 band and patch-length conditions.

The calculation describes temporal geometry under white excitation. Real EEG can redistribute
energy within the band and correlate channels. The transformer also mixes information across
patches. As a result, these values characterize the band mask and patch length, while learned
embedding rank and EEG generation quality require separate measurements.

Run `python scripts/run_gaussian_followups.py` to regenerate the CSV and
`python scripts/make_figures.py` to regenerate the figure.
