# Archived Gaussian mixture results

These files come from the original experiment archive. Open [the plotting notebook](../../notebooks/paper_figures.ipynb) for the corresponding figures and [the sampling notebook](../../notebooks/Gaussian_mixture.ipynb) for a fresh run.

- [results.json](results.json) holds the drift, class probabilities, calibration and full-path minimum tests at 1,000 steps. [results_finer.json](results_finer.json) holds the finer full-path tests. The `u_w4.npy` and `u_fine_w4.npy` arrays contain 800 and 799 transformed minima at weight 4.
- [Coarse grid](results_minlaw_stopped_T1000_ug.json), [fine grid without guidance](results_minlaw_stopped_T4000_u.json) and [fine grid with guidance](results_minlaw_stopped_T4000_g.json) give the tests at the first crossing of three upper levels. The `old` entries use a final-confidence filter. The `new` entries report the first-crossing results and censored shares. For latent labels, the weighted test uses an approximate effective sample size.
- [Grid correction](results_minlaw_bgk_T1000.json) records the KS distance, nominal p-value and path count at 1,000 steps with an upper level of 0.5. The correction lowers the observed minimum by 0.5826 times the square root of the clock increment at the minimum.
- `bessel_look.npz` contains four pairs of 1,000 × 400 arrays. Each pair stores class probabilities and clock increments for one of the weights 0, 1, 2 and 4.

The original simulations did not include the intermediate `unguided.npz` in the archive. Section 1 of the sampling notebook creates it. Fresh simulations can differ from these archived measurements.
