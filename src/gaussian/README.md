# Gaussian mixture experiments

The [notebook](../../notebooks/Gaussian_mixture.ipynb) provides the run order and writes to a new directory. For command-line use, set `MNIST_RAW` to the directory containing the two gzipped MNIST training files and run the scripts in a fresh working directory. The notebook can also download MNIST with torchvision.

| Script and arguments | Output |
| --- | --- |
| [meander_test.py](meander_test.py) | Original grid, drift, calibration and full-path diagnostics. Generates `unguided.npz` for the next tests. |
| [bessel_look.py](bessel_look.py) | Posterior and clock increments for the two-clock plot |
| [minlaw_stopped.py](minlaw_stopped.py) `1000 ug` | First crossings at 0.5, 0.9 and 0.99 |
| [minlaw_bgk.py](minlaw_bgk.py) | Same paths, with and without the adjustment to the observed minimum |
| [minlaw_stopped.py](minlaw_stopped.py) `4000 u` then `4000 g` | First crossings on the fine grid, unguided and guided |
| [finer.py](finer.py) | Full-path minimum diagnostic on the fine grid at weights 2 and 4 |
| [figs.py](figs.py) | Original plots of 25 paths, last changes of class, drift and the full-run minimum. Run after the original grid and finer grid scripts. |

The scripts share the original model by importing it. The notebook enables `CACHE_GUIDED=1` to reuse the simulated trajectories across tests for matching grids, weights, seeds and targets within a new run. Start with an empty working directory if the data, model or code changes.
