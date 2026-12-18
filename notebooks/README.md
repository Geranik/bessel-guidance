# Notebooks

For a quick tour, open [paper_figures.ipynb](paper_figures.ipynb). It rebuilds the plots from saved measurements and fits the mixture for the digit examples. [Gaussian_mixture.ipynb](Gaussian_mixture.ipynb) runs the CPU simulations, tests the first-crossing minimum, applies the grid correction and compares the results with the archive. Both have saved local outputs.

## Training and evaluation

| Where to look | [MNIST](MNIST.ipynb) | [Fashion-MNIST](Fashion_MNIST.ipynb) |
| --- | --- | --- |
| Data, models and sampling | Sections 1–6 | Sections 1–6 |
| Confidence, drift, minima and sample grids | Sections 7–9 | Sections 7–9 |
| Clipping and classifier fine-tuning | Sections 10–11 | — |
| Temperature calibration and guidance effects | Sections 12–13 | Sections 10–12 |
| Independent evaluation, calibration error and compute | Sections 14–16 | — |
| Gaussian mixture experiments | Sections 17–20 | — |

The English training notebooks preserve the saved outputs from Colab, including the original runtime paths and warnings. The setup cells now locate the repository, read local checkpoints and write new files under `runs/`. No personal Drive mount is required. The plots and text outputs describe the original runs. If you change a setting, rerun the relevant cells before interpreting the results.

The two MNIST configurations share the same model and measurement code. The checked-in MNIST notebook shows run 2. The [run 1 results](../results/mnist_run1/results_trained.json) are a separate baseline. Fashion-MNIST includes the training logs for the denoiser and classifier.

MNIST section 17 contains the original transfer experiment. Section 17.1 is a separate executed run of the bootstrap version, with its own mixture fits and continuations. It runs independently of the neural network cells. See the [replication notes](../results/replications/) before comparing a local result with the archived tables.

MNIST section 20 reads the [grid and detector repeats](../results/replications/README.md#grid-and-detector-checks). It shows the saved errors and paired intervals without running the simulations again.
