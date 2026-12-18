# Classifier guidance in diffusion models

**ML8504 · Data Synthesis** &nbsp; | &nbsp; [MNIST notebook](notebooks/MNIST.ipynb) &nbsp; · &nbsp; [Fashion-MNIST notebook](notebooks/Fashion_MNIST.ipynb)

How strongly should a classifier steer a diffusion model? We start from noise, ask for a particular digit or item of clothing and track the classifier's confidence at each step. We then check how often the finished image receives the requested label.

The two training notebooks include the original Colab outputs. The [figure notebook](notebooks/paper_figures.ipynb) redraws the plots from saved results. The [Gaussian mixture notebook](notebooks/Gaussian_mixture.ipynb) runs the sampling and minimum tests from scratch. You can read all four notebooks on GitHub.

## What changes as guidance gets stronger?

Each row in a grid requests one class. Each column is a different sample. Within a dataset, the three grids start from the same random seed.

| Dataset | Weight 1 | Weight 2 | Weight 4 |
| --- | :---: | :---: | :---: |
| [MNIST · run 2](results/mnist_run2/results_trained.json) | ![MNIST samples at weight 1](figures/mnist_run2/grid_w1.png) | ![MNIST samples at weight 2](figures/mnist_run2/grid_w2.png) | ![MNIST samples at weight 4](figures/mnist_run2/grid_w4.png) |
| [Fashion-MNIST](results/fashion_mnist/results_trained.json) | ![Fashion samples at weight 1](figures/fashion_mnist/grid_w1.png) | ![Fashion samples at weight 2](figures/fashion_mnist/grid_w2.png) | ![Fashion samples at weight 4](figures/fashion_mnist/grid_w4.png) |

We measured target matches on **800 generated images per weight**, separately from the grids above. The same classifier guided the sampler and assigned these labels.

| Run | Weight 1 | Weight 2 | Weight 4 |
| --- | ---: | ---: | ---: |
| [MNIST · run 1](results/mnist_run1/results_trained.json) | 506 | 677 | 762 |
| [MNIST · run 2](results/mnist_run2/results_trained.json) | 524 | 670 | 755 |
| [Fashion-MNIST](results/fashion_mnist/results_trained.json) | 248 | 393 | 587 |

The choice of evaluator matters. In a [separate MNIST comparison](results/mnist_run2/results_honest.json) with 500 images per weight, the guiding classifier counted 94.6% matches at weight 4. A second network trained on clean digits counted 78.6% on the same images.

## Does the effect depend on confidence?

![Drift by classifier confidence on MNIST and Fashion-MNIST](figures/paper/fig_drift_bins.png)

Each dot groups steps by the classifier's confidence before the update. A negative value means that the tracked probability fell on average over the next step. The two rightmost bins show this for every guidance weight in both datasets. [See how the plot was made](notebooks/paper_figures.ipynb).

## Run the notebooks

Clone the repository or download and unpack the full ZIP. From the repository root, create an environment with Python 3.10 or newer and a compatible PyTorch and torchvision pair.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab
```

Open a notebook in `notebooks/` and run its cells in order. For Colab, open the notebook, upload and unpack the full project in the runtime, and use `%cd` to enter the unpacked project directory before the first cell. The data loaders download the datasets on first use. A CUDA GPU is recommended for the full experiments.

- **For a quick look**, open the saved notebooks or [figures](figures/). In the two training notebooks, sections 1–9 cover the common experiments.
- **To use the trained models**, keep `USE_CHECKPOINTS = True`. Each session uses a fresh output folder under `runs/`. The later experiments still perform their own fine-tuning, temperature fitting and sampling.
- **To train from scratch**, set `USE_CHECKPOINTS = False` before running the first code cell. Start a new kernel for each run. The original Fashion-MNIST logs show training, while the original MNIST run loaded both base models.
- **To run the smaller MNIST baseline**, set `RUN = "mnist_run1"` in the MNIST notebook and run through section 9. The saved outputs in that notebook belong to run 2.

For the Gaussian mixture, the [original results](results/gaussian/) and the [local reruns](results/replications/) are separate. The code refits the mixture each time. Different numerical libraries can change the directions of PCA axes and hence the simulated paths, even with fixed seeds.

## Find an experiment

| Location | Contents |
| --- | --- |
| [Notebooks](notebooks/) | Executed notebooks and a guide to their sections |
| [Checkpoints](checkpoints/) | Three denoisers, three noisy classifiers, the fine-tuned classifier, the clean-digit evaluator and two sets of temperatures |
| [Source](src/) | Evaluation, plotting and Gaussian mixture code with a guide to script versions |
| [Results](results/) | Saved measurements and notes on how to read them |
| [Figures](figures/) | Original PNGs grouped by run and linked to their source cells |
