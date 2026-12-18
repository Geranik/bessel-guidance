# A Bessel Process View of Classifier Guidance in Diffusion Models

ML8504 Data Synthesis · Fall 2026

Suppose a diffusion model is drawing a 7. Halfway through sampling, the classifier gives the digit 7 a probability of 30%. How likely is that probability to drop below 10% before it reaches 90%?

This course project studies how the guidance weight changes that probability. We first consider a Gaussian mixture fitted to MNIST, where the class posterior is available analytically. We then examine how the predictions change when a trained classifier guides a diffusion model.

## Repository layout

| Directory | Contents |
| --- | --- |
| [notebooks](notebooks/) | Experiments with saved cell outputs |
| [src](src/) | Samplers, statistical tests and plotting scripts |
| [checkpoints](checkpoints/) | Trained models, grouped by dataset and run |
| [results](results/) | Numerical results used in the report |
| [figures](figures/) | Plots and sample images |

The repository currently contains the project structure. The experiment files and trained models are pending.
