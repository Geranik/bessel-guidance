# Trained models

| Directory | Data | U-Net base width | DDPM epochs | Clip the clean-image prediction |
| --- | --- | ---: | ---: | --- |
| [mnist_run1](mnist_run1/) | MNIST | 32 | 20 | Yes |
| [mnist_run2](mnist_run2/) | MNIST | 64 | 40 | No |
| [fashion_mnist](fashion_mnist/) | Fashion-MNIST | 64 | 40 | No |

Each directory has a denoiser (`ddpm_cosine_T300.pt`) and a classifier for noisy images (`noisy_clf_cosine_T300.pt`). The cosine noise schedule has 300 steps. Select the correct directory even when model shapes match.

MNIST run 2 also contains `clf_model_law.pt`, a copy of the noisy classifier fine-tuned on sampler outcomes, and `judge_cnn.pt`, an independent network trained on clean digits. MNIST run 2 and Fashion-MNIST each have a `tau_calibration.pt` tensor of 30 temperatures, one per ten noise levels.

The base models and clean-digit evaluator load from their saved state dictionaries by default. The fine-tuning and calibration cells produce new copies in the run directory. The archives contain weights and temperatures only. Optimizer states and training progress are not included.
