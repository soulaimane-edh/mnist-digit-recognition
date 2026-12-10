# Handwritten Digit Recognition and Geometric Robustness

A JAX project investigating handwritten digit recognition on MNIST, model errors, and sensitivity to translation. The project compares simple baselines, a linear softmax classifier, multilayer perceptrons (MLPs), and convolutional neural networks (CNNs), including training with random shifts.

## Project contents

- `Ed-dahmani.ipynb` — complete experiment, analyses and webcam demonstration.
- `Handwritten-Digits.pdf` — presentation of the project and results.
- `requirements.txt` — Python packages used by the notebook.

## Data and method

MNIST contains 60,000 original training images and 10,000 test images. The original training set is split into 50,000 training and 10,000 validation examples. Images are 28 × 28 grayscale pixels, normalized to [0, 1]. The notebook downloads the dataset automatically.

The notebook examines nearest-class-mean and linear classifiers, an MLP configuration sweep with repeated runs, confusion matrices and prediction confidence. It studies fixed pixel permutation and rightward translations, then trains MLP and CNN models using randomly translated images. An optional webcam example illustrates the preprocessing needed for a real image.

## Selected results

These are the saved results from the submitted notebook. The test scores are on the original MNIST test set; shift scores are on validation images shifted right by four pixels.

| Model | Test accuracy | Validation accuracy at +4 px |
|---|---:|---:|
| Nearest class mean | 82.08% | 21.52% |
| Linear softmax | 92.09% | 24.59% |
| MLP | 98.02% | 37.95% |
| MLP + translations | 98.61% | 81.65% |
| CNN | 98.95% | 68.71% |
| CNN + translations | 99.30% | 94.13% |

Results can vary between runs and environments. A single rightward-shift experiment or one webcam image does not establish robustness to all transformations or real-world conditions.

## Run the notebook

Google Colab is the simplest route: upload `Ed-dahmani.ipynb`, select a GPU runtime if available, and run the cells in order. The first cell installs Yax; the webcam demonstration requires browser camera permission and Colab-specific APIs. It is interactive and can be skipped if a webcam is unavailable.

For local Jupyter, create an environment and install `requirements.txt`, then start `jupyter lab` and open the notebook. JAX GPU support requires an appropriate platform-specific installation; the requirements below do not configure CUDA automatically. The Colab webcam capture cell does not run unchanged in local Jupyter.

The notebook downloads MNIST into `data/` and writes training artifacts to `out/`. Training the configuration sweep and CNNs may take substantial time. The notebook includes saved outputs from prior runs; section 7.4's top-two probability figure needs to be executed in the current kernel before its results can be inspected.

## Limitations

Rightward shifts cover only one transformation direction; augmented models were not all compared across multiple seeds. The webcam results are qualitative rather than a benchmark. Softmax scores should not be interpreted as guaranteed calibrated probabilities.

## Author

Soulaimane ED-DAHMANI — Université de Strasbourg, Project 1.
