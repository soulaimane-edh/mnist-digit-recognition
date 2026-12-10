# Handwritten Digit Recognition & Robustness

**From simple baselines to convolutional neural networks: an experimental study of MNIST classification and translation robustness with JAX.**

[Explore the notebook](Ed-dahmani.ipynb) · [View the presentation](Handwritten-Digits.pdf) · [Setup](#getting-started) · [Results](#results)

**Python · JAX · Optax · Yax · OpenCV**  
Academic project · Université de Strasbourg

---

## At a glance

|  | Result |
|---|---|
| Dataset | MNIST · 70,000 grayscale images · 10 classes |
| Data split | 50,000 training · 10,000 validation · 10,000 test |
| Best original-test result | **99.30%** · CNN trained with translations |
| Robustness challenge | **37.95% → 94.13%** at a 4-pixel rightward shift, comparing the original MLP and shift-trained CNN on validation data |

## The question

A model can score highly on centered images, yet fail when a digit moves. This project investigates how model architecture and data augmentation affect recognition, error patterns and sensitivity to geometric changes.

## Experimental workflow

1. **Prepare the data:** decode MNIST, normalize pixels and create reproducible training/validation splits.
2. **Establish references:** random and majority predictions, nearest class mean, then linear softmax.
3. **Train and compare MLPs:** explore 12 configurations, repeat the selected configuration and inspect confusion matrices and prediction confidence.
4. **Probe geometry:** retrain with a fixed pixel permutation; evaluate rightward shifts from 0 to 4 pixels.
5. **Improve robustness:** train MLP and CNN models on randomly translated images, then compare against their original counterparts.
6. **Test a real input:** capture and preprocess a webcam image before CNN inference.

```mermaid
flowchart LR
    A[MNIST images] --> B[Normalize and split]
    B --> C[Baselines and MLP]
    C --> D[Errors and shifts]
    D --> E[Augmented MLP and CNN]
    E --> F[Test and webcam]
```

## Results

The table combines **two distinct evaluations**: the official test set for centered images, and the validation set for a four-pixel rightward shift.

| Model | Original test accuracy | Validation accuracy: +4 px |
|:--|--:|--:|
| Nearest class mean | 82.08% | 21.52% |
| Linear softmax | 92.09% | 24.59% |
| MLP | 98.02% | 37.95% |
| MLP + translations | 98.61% | 81.65% |
| CNN | 98.95% | 68.71% |
| **CNN + translations** | **99.30%** | **94.13%** |

The shift-trained MLP improves by **43.70 percentage points** over the original MLP at +4 pixels. The CNN with augmentation performs best in this experiment, but the result does not establish robustness to every shift or real-world condition.

## Inside the analysis

- **Model selection:** compare hidden-layer configurations, optimizers and learning rates; report three repetitions for the selected MLP.
- **Errors:** use confusion matrices and inspect digit pairs that are frequently confused.
- **Uncertainty:** compare the two largest softmax probabilities; a small margin indicates that the model's first two choices are close.
- **Pixel permutation:** retrain on a fixed permutation to investigate whether the MLP can learn with an arbitrary pixel order.
- **Webcam:** enhance contrast, select a foreground region and convert the captured image to a 28 × 28 input. This is a qualitative demonstration, not a benchmark.

## Explore the project

| File | Contents |
|:--|:--|
| [Ed-dahmani.ipynb](Ed-dahmani.ipynb) | Complete experiments, code, saved results and webcam demonstration |
| [Handwritten-Digits.pdf](Handwritten-Digits.pdf) | Project presentation and visual explanations |
| [requirements.txt](requirements.txt) | Python dependencies |

## Getting started

### Google Colab

1. Download the [notebook](Ed-dahmani.ipynb) and open it in Google Colab.
2. Select a GPU runtime if available and run the cells in order. The notebook installs Yax and downloads MNIST automatically.
3. The webcam section is optional and interactive; it requires camera permission. The top-two margin figure in section 7.4 must be run to display its output.

### Local Jupyter

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

Open `Ed-dahmani.ipynb` and run the cells in order. The local setup has **not been verified from a fresh environment**. Installing GPU-enabled JAX requires a platform-specific setup; the supplied requirements do not configure CUDA automatically. The Colab webcam capture cell does not run unchanged in local Jupyter.

Data are downloaded to `data/` and training artifacts are written to `out/`. The parameter sweep and CNN training can take substantial time. Results may vary across environments and training runs.

## Scope and limitations

- Robustness experiments evaluate **rightward shifts**, not all possible transformations.
- Augmented models have not all been repeated across multiple seeds.
- Softmax scores are not guaranteed to be calibrated; high confidence can accompany an incorrect prediction.
- Webcam observations are qualitative, without a large labeled real-world evaluation set.

## Author

**Soulaimane ED-DAHMANI**  
Université de Strasbourg · Project 1
