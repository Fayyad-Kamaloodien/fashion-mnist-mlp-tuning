# Fashion-MNIST: Neural Network Tuning and Overfitting Analysis

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

A multi-layer perceptron in PyTorch that classifies clothing images, plus a controlled 27-run hyperparameter search to find which settings actually improve it, and why.

**Highlights**
- Beat a baseline network with a systematic grid search over learning rate, network width and dropout.
- Confirmed the gain on the untouched test set and checked whether it was bigger than random noise.
- Cut overfitting by about 38%, measured by the gap between training and validation loss.

## Results

| Model | Validation accuracy | Test accuracy |
|---|---|---|
| Baseline (128-64, lr 0.001, no dropout) | 88.79% | 87.28% |
| Best (512-256, lr 0.0003, dropout 0.2) | **89.48%** | **88.15%** |

- **Learning rate mattered most.** All 9 runs at 0.003 did worse than the baseline, because the updates overshoot instead of settling.
- **Dropout 0.2 helps, 0.4 is too much.** At 0.4 the model underfits: it often scores higher on validation than on training.
- **The bigger network needed dropout to pay off.** 512-256 with dropout 0.2 won, because dropout trims spare capacity instead of useful information.
- **Less overfitting.** The final gap between training and validation loss shrank from 0.111 to 0.070.
- **Honest about the size of the gain.** A 0.69-point improvement on 10,000 images is about two standard errors, and the test set confirmed it (+0.87 points).

![Validation accuracy for all 27 runs](figures/hyperparameter_heatmaps.png)

![Loss curves, baseline vs best](figures/loss_curves.png)

## Approach

1. **Data:** read the raw images with NumPy and PyTorch, split 50,000 / 10,000 for training and validation, and normalise with training statistics only.
2. **Baseline:** `Flatten → 128 ReLU → 64 ReLU → 10`, Adam (lr 0.001), batch size 64, 10 epochs.
3. **Grid search:** 27 runs over learning rate (0.0003, 0.001, 0.003), hidden sizes (128-64, 256-128, 512-256) and dropout (0.0, 0.2, 0.4).
4. **Analysis:** ranked results table, heatmaps, marginal effects, loss curves, confusion matrix, and a single final check on the test set.

## Repository structure

```
├── fashion_mnist_mlp.ipynb   # all code, outputs and written analysis
├── report/
│   └── report.pdf            # 5-page report: design, results, discussion
├── figures/                  # plots exported from the notebook
└── requirements.txt          # packages needed
```

## Getting started

```
pip install -r requirements.txt
```

The dataset isn't included. Download Fashion-MNIST from [Kaggle](https://www.kaggle.com/datasets/zalando-research/fashionmnist) and put the files in a `data/` folder next to the notebook. Either the original idx files or the Kaggle CSVs work, but the reported numbers come from the idx files.

Then open `fashion_mnist_mlp.ipynb` and run all cells. The full run takes about 20 to 25 minutes on a laptop CPU (a GPU is used automatically if present). Everything is seeded (`SEED = 2042`), so the results reproduce.

## Built with

Python, PyTorch, NumPy, pandas, Matplotlib, Jupyter

## Acknowledgements

- Coursework for CSC2042S (Machine Learning), University of Cape Town, 2026. Published with the course convenor's permission.
- Dataset: Fashion-MNIST by Zalando Research.
