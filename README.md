# Tuning a Neural Network for Fashion-MNIST

A multi-layer perceptron (MLP) in PyTorch that classifies clothing images, plus a 27-run hyperparameter search to find out which settings actually improve it and why.

Done for CSC2042S (Machine Learning) at the University of Cape Town, 2026.

## The problem

Fashion-MNIST has 70,000 small grayscale images of 10 kinds of clothing (shirts, trainers, bags and so on). The goal was to build a baseline network, beat it by tuning hyperparameters in a controlled way, and explain the results, including overfitting.

## What I did

- Loaded the raw data with NumPy and PyTorch, split the 60,000 training images into 50,000 for training and 10,000 for validation, and normalised using the training images only.
- Built a baseline MLP: `Flatten → 128 ReLU → 64 ReLU → 10`, trained with Adam (learning rate 0.001), batch size 64, for 10 epochs.
- Ran a full grid search over 3 hyperparameters, 27 runs in total:
  - **Learning rate:** 0.0003, 0.001, 0.003
  - **Hidden layer sizes:** 128-64, 256-128, 512-256
  - **Dropout:** 0.0, 0.2, 0.4
- Analysed the results with tables, heatmaps, loss curves and a confusion matrix, then checked the best model once on the untouched test set.

## Results

| Model | Validation accuracy | Test accuracy |
|---|---|---|
| Baseline (128-64, lr 0.001, no dropout) | 88.79% | 87.28% |
| Best (512-256, lr 0.0003, dropout 0.2) | 89.48% | 88.15% |

- **Learning rate mattered most.** All 9 runs at 0.003 did worse than the baseline, because the updates overshoot instead of settling.
- **Dropout 0.2 helps, 0.4 is too much.** At 0.4 the model underfits: it often scores higher on validation than on training.
- **The bigger network needed dropout to pay off.** 512-256 with dropout 0.2 won, because dropout trims spare capacity instead of useful information.
- **Less overfitting.** The gap between training and validation loss shrank from 0.111 to 0.070 (about 38% smaller).
- **Honest about the size of the gain.** A 0.69-point improvement on 10,000 images is about two standard errors, and the test set confirmed it (+0.87 points).

![Validation accuracy for all 27 runs](figures/hyperparameter_heatmaps.png)

![Loss curves, baseline vs best](figures/loss_curves.png)

## Tools

Python, PyTorch, NumPy, pandas, Matplotlib, Jupyter

## Files

- `fashion_mnist_mlp.ipynb`: all the code, outputs and written analysis
- `report.pdf`: the 5-page write-up (design decisions, results, discussion)
- `figures/`: plots taken from the notebook

## Running it

```
pip install torch numpy pandas matplotlib jupyter
```

The dataset isn't included. Download Fashion-MNIST from [Kaggle](https://www.kaggle.com/datasets/zalando-research/fashionmnist) and put the files in a `data/` folder next to the notebook. Either the original idx files or the Kaggle CSVs work, but the reported numbers come from the idx files.

Then open `fashion_mnist_mlp.ipynb` and run all cells. The full run takes about 20 to 25 minutes on a laptop CPU. Everything is seeded (`SEED = 2042`), so the numbers come out the same.
