# MNIST: one `Network` class for many network variants

A small feed-forward network ([784, N, 10], NumPy only, mini-batch SGD, backpropagation
in the style of Nielsen's *Neural Networks and Deep Learning*) used to compare activation
functions and loss functions on MNIST.

The project originally had ten near-identical `network_*.py` files (sigmoid, tanh, hybrid,
tanh with -1/1 targets, softmax, dropout, L2, Optuna version, ...). This repository
replaces them with **one class** whose variants are selected by parameters, so every change
(timing, decay, callbacks, ...) is made in exactly one place.

## Architecture

```
mnist_loader.py        loads MNIST (unchanged from the original project)
        |
mnist_logic.py         Network class + activation functions + test report
        |
mnist_start_plot.py    defines experiments, trains (optionally in parallel),
                       prints tables, draws plots and confusion matrices
mnist_gradcheck.py     numerical check of backpropagation for every variant
```

**What a network variant is made of** (constructor of `mnist_logic.Network`):

| Parameter | Values | Meaning |
|---|---|---|
| `hidden` | `"sigmoid"`, `"tanh"` | activation of the hidden layer |
| `output` | `"sigmoid"`, `"tanh"`, `"softmax"` | activation of the output layer |
| `loss` | `"quadratic"`, `"cross_entropy"` | cost function (output/loss pairs without a derived formula are rejected) |
| `targets` | `"01"`, `"pm1"` | labels 0/1, or -1/1 (only with a `tanh` output) |
| `dropout` | `0.0` ... `<1` | share of hidden neurons switched off during training |

**What belongs to training** (arguments of `Network.SGD`): `decay` (step size
`eta / (1 + decay * epoch)`), `lmbda` (L2 regularisation), `patience` (early stopping on
validation), `epoch_callback` (called after every epoch, e.g. for Optuna pruning).

Notes:

- Weights are initialised as `randn / sqrt(n_in)`; without this `tanh` saturates and does not train.
- `test_data` passed to `SGD` is the **validation** set. The real test set is evaluated
  exactly once after training (`report_on_test`) and is never used to choose parameters.
- Backpropagation is still computed per example (not vectorised yet). The new class was
  checked to reproduce the old separate files bit for bit with the same seed.

## Files

| File | Purpose |
|---|---|
| `mnist_loader.py` | Loads `data/mnist.pkl.gz` and returns training (one-hot labels), validation and test data (digit labels). |
| `mnist_logic.py` | The `Network` class (feedforward, SGD, backprop, dropout, L2, early stopping, timing), activation functions, and `report_on_test` (accuracy, error count, 95 % interval, confusion matrix). |
| `mnist_start_plot.py` | Experiment definitions (`six`, `best`, `l2`, `dropout`, `batch`), training with several seeds and parallel processes, summary tables, learning curves, confusion matrices. |
| `mnist_gradcheck.py` | Compares analytic gradients with numerical ones for all supported hidden/output/loss/target combinations (differences should be about 1e-10). |
| `six_results.json` | Raw results of the `six` experiment (curves, test report, timings). Plots can be redrawn from it without training. |
| `six_curves.png` | Accuracy per epoch (validation solid, train dashed), train-validation gap, and costs for the six networks. |
| `six_confusion.png` / `six_confusion.pdf` | Confusion matrices on the test set for all six networks on one sheet. |

## Usage

```
python mnist_gradcheck.py                        # check backpropagation
python mnist_start_plot.py six --epochs 30       # six networks, 30 hidden neurons
python mnist_start_plot.py best --seeds 3 --workers 3
python mnist_start_plot.py six --from-json six_results.json   # redraw plots only
```

Experiments: `six`, `best` (configuration found by Optuna), `l2`, `dropout`, `batch`.
Options: `--epochs`, `--hidden`, `--batch`, `--seeds`, `--workers`, `--no-show`, `--from-json`.

Requirements: Python 3, NumPy, Matplotlib. MNIST must be available as
`data/mnist.pkl.gz` (one level above the folder with the scripts); the data is not part of
this repository.

## Results of the `six` experiment

30 epochs, 30 hidden neurons, mini-batch 10, seed 1. Step size decays as
`eta / (1 + 0.1 * epoch)` (sigmoid: constant step). Test: 10 000 images, 95 % interval.

| Network | Hidden / output | Loss | eta | Validation % | Test % | Train % |
|---|---|---|---|---|---|---|
| sigmoid | sigmoid / sigmoid | quadratic | 3.0 | 96.19 | 96.02 ± 0.38 | 98.34 |
| tanh | tanh / tanh | quadratic | 0.1 | 94.57 | 93.77 ± 0.47 | 94.94 |
| hybrid | tanh / sigmoid | quadratic | 0.3 | 96.17 | 95.70 ± 0.40 | 97.60 |
| tanh_pm | tanh / tanh, targets -1/1 | quadratic | 0.1 | 96.09 | 96.07 ± 0.38 | 98.04 |
| softmax_mse | tanh / softmax | quadratic | 0.5 | 96.17 | 95.87 ± 0.39 | 99.24 |
| softmax_ce | tanh / softmax | cross-entropy | 0.05 | 96.48 | 96.14 ± 0.38 | 98.88 |

- Plain `tanh` lags by about 1.5-2 percentage points: its output range (-1, 1) does not match
  the 0/1 labels. With -1/1 labels (`tanh_pm`), or a sigmoid/softmax output, it catches up.
- The other five networks are within the noise of a single run (differences below about
  0.4 pp are not significant).

![Learning curves](six_curves.png)

![Confusion matrices](six_confusion.png)
