# Machine learning coursework

Two notebooks from my MSc Robotics and AI at the University of Glasgow (2025–2026). Both focus on evaluating models honestly rather than chasing a headline number.

| Notebook | What it shows | Key result |
|---|---|---|
| [`cnn_vs_dense_fashion_mnist.ipynb`](cnn_vs_dense_fashion_mnist.ipynb) | PyTorch CNN vs a dense network with matched parameter counts per layer, each trained 5 times on Fashion-MNIST, with a significance test | CNN **79.7% ± 0.7%** vs dense **43.8% ± 3.6%** accuracy; t = 22.2, p < 0.001 |
| [`leakage_ridge_regression_world_happiness.ipynb`](leakage_ridge_regression_world_happiness.ipynb) | Spotting target leakage behind a "perfect" R² = 1.00, removing it, and rebuilding a cross-validated Ridge model | Realistic **R² = 0.753**, RMSE 3.78 years on unseen test data |

## Notes

- **CNN vs dense:** the dense network's first layer maps 784 pixels to a single neuron so its parameter count stays close to the CNN's. That bottleneck explains most of the accuracy gap; the CNN keeps spatial information through weight sharing at a fraction of the parameters.
- **Leakage:** columns such as `Explained by: ...` and the confidence-interval whiskers are calculated from the scores themselves. Keeping them made the first model look perfect while being useless for real prediction.

## Running

```bash
pip install -r requirements.txt
jupyter notebook
```

- Fashion-MNIST downloads automatically through `torchvision`. A GPU helps but is not required.
- For the regression notebook, download `world-happiness-report-2021.csv` (World Happiness Report 2021, available on Kaggle) into a `data/` folder.

Portfolio: https://bibid-biju-robotics.higgsfield.app
