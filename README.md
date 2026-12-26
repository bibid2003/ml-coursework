# Machine learning notebooks

Two coursework notebooks from my MSc Robotics and AI at the University of Glasgow (2025–2026), plus a personal reinforcement learning project. All three focus on evaluating models honestly rather than chasing a headline number.

| Notebook | What it shows | Key result |
|---|---|---|
| [`cnn_vs_dense_fashion_mnist.ipynb`](cnn_vs_dense_fashion_mnist.ipynb) | PyTorch CNN vs a dense network with matched parameter counts per layer, each trained 5 times on Fashion-MNIST, with a significance test | CNN **79.7% ± 0.7%** vs dense **43.8% ± 3.6%** accuracy; t = 22.2, p < 0.001 |
| [`leakage_ridge_regression_world_happiness.ipynb`](leakage_ridge_regression_world_happiness.ipynb) | Spotting target leakage behind a "perfect" R² = 1.00, removing it, and rebuilding a cross-validated Ridge model | Realistic **R² = 0.753**, RMSE 3.78 years on unseen test data |
| [`ppo_fault_tolerant_pendulum.ipynb`](ppo_fault_tolerant_pendulum.ipynb) (personal project) | PPO in PyTorch compared with a tuned classical controller on a pendulum whose motor loses strength; 5 seeds per PPO version | At half torque, training with random faults raised success from **28% ± 35%** to **100%**; at 30% torque the classical controller still won, **97%** vs **43% ± 22%** |

## Notes

- **CNN vs dense:** the dense network's first layer maps 784 pixels to a single neuron so its parameter count stays close to the CNN's. That bottleneck explains most of the accuracy gap; the CNN keeps spatial information through weight sharing at a fraction of the parameters.
- **Leakage:** columns such as `Explained by: ...` and the confidence-interval whiskers are calculated from the scores themselves. Keeping them made the first model look perfect while being useless for real prediction.
- **PPO:** both PPO versions use the same algorithm and training budget, so the difference comes from the faults seen in training. The classical controller uses the exact pendulum equations, which PPO has to learn.

## Running

```bash
pip install -r requirements.txt
jupyter notebook
```

- Fashion-MNIST downloads automatically through `torchvision`. A GPU helps but is not required.
- For the regression notebook, download `world-happiness-report-2021.csv` (World Happiness Report 2021, available on Kaggle) into a `data/` folder.
- The PPO notebook needs no data and no GPU. It takes about 5 minutes on a CPU.

Portfolio: https://bibid-biju-robotics.higgsfield.app
