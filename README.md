# Shared Representations for Efficient Neural Contextual Bandits

This project independently reconstructs the NeuralBandit algorithms from [Allesiardo, Féraud, and Bouneffouf (2014)](https://arxiv.org/abs/1409.8191) and compares independent reward networks with a shared encoder and action-specific heads. Experiments use UCI Forest Cover Type in unchanged and cyclically changing-label conditions.

**Status:** the original reproduction code and main experiments ran, but the published stationary NeuralBandit2/3 accuracy was not matched. The proposed architecture and a capped-update ablation were evaluated. See the reports and limitations below; this reconstruction is not the original authors' code.

## Project folders

- [`reproduce/`](reproduce/): NeuralBandit1/2/3 reproduction, comparison baselines, data preparation, and original-method assumptions.
- [`shared_bandit/`](shared_bandit/): proposed shared-encoder methods, optional capped updates, independent capped baselines, tests, and held-out evaluation.
- [`shared_bandit/reported_results/`](shared_bandit/reported_results/): compact summaries and protocol information; generated datasets, checkpoints, and full per-decision outputs are excluded from Git.

## Setup

Python 3.12 is recommended. From the project root:

```bash
python -m venv .venv
```

Activate on Windows PowerShell with `.\.venv\Scripts\Activate.ps1`, or on macOS/Linux with `source .venv/bin/activate`. Then:

```bash
python -m pip install -r reproduce/requirements.txt
cd shared_bandit
python -m unittest -v
python prepare_holdout.py
```

The last command downloads and checksum-verifies the public UCI Covertype archive and writes a fixed, class-stratified 80/20 split to `shared_bandit/data/holdout.npz`. Quantile boundaries for the 94 input features are fit on training locations only. No dataset is distributed in this repository.

## Reproduce the held-out comparison

From `shared_bandit/`:

```bash
python holdout.py --conditions stationary --seeds 13 14 15 16 17 --rounds 2000000 --workers 4 --output results/holdout
python holdout.py --conditions drift --seeds 13 14 15 16 17 --rounds 2000000 --workers 4 --output results/holdout
python summarize_holdout.py
```

These commands train capped independent NeuralBandit2 and the capped shared-encoder committee on the same training locations. The fixed test locations never update the model. Accuracy is the exact expectation under the frozen EXP3 configuration probabilities and epsilon-greedy action policy, including exploration; this avoids additional sampling noise. For drift, labels rotate every 500,000 decisions and the frozen model is tested under the last training period's mapping. This measures final performance after three shifts, not the speed of adaptation.

The five seeds vary initialization, ordering, and decisions, but **not the data split**. Prior model and cap choices were informed by experiments on the full dataset, including locations later assigned to the test set. Therefore this held-out comparison prevents example-level training on test locations in these runs, but it is not a completely untouched model-selection test. Repeating across new splits/datasets is future work.

See [`shared_bandit/README.md`](shared_bandit/README.md) for the other experiments and [`reproduce/REPRODUCTION.md`](reproduce/REPRODUCTION.md) for ambiguities in the source paper and reconstruction choices.
