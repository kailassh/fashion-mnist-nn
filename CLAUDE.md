# CLAUDE.md — Project Context for Claude Code

## Project Overview
Fashion-MNIST neural network built from scratch. A learning project that progresses through:
1. NumPy-only implementation (src/nn_from_scratch.py) — DONE
2. PyTorch rebuild (src/nn_pytorch.py) — DONE
3. FastAPI web app (app/) — TODO
4. Deployment to Render/HF Spaces — TODO

## Architecture
- Input: 784 (28×28 flattened grayscale pixels)
- Hidden: 128 neurons, ReLU activation, He initialization
- Output: 10 neurons, Softmax activation
- Loss: Cross-entropy
- Optimizer: Mini-batch gradient descent (batch_size=64, lr=0.1)
- Test accuracy: ~88%

## Matrix Convention
NumPy version (nn_from_scratch.py): each COLUMN is one sample, X has shape
(features, num_samples). This lets us write Z = W @ X + b cleanly.

PyTorch version (nn_pytorch.py): each ROW is one sample (the standard layout),
X has shape (num_samples, features). nn.Linear computes Z = X @ W.T + b. No
transpose is applied, and labels stay as int class indices (no one-hot), since
nn.CrossEntropyLoss expects raw logits + integer targets.

## Key Files
- `src/nn_from_scratch.py` — Complete NumPy NN: data loading, forward pass, backprop, training loop
- `src/nn_pytorch.py` — PyTorch port (same architecture; same raw gzip loading, no torchvision). Comments map each line back to the NumPy code.
- `models/model_weights.npz` — Trained NumPy weights (W1, b1, W2, b2)
- `models/model_pytorch.pt` — Trained PyTorch state_dict
- `data/` — Fashion-MNIST .gz files (auto-downloaded from GitHub on first run)

## Environment Setup
This project uses a virtual environment (`.venv/`) built on Homebrew Python.
macOS only ships `python3` (the Apple/Xcode stub) — there is no bare `python`,
and installing packages into system Python is blocked. The venv solves both.

```bash
# One-time setup (Homebrew Python 3.14)
/opt/homebrew/bin/python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip numpy torch

# Activate the venv (then plain `python` works)
source .venv/bin/activate
```

## Commands
All commands assume the venv is activated (`source .venv/bin/activate`).
Without activating, use `.venv/bin/python` instead of `python`.

```bash
# Train the NumPy model
python src/nn_from_scratch.py

# Train the PyTorch model
python src/nn_pytorch.py

# (Later) Run the web app
python app/server.py
```

## Dependencies
- Python 3.10+ (currently Homebrew Python 3.14 in `.venv/`)
- NumPy (Phase 1)
- PyTorch (Phase 2)
- FastAPI + uvicorn (Phase 3)
