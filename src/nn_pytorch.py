"""
Fashion-MNIST Neural Network — PyTorch Rebuild
==============================================
Architecture: 784 → 128 (ReLU) → 10 (logits → CrossEntropyLoss)
Loss: Cross-Entropy
Optimizer: Mini-batch SGD (lr=0.1, batch_size=64)

This is a 1:1 port of `src/nn_from_scratch.py`. The math is identical;
PyTorch just does the bookkeeping (autograd) that we did by hand before.

Every section below maps back to the NumPy version. The big idea:
  - In NumPy WE wrote forward(), compute_loss(), backward(), update_params().
  - In PyTorch, forward() is the only one we write. Autograd derives
    backward() for us, and optim.SGD does update_params().

Matrix convention note
-----------------------
The NumPy version put each SAMPLE in a COLUMN: X had shape (784, m), so it
could write `Z = W @ X + b`. PyTorch follows the OPPOSITE (and standard)
convention: each sample is a ROW, X has shape (m, 784), and nn.Linear
computes `Z = X @ W.T + b` internally. Same operation, transposed layout.
That's why we DON'T transpose X here the way prepare_data() did.

No torchvision — we read the same raw gzip IDX files as the NumPy version.
"""

import gzip
import os

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Reproducibility — mirrors `np.random.seed(42)` in init_params().
torch.manual_seed(42)
np.random.seed(42)

# Use the same class names as the NumPy version (handy for later inference).
CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


# ─────────────────────────────────────────────────────────────
# 1. LOAD AND PREPARE DATA
#    (identical raw gzip reading to load_mnist() in nn_from_scratch.py)
# ─────────────────────────────────────────────────────────────

def load_mnist(path=None):
    """Load Fashion-MNIST from gzipped IDX files — same code as the NumPy version."""
    if path is None:
        # Resolve relative to project root (one level up from src/)
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")

    def read_images(fname):
        with gzip.open(os.path.join(path, fname), "rb") as f:
            # IDX file format: magic number (4 bytes), count, rows, cols
            _ = int.from_bytes(f.read(4), "big")  # magic
            n = int.from_bytes(f.read(4), "big")  # number of images
            rows = int.from_bytes(f.read(4), "big")  # 28
            cols = int.from_bytes(f.read(4), "big")  # 28
            data = np.frombuffer(f.read(), dtype=np.uint8)
            return data.reshape(n, rows * cols)  # flatten 28×28 → 784

    def read_labels(fname):
        with gzip.open(os.path.join(path, fname), "rb") as f:
            _ = int.from_bytes(f.read(4), "big")  # magic
            n = int.from_bytes(f.read(4), "big")  # count
            return np.frombuffer(f.read(), dtype=np.uint8)

    X_train = read_images("train-images-idx3-ubyte.gz")
    y_train = read_labels("train-labels-idx1-ubyte.gz")
    X_test = read_images("t10k-images-idx3-ubyte.gz")
    y_test = read_labels("t10k-labels-idx1-ubyte.gz")

    return X_train, y_train, X_test, y_test


def to_tensors(X, y):
    """
    Convert raw NumPy arrays to PyTorch tensors.

    NumPy version did this in prepare_data():
      - normalize [0,255] → [0,1]      (kept — same line)
      - X.astype(float64) / 255.0      (we use float32, PyTorch's default)
      - X = X.T   (transpose to (784, m))   ← WE DROP THIS.

    We keep the (m, 784) row-per-sample layout because nn.Linear and
    DataLoader both expect samples as rows. So no transpose here.

    Labels: the NumPy `compute_loss` indexed A2[y, range(m)] with int labels.
    nn.CrossEntropyLoss also wants raw int class indices (NOT one-hot), so
    we never need the one_hot() helper from the NumPy version.
    """
    # /255.0 normalization — same idea as prepare_data(), float32 instead of float64.
    X_t = torch.from_numpy(X.astype(np.float32) / 255.0)
    # CrossEntropyLoss requires int64 (long) targets.
    y_t = torch.from_numpy(y.astype(np.int64))
    return X_t, y_t


# ─────────────────────────────────────────────────────────────
# 2. MODEL DEFINITION
#    Replaces init_params() + forward() from nn_from_scratch.py
# ─────────────────────────────────────────────────────────────

class FashionNet(nn.Module):
    """
    784 → 128 (ReLU) → 10

    The two nn.Linear layers hold the parameters that init_params() built by hand:
      fc1.weight ↔ W1 (128, 784),  fc1.bias ↔ b1 (128,)
      fc2.weight ↔ W2 (10, 128),   fc2.bias ↔ b2 (10,)

    nn.Linear auto-initializes its weights (Kaiming/He-style uniform), which is
    the PyTorch equivalent of our manual `np.random.randn(...) * sqrt(2/fan_in)`
    He initialization. Biases start near zero, just like our `np.zeros(...)`.
    """

    def __init__(self):
        super().__init__()
        # fc1 replaces:  W1 = randn(128,784)*sqrt(2/784);  b1 = zeros(128,1)
        self.fc1 = nn.Linear(784, 128)
        # relu replaces our relu(Z) = np.maximum(0, Z)
        self.relu = nn.ReLU()
        # fc2 replaces:  W2 = randn(10,128)*sqrt(2/128);  b2 = zeros(10,1)
        self.fc2 = nn.Linear(128, 10)
        # NOTE: no Softmax layer here. nn.CrossEntropyLoss applies log-softmax
        # internally, so the network outputs raw LOGITS (our Z2), not A2.

    def forward(self, x):
        """
        This single method replaces the whole forward() function from NumPy.

        NumPy did, with samples in columns:
            Z1 = W1 @ X + b1   → fc1(x)        (PyTorch: x @ W1.T + b1, rows)
            A1 = relu(Z1)      → self.relu(...)
            Z2 = W2 @ A1 + b2  → fc2(...)
            A2 = softmax(Z2)   → (deferred into the loss function)
        """
        z1 = self.fc1(x)        # ↔ Z1 = W1 @ X + b1
        a1 = self.relu(z1)      # ↔ A1 = relu(Z1)
        z2 = self.fc2(a1)       # ↔ Z2 = W2 @ A1 + b2  (these are logits)
        return z2               # softmax happens inside CrossEntropyLoss


# ─────────────────────────────────────────────────────────────
# 3. ACCURACY HELPER
#    Replaces predict() + accuracy() from nn_from_scratch.py
# ─────────────────────────────────────────────────────────────

@torch.no_grad()  # eval only — no gradients needed, saves memory/time
def evaluate(model, X, y):
    """
    Run the whole set through the model and return accuracy.

    NumPy version: predict() did argmax(A2, axis=0); accuracy() did mean(==).
    Here logits.argmax(dim=1) is the row-convention equivalent of axis=0.
    """
    model.eval()                       # switch to eval mode (no dropout/BN here, but good habit)
    logits = model(X)                  # forward pass → (m, 10) logits
    preds = logits.argmax(dim=1)       # ↔ np.argmax(A2, axis=0)
    return (preds == y).float().mean().item()  # ↔ np.mean(predictions == labels)


# ─────────────────────────────────────────────────────────────
# 4. TRAINING LOOP
#    Replaces train() from nn_from_scratch.py
# ─────────────────────────────────────────────────────────────

def train(epochs=30, batch_size=64, learning_rate=0.1):
    # ── Load + prep data (same gzip files as NumPy version) ──
    X_train_np, y_train_np, X_test_np, y_test_np = load_mnist()
    X_train, y_train = to_tensors(X_train_np, y_train_np)
    X_test, y_test = to_tensors(X_test_np, y_test_np)

    # DataLoader replaces our manual shuffle + slicing loop:
    #   permutation = np.random.permutation(m)        → shuffle=True
    #   for start in range(0, m, batch_size): X[:, start:end]  → iterating loader
    train_ds = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    # ── Build model, loss, optimizer ──
    model = FashionNet()
    # nn.CrossEntropyLoss = softmax + cross-entropy in one. It replaces BOTH
    # our softmax() and compute_loss(). Crucially, its backward() also produces
    # the (A2 - Y) gradient automatically — that's our hand-derived dZ2 = A2 - Y.
    criterion = nn.CrossEntropyLoss()
    # optim.SGD replaces update_params(): w = w - lr * grad, done for every param.
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)

    # Count params to print the same banner as the NumPy version.
    total_params = sum(p.numel() for p in model.parameters())
    m = X_train.shape[0]
    print(f"Training: {m} samples, {epochs} epochs, batch_size={batch_size}, lr={learning_rate}")
    print(f"Parameters: W1{tuple(model.fc1.weight.shape)} b1{tuple(model.fc1.bias.shape)} "
          f"W2{tuple(model.fc2.weight.shape)} b2{tuple(model.fc2.bias.shape)}")
    print(f"Total parameters: {total_params:,}")
    print("-" * 65)

    for epoch in range(epochs):
        model.train()                  # training mode
        epoch_loss = 0.0
        num_batches = 0

        # DataLoader yields shuffled mini-batches — replaces the manual
        # permutation + range(0, m, batch_size) slicing in the NumPy loop.
        for X_batch, y_batch in train_loader:
            # The four hand-written steps from the NumPy loop, now one block:

            optimizer.zero_grad()              # clear old grads (PyTorch accumulates)
            logits = model(X_batch)            # forward()  → A2/logits
            loss = criterion(logits, y_batch)  # compute_loss() (incl. softmax)
            loss.backward()                    # backward()  → all dW, db via autograd
            optimizer.step()                   # update_params(): w -= lr * grad

            epoch_loss += loss.item()
            num_batches += 1

        # ── End of epoch — evaluate, same metrics/format as NumPy version ──
        avg_loss = epoch_loss / num_batches
        train_acc = evaluate(model, X_train, y_train)
        test_acc = evaluate(model, X_test, y_test)

        print(f"Epoch {epoch+1:2d}/{epochs}  |  "
              f"Loss: {avg_loss:.4f}  |  "
              f"Train acc: {train_acc:.4f}  |  "
              f"Test acc: {test_acc:.4f}")

    print("-" * 65)
    print(f"Final test accuracy: {test_acc:.4f}")

    # ── Save the trained model ──
    # NumPy saved a dict of arrays via np.savez → model_weights.npz.
    # PyTorch convention is to save the state_dict (the learned tensors).
    models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    os.makedirs(models_dir, exist_ok=True)
    save_path = os.path.join(models_dir, "model_pytorch.pt")
    torch.save(model.state_dict(), save_path)
    print(f"Model saved to {save_path}")

    return model


# ─────────────────────────────────────────────────────────────
# 5. RUN IT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading Fashion-MNIST...")
    train(epochs=30, batch_size=64, learning_rate=0.1)
