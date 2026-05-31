"""
Fashion-MNIST Neural Network — Built from Scratch with NumPy
============================================================
Architecture: 784 → 128 (ReLU) → 10 (Softmax)
Loss: Cross-Entropy
Optimizer: Mini-batch Gradient Descent

No PyTorch, no TensorFlow — just matrix math.
"""

import numpy as np
import gzip
import os

# ─────────────────────────────────────────────────────────────
# 1. LOAD AND PREPARE DATA
# ─────────────────────────────────────────────────────────────

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]


def load_mnist(path=None):
    if path is None:
        # Resolve relative to project root (one level up from src/)
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    """Load Fashion-MNIST from gzipped IDX files."""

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


def prepare_data(X_train, y_train, X_test, y_test):
    """
    Normalize pixel values and reshape for our matrix convention.

    Convention: each COLUMN is one sample.
      X shape: (784, m)  where m = number of samples
      This lets us write Z = W @ X + b cleanly.
    """
    # Normalize: [0, 255] → [0.0, 1.0]
    # Neural networks train much better with small input values.
    X_train = X_train.astype(np.float64) / 255.0
    X_test = X_test.astype(np.float64) / 255.0

    # Transpose: (m, 784) → (784, m)
    # Each column is one image. This matches our math: Z = W @ X + b
    X_train = X_train.T
    X_test = X_test.T

    return X_train, y_train, X_test, y_test


# ─────────────────────────────────────────────────────────────
# 2. INITIALIZE PARAMETERS
# ─────────────────────────────────────────────────────────────

def init_params():
    """
    Initialize weights and biases with small random values.

    We use He initialization: scale weights by sqrt(2 / fan_in).
    This keeps the variance of activations stable across layers,
    which prevents gradients from exploding or vanishing at the start.

    Shapes:
      W1: (128, 784)  — 128 hidden neurons, each with 784 input weights
      b1: (128, 1)    — one bias per hidden neuron
      W2: (10, 128)   — 10 output neurons, each with 128 input weights
      b2: (10, 1)     — one bias per output neuron
    """
    np.random.seed(42)  # reproducible results

    W1 = np.random.randn(128, 784) * np.sqrt(2.0 / 784)   # He init
    b1 = np.zeros((128, 1))                                 # biases start at 0

    W2 = np.random.randn(10, 128) * np.sqrt(2.0 / 128)     # He init
    b2 = np.zeros((10, 1))

    return W1, b1, W2, b2


# ─────────────────────────────────────────────────────────────
# 3. FORWARD PASS
# ─────────────────────────────────────────────────────────────

def relu(Z):
    """ReLU activation: max(0, z) applied elementwise."""
    return np.maximum(0, Z)


def softmax(Z):
    """
    Softmax: turns raw logits into probabilities.

    The log-sum-exp trick: subtract max(Z) before exponentiating
    to prevent overflow. The math is identical — the max cancels
    in numerator and denominator.
    """
    # Subtract max per column (per sample) for numerical stability
    exp_Z = np.exp(Z - np.max(Z, axis=0, keepdims=True))
    return exp_Z / np.sum(exp_Z, axis=0, keepdims=True)


def forward(X, W1, b1, W2, b2):
    """
    Full forward pass through the network.

    X:  (784, m)  — input images (one per column)
    Returns: predictions + cached intermediate values for backprop

    Flow:
      X → [W1 @ X + b1] → Z1 → [ReLU] → A1 → [W2 @ A1 + b2] → Z2 → [Softmax] → A2
    """
    # Hidden layer
    Z1 = W1 @ X + b1       # (128, m) — linear transformation
    A1 = relu(Z1)           # (128, m) — activation

    # Output layer
    Z2 = W2 @ A1 + b2      # (10, m)  — logits
    A2 = softmax(Z2)        # (10, m)  — probabilities

    # Cache everything needed for backprop
    cache = (Z1, A1, Z2, A2)
    return A2, cache


# ─────────────────────────────────────────────────────────────
# 4. COMPUTE LOSS
# ─────────────────────────────────────────────────────────────

def compute_loss(A2, y):
    """
    Cross-entropy loss: L = -mean( log(predicted prob of correct class) )

    A2: (10, m) — predicted probabilities
    y:  (m,)    — true labels (integers 0-9)
    """
    m = y.shape[0]

    # Pick out the predicted probability for the correct class of each sample.
    # A2[y[i], i] = probability that sample i is class y[i].
    log_probs = -np.log(A2[y, np.arange(m)] + 1e-8)  # +1e-8 to avoid log(0)

    # Average over all samples in the batch
    loss = np.mean(log_probs)
    return loss


# ─────────────────────────────────────────────────────────────
# 5. BACKWARD PASS (BACKPROPAGATION)
# ─────────────────────────────────────────────────────────────

def one_hot(y, num_classes=10):
    """Convert label integers to one-hot vectors. Shape: (num_classes, m)."""
    m = y.shape[0]
    Y = np.zeros((num_classes, m))
    Y[y, np.arange(m)] = 1
    return Y


def relu_derivative(Z):
    """Derivative of ReLU: 1 where Z > 0, 0 elsewhere."""
    return (Z > 0).astype(np.float64)


def backward(X, y, cache, W1, b1, W2, b2):
    """
    Backpropagation: compute gradients of the loss w.r.t. all parameters.

    This is the chain rule applied mechanically, working backwards
    from the loss to each weight.

    Returns: dW1, db1, dW2, db2 (same shapes as W1, b1, W2, b2)
    """
    Z1, A1, Z2, A2 = cache
    m = X.shape[1]  # number of samples in this batch
    Y = one_hot(y)  # (10, m) — true labels as one-hot

    # ── Output layer gradients ──────────────────────────────
    #
    # dZ2 = ∂L/∂Z2 = A2 - Y   (softmax + cross-entropy combined gradient)
    #
    # This is the beautiful result: predicted minus true.
    # Shape: (10, m)
    dZ2 = A2 - Y

    # dW2 = ∂L/∂W2 = (1/m) * dZ2 @ A1.T
    #   Chain rule: ∂L/∂W2 = ∂L/∂Z2 · ∂Z2/∂W2
    #   Since Z2 = W2 @ A1 + b2, ∂Z2/∂W2 = A1
    #   We average over m samples (the 1/m).
    #   Shape: (10, m) @ (m, 128) = (10, 128) — same shape as W2 ✓
    dW2 = (1 / m) * (dZ2 @ A1.T)

    # db2 = ∂L/∂b2 = (1/m) * sum of dZ2 across samples
    #   Since ∂Z2/∂b2 = 1, the gradient is just dZ2 averaged.
    #   Shape: (10, 1)
    db2 = (1 / m) * np.sum(dZ2, axis=1, keepdims=True)

    # ── Hidden layer gradients ──────────────────────────────
    #
    # First, propagate the gradient back through W2:
    # dA1 = ∂L/∂A1 = W2.T @ dZ2
    #   Chain rule: ∂L/∂A1 = ∂L/∂Z2 · ∂Z2/∂A1
    #   Since Z2 = W2 @ A1 + b2, ∂Z2/∂A1 = W2
    #   Shape: (128, 10) @ (10, m) = (128, m)
    dA1 = W2.T @ dZ2

    # Then pass through the ReLU gate:
    # dZ1 = dA1 * relu_derivative(Z1)
    #   Chain rule: ∂L/∂Z1 = ∂L/∂A1 · ∂A1/∂Z1
    #   ReLU derivative is 1 where Z1 > 0, 0 elsewhere.
    #   This kills the gradient for any neuron that was "dead" (Z1 ≤ 0).
    #   Shape: (128, m) — elementwise multiply
    dZ1 = dA1 * relu_derivative(Z1)

    # dW1 = ∂L/∂W1 = (1/m) * dZ1 @ X.T
    #   Same logic as dW2, but using dZ1 and X.
    #   Shape: (128, m) @ (m, 784) = (128, 784) — same shape as W1 ✓
    dW1 = (1 / m) * (dZ1 @ X.T)

    # db1 = ∂L/∂b1 = (1/m) * sum of dZ1 across samples
    #   Shape: (128, 1)
    db1 = (1 / m) * np.sum(dZ1, axis=1, keepdims=True)

    return dW1, db1, dW2, db2


# ─────────────────────────────────────────────────────────────
# 6. UPDATE PARAMETERS (GRADIENT DESCENT)
# ─────────────────────────────────────────────────────────────

def update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, learning_rate):
    """
    Gradient descent update: nudge each parameter in the direction
    that reduces the loss.

    w_new = w_old - learning_rate * gradient

    The learning rate controls how big each step is.
    Too large → overshoots and diverges.
    Too small → learns too slowly.
    """
    W1 = W1 - learning_rate * dW1
    b1 = b1 - learning_rate * db1
    W2 = W2 - learning_rate * dW2
    b2 = b2 - learning_rate * db2
    return W1, b1, W2, b2


# ─────────────────────────────────────────────────────────────
# 7. PREDICTION AND ACCURACY
# ─────────────────────────────────────────────────────────────

def predict(X, W1, b1, W2, b2):
    """Run forward pass and return predicted class labels."""
    A2, _ = forward(X, W1, b1, W2, b2)
    return np.argmax(A2, axis=0)  # class with highest probability


def accuracy(predictions, labels):
    """Fraction of predictions that match the true labels."""
    return np.mean(predictions == labels)


# ─────────────────────────────────────────────────────────────
# 8. TRAINING LOOP
# ─────────────────────────────────────────────────────────────

def train(X_train, y_train, X_test, y_test,
          epochs=30, batch_size=64, learning_rate=0.1):
    """
    Train the network using mini-batch gradient descent.

    Each epoch:
      1. Shuffle the training data
      2. Split into mini-batches of `batch_size` images
      3. For each batch: forward → loss → backward → update
      4. Print training loss and test accuracy

    Mini-batches are better than using the full dataset because:
      - Each update is faster (less data to process)
      - The noise from small batches actually helps escape local minima
      - Memory usage stays bounded regardless of dataset size
    """
    W1, b1, W2, b2 = init_params()
    m = X_train.shape[1]  # 60,000 training samples

    print(f"Training: {m} samples, {epochs} epochs, batch_size={batch_size}, lr={learning_rate}")
    print(f"Parameters: W1{W1.shape} b1{b1.shape} W2{W2.shape} b2{b2.shape}")
    print(f"Total parameters: {W1.size + b1.size + W2.size + b2.size:,}")
    print("-" * 65)

    for epoch in range(epochs):
        # Shuffle training data each epoch
        permutation = np.random.permutation(m)
        X_shuffled = X_train[:, permutation]
        y_shuffled = y_train[permutation]

        epoch_loss = 0
        num_batches = 0

        # Process mini-batches
        for start in range(0, m, batch_size):
            end = min(start + batch_size, m)
            X_batch = X_shuffled[:, start:end]
            y_batch = y_shuffled[start:end]

            # Forward pass
            A2, cache = forward(X_batch, W1, b1, W2, b2)

            # Compute loss
            loss = compute_loss(A2, y_batch)
            epoch_loss += loss
            num_batches += 1

            # Backward pass (compute gradients)
            dW1, db1, dW2, db2 = backward(X_batch, y_batch, cache, W1, b1, W2, b2)

            # Update weights
            W1, b1, W2, b2 = update_params(W1, b1, W2, b2, dW1, db1, dW2, db2, learning_rate)

        # End of epoch — evaluate on test set
        avg_loss = epoch_loss / num_batches
        train_preds = predict(X_train, W1, b1, W2, b2)
        test_preds = predict(X_test, W1, b1, W2, b2)
        train_acc = accuracy(train_preds, y_train)
        test_acc = accuracy(test_preds, y_test)

        print(f"Epoch {epoch+1:2d}/{epochs}  |  "
              f"Loss: {avg_loss:.4f}  |  "
              f"Train acc: {train_acc:.4f}  |  "
              f"Test acc: {test_acc:.4f}")

    print("-" * 65)
    print(f"Final test accuracy: {test_acc:.4f}")

    # Save the trained weights
    models_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
    os.makedirs(models_dir, exist_ok=True)
    save_path = os.path.join(models_dir, "model_weights.npz")
    np.savez(save_path, W1=W1, b1=b1, W2=W2, b2=b2)
    print(f"Weights saved to {save_path}")

    return W1, b1, W2, b2


# ─────────────────────────────────────────────────────────────
# 9. RUN IT
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("Loading Fashion-MNIST...")
    X_train, y_train, X_test, y_test = load_mnist()
    print(f"  Train: {X_train.shape[0]} images, Test: {X_test.shape[0]} images")

    X_train, y_train, X_test, y_test = prepare_data(X_train, y_train, X_test, y_test)
    print(f"  X_train shape: {X_train.shape} (784 pixels × 60000 samples)")
    print(f"  X_test shape:  {X_test.shape}")
    print()

    W1, b1, W2, b2 = train(X_train, y_train, X_test, y_test,
                            epochs=30, batch_size=64, learning_rate=0.1)
