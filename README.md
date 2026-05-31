# Fashion-MNIST Neural Network — From Scratch → PyTorch → Web App

A clothing-image classifier that starts as a neural network built **entirely from
scratch in NumPy** (hand-written backprop, no autograd), is then rebuilt in
**PyTorch**, and finally served through a **FastAPI** web app with an interactive
frontend. Built as a learning project that walks the full path from matrix math to
a deployed product.

Upload a clothing image (or click a sample) and the network predicts which of 10
garment types it is, with a confidence bar chart for every class.

## Architecture

```
   Input layer            Hidden layer              Output layer
  ┌───────────┐          ┌────────────┐            ┌───────────┐
  │ 784 pixels│  W1, b1  │ 128 neurons│   W2, b2   │ 10 classes│
  │ (28×28    ├─────────▶│   ReLU     ├───────────▶│  Softmax  │
  │  flattened)│  matmul │ He init    │   matmul   │  (probs)  │
  └───────────┘          └────────────┘            └───────────┘

  Z1 = W1·X + b1   →   A1 = ReLU(Z1)   →   Z2 = W2·A1 + b2   →   A2 = softmax(Z2)
```

- **101,770 learnable parameters**
- **Cross-entropy loss**, mini-batch gradient descent (batch_size=64, lr=0.1, 30 epochs)
- **~88% test accuracy**
- NumPy version uses a column-per-sample convention (`Z = W @ X + b`); the PyTorch
  version uses the standard row-per-sample layout.

## Classes

| Label | Class       | Label | Class      |
|-------|-------------|-------|------------|
| 0     | T-shirt/top | 5     | Sandal     |
| 1     | Trouser     | 6     | Shirt      |
| 2     | Pullover    | 7     | Sneaker    |
| 3     | Dress       | 8     | Bag        |
| 4     | Coat        | 9     | Ankle boot |

## Project Structure

```
fashion-mnist-nn/
├── src/
│   ├── nn_from_scratch.py      # Phase 1: NumPy neural network (hand-written backprop)
│   └── nn_pytorch.py           # Phase 2: PyTorch rebuild (same architecture)
├── app/
│   ├── server.py               # Phase 3: FastAPI backend (loads model, /predict)
│   ├── generate_samples.py     # Picks high-confidence test images as demo samples
│   └── static/
│       ├── index.html          # Single-page frontend (upload + samples + bar chart)
│       └── samples/*.png       # 6 sample images served by the UI
├── models/
│   ├── model_pytorch.pt        # Trained PyTorch weights (served by the app)
│   └── model_weights.npz       # Trained NumPy weights
├── data/                       # Fashion-MNIST .gz files (auto-downloaded for training)
├── Dockerfile                  # Phase 4: production image (CPU torch, uvicorn :10000)
├── render.yaml                 # Phase 4: Render Blueprint (Docker web service)
├── requirements.txt
└── README.md
```

## Run Locally

```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # macOS/Linux
# .venv\Scripts\activate           # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Train the models — pretrained weights are already committed
python src/nn_from_scratch.py      # NumPy version  → models/model_weights.npz
python src/nn_pytorch.py           # PyTorch version → models/model_pytorch.pt

# 4. Run the web app
uvicorn app.server:app --reload    # → http://127.0.0.1:8000
```

Open <http://127.0.0.1:8000>, then upload an image or click one of the samples.

### Test the API directly

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -F "file=@app/static/samples/sneaker.png"
# → {"prediction": "Sneaker", "confidence": 100.0, "probabilities": {...}}
```

> **Note on uploads:** the model was trained on Fashion-MNIST (light object on a
> *black* background). Plain product photos on a dark background classify best;
> everyday photos on a light background are the tonal inverse of the training data
> and may misfire. The 6 built-in samples always work.

## Run with Docker

```bash
docker build -t fashion-mnist-nn .
docker run -p 10000:10000 fashion-mnist-nn
# → http://127.0.0.1:10000
```

## Deploy to Render

This repo ships a [`render.yaml`](render.yaml) Blueprint, so deployment is one click
from the dashboard:

1. Push this repo to GitHub.
2. In Render, go to **New → Blueprint** and select the repo. Render reads
   `render.yaml` and provisions a Docker web service (`fashion-mnist-nn`, free plan).
3. Render builds the [`Dockerfile`](Dockerfile) (installing the CPU-only build of
   torch to keep the image small) and starts uvicorn on port **10000**.
4. The health check hits `/`; once it's green, your app is live at
   `https://<service-name>.onrender.com`.

The trained model (`models/model_pytorch.pt`) and the sample images are committed
to the repo, so the container is self-contained — no training or data download
happens at deploy time.

> Prefer to wire it up manually? Create a new **Web Service**, choose **Docker** as
> the runtime, and Render will use the `Dockerfile` directly.

## Learning Path

1. **Phase 1 — NumPy engine.** Every forward pass, backward pass, and gradient
   update written by hand. Backprop is the chain rule applied mechanically through
   matrix operations.
2. **Phase 2 — PyTorch rebuild.** Same architecture via `nn.Module` + autograd, to
   see how frameworks automate the calculus. Comments map each line back to the
   NumPy code.
3. **Phase 3 — Web app.** FastAPI backend serving predictions; a frontend to upload
   images and see real-time classification with confidence bars.
4. **Phase 4 — Deployment.** Containerized with Docker and deployed to Render.
