"""
Fashion-MNIST — FastAPI Inference Backend (Phase 3)
===================================================
Serves the trained PyTorch model (Phase 2) over HTTP.

Endpoints:
  GET  /         → the frontend HTML (built in the next phase)
  POST /predict  → upload an image, get back the predicted clothing class

Run it (with the venv activated):
  uvicorn app.server:app --reload
  # or: python app/server.py
"""

import io
import os
import sys

import torch
import torch.nn.functional as F
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

# ── Make the Phase 2 model code importable ──────────────────────
# FashionNet (the nn.Module) and CLASS_NAMES live in src/nn_pytorch.py.
# app/ and src/ are siblings, so add src/ to the import path.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from nn_pytorch import CLASS_NAMES, FashionNet  # noqa: E402

MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "model_pytorch.pt")
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
FRONTEND_PATH = os.path.join(STATIC_DIR, "index.html")

app = FastAPI(title="Fashion-MNIST Classifier")

# Serve everything in app/static/ (the frontend assets + sample images) under
# /static, e.g. /static/samples/bag.png. index.html itself is served at GET /.
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# ── CORS ────────────────────────────────────────────────────────
# Allow any origin so the frontend can call /predict from anywhere
# (e.g. a local file, a dev server, or the deployed static host).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Module-level handle to the loaded model, populated on startup.
model: FashionNet | None = None


# ─────────────────────────────────────────────────────────────
# STARTUP — load the trained model once
# ─────────────────────────────────────────────────────────────

@app.on_event("startup")
def load_model() -> None:
    """
    Build the FashionNet architecture and load the trained weights
    (state_dict) saved by src/nn_pytorch.py. Done once at startup so
    every request reuses the same in-memory model.
    """
    global model
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(
            f"Model file not found at {MODEL_PATH}. "
            "Train it first: python src/nn_pytorch.py"
        )
    net = FashionNet()
    # weights_only=True is the safe default for loading plain tensors.
    net.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    net.eval()  # inference mode — disables dropout/BN (none here, but correct habit)
    model = net
    print(f"Loaded model from {MODEL_PATH}")


# ─────────────────────────────────────────────────────────────
# PREPROCESSING — match the training pipeline
# ─────────────────────────────────────────────────────────────

def preprocess(image_bytes: bytes) -> torch.Tensor:
    """
    Turn an uploaded image into the exact (1, 784) float tensor the model
    was trained on.

    Training used 28×28 grayscale pixels normalized to [0, 1] and flattened
    to a length-784 vector (one ROW per sample, the PyTorch convention).
    We reproduce that here:
      1. open + convert to grayscale ("L")
      2. resize to 28×28
      3. /255.0 normalize to [0, 1]
      4. flatten 28×28 → 784, add a batch dimension → (1, 784)
    """
    try:
        img = Image.open(io.BytesIO(image_bytes))
    except Exception as exc:  # noqa: BLE001 - surface any decode failure as 400
        raise HTTPException(status_code=400, detail=f"Could not read image: {exc}")

    img = img.convert("L")            # → single grayscale channel
    img = img.resize((28, 28))        # → 28×28, matching the dataset

    # ToTensor-by-hand: bytes → float tensor in [0, 1].
    tensor = torch.frombuffer(bytearray(img.tobytes()), dtype=torch.uint8).float() / 255.0
    # (784,) → (1, 784): a batch of one sample, rows = samples.
    return tensor.reshape(1, -1)


# ─────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Serve the frontend page (built in the next phase)."""
    if os.path.exists(FRONTEND_PATH):
        return FileResponse(FRONTEND_PATH)  # type: ignore[return-value]
    # Placeholder until app/static/index.html exists.
    return HTMLResponse(
        "<h1>Fashion-MNIST Classifier</h1>"
        "<p>Backend is running. Frontend coming soon.</p>"
        "<p>POST an image to <code>/predict</code>.</p>"
    )


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    """
    Run inference on an uploaded image.

    Returns:
      prediction   — predicted class name (e.g. "Sneaker")
      confidence   — confidence of the top class, as a percentage
      probabilities — {class_name: probability} for all 10 classes
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Empty file upload.")

    x = preprocess(image_bytes)  # (1, 784)

    with torch.no_grad():
        logits = model(x)                        # (1, 10) raw scores
        probs = F.softmax(logits, dim=1)[0]      # (10,) probabilities — applied
                                                 # here because the model itself
                                                 # outputs logits (softmax lives
                                                 # in the loss during training).

    top_idx = int(torch.argmax(probs).item())

    return {
        "prediction": CLASS_NAMES[top_idx],
        "confidence": round(probs[top_idx].item() * 100, 2),
        "probabilities": {
            CLASS_NAMES[i]: round(probs[i].item(), 4) for i in range(len(CLASS_NAMES))
        },
    }


# ─────────────────────────────────────────────────────────────
# Allow `python app/server.py`
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.server:app", host="0.0.0.0", port=8000, reload=True)
