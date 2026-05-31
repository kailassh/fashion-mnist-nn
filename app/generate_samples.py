"""
Generate sample images for the frontend
========================================
Picks one clear test-set example per class (the highest-confidence correct
prediction from the trained PyTorch model) and saves each as a 28×28 grayscale
PNG in app/static/samples/.

Run it (venv activated):
  python app/generate_samples.py
"""

import os
import sys

import torch
import torch.nn.functional as F
from PIL import Image

# Make the Phase 2 model code importable (src/ is a sibling of app/).
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "src"))

from nn_pytorch import CLASS_NAMES, FashionNet, load_mnist, to_tensors  # noqa: E402

MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "model_pytorch.pt")
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static", "samples")

# The 6 classes we want, mapped to output filenames. The class index is the
# position in CLASS_NAMES (T-shirt/top=0, Trouser=1, Dress=3, Sneaker=7,
# Bag=8, Ankle boot=9).
TARGETS = {
    "T-shirt/top": "tshirt.png",
    "Trouser": "trouser.png",
    "Dress": "dress.png",
    "Sneaker": "sneaker.png",
    "Bag": "bag.png",
    "Ankle boot": "ankleboot.png",
}


def main() -> None:
    # ── Load the trained model ──
    if not os.path.exists(MODEL_PATH):
        raise SystemExit(f"Model not found at {MODEL_PATH}. Run: python src/nn_pytorch.py")
    model = FashionNet()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    model.eval()

    # ── Load the raw test set (keep the uint8 images for saving PNGs) ──
    _, _, X_test_raw, y_test_raw = load_mnist()  # X_test_raw: (10000, 784) uint8
    X_test, y_test = to_tensors(X_test_raw, y_test_raw)  # normalized tensors for inference

    # ── Run the whole test set once, get per-sample predictions + confidences ──
    with torch.no_grad():
        probs = F.softmax(model(X_test), dim=1)  # (10000, 10)
        conf, preds = probs.max(dim=1)           # top prob and its class per image

    os.makedirs(OUT_DIR, exist_ok=True)

    for class_name, filename in TARGETS.items():
        class_idx = CLASS_NAMES.index(class_name)

        # Mask: samples whose TRUE label is this class AND the model got it right.
        correct = (y_test == class_idx) & (preds == class_idx)
        if not correct.any():
            print(f"  [skip] no correct prediction found for {class_name}")
            continue

        # Among those, pick the one the model is most confident about.
        candidate_conf = torch.where(correct, conf, torch.zeros_like(conf))
        best_idx = int(torch.argmax(candidate_conf).item())

        # Reshape the original uint8 row back to a 28×28 image and save as PNG.
        pixels = X_test_raw[best_idx].reshape(28, 28)  # uint8, 0-255
        img = Image.fromarray(pixels, mode="L")        # grayscale
        out_path = os.path.join(OUT_DIR, filename)
        img.save(out_path)

        print(f"  {class_name:12s} → {filename}  (idx {best_idx}, "
              f"confidence {candidate_conf[best_idx].item() * 100:.2f}%)")

    print(f"\nSaved {len(TARGETS)} samples to {OUT_DIR}")


if __name__ == "__main__":
    main()
