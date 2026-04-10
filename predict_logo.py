"""Prédit l'équipe à partir d'une image avec un checkpoint produit par train_logos.py --mode train."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms


def project_root() -> Path:
    return Path(__file__).resolve().parent


def load_model(ckpt_path: Path, device: torch.device) -> tuple[nn.Module, list[str]]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    classes: list[str] = ckpt["classes"]
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, len(classes))
    m.load_state_dict(ckpt["model_state"])
    m.eval()
    m.to(device)
    return m, classes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("image", type=Path, help="Chemin vers une image (jpg/png)")
    ap.add_argument(
        "--ckpt",
        type=Path,
        default=project_root() / "checkpoints" / "logo_resnet18.pt",
    )
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tfm = transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    img = Image.open(args.image).convert("RGB")
    x = tfm(img).unsqueeze(0).to(device)

    model, classes = load_model(args.ckpt, device)
    with torch.inference_mode():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0]
        top = probs.argsort(descending=True)[:5]

    print("Top 5 :")
    for i in top:
        print(f"  {classes[int(i)]}: {float(probs[i]):.4f}")


if __name__ == "__main__":
    main()
