"""
Reconnaissance de logos d'équipes à partir d'un CSV.

Sources d'image (priorité) :
1) Colonne ``image_url`` : lien https:// (téléchargement + cache disque)
2) Sinon ``image_path`` : si ça commence par http(s), traité comme URL ; sinon chemin fichier local

Limite importante : une seule image par classe rend le deep learning fragile.
- eval : leave-one-out + caractéristiques ResNet18 gelées (rapide, estimation réaliste)
- train : fine-tuning léger sur toutes les images avec forte augmentation (modèle utilisable avec prudence)
"""

from __future__ import annotations

import argparse
import hashlib
import io
import random
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import LeaveOneOut
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from tqdm import tqdm


def project_root() -> Path:
    return Path(__file__).resolve().parent


def resolve_image_path(root: Path, image_path: str) -> Path:
    p = Path(image_path)
    if p.is_absolute():
        return p
    return (root / p).resolve()


def is_http_url(s: str) -> bool:
    s = s.strip().lower()
    return s.startswith("http://") or s.startswith("https://")


def url_cache_path(cache_dir: Path, url: str) -> Path:
    h = hashlib.sha256(url.encode("utf-8")).hexdigest()
    return cache_dir / f"{h}.bin"


# User-Agent explicite (Wikimedia limite les requêtes trop rapides ou non identifiées).
_USER_AGENT = "LogoML/1.0 (projet ML local; Python urllib; usage personnel / pédagogique)"


def download_url_bytes(url: str, timeout: int = 45) -> bytes:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": _USER_AGENT},
        method="GET",
    )
    last_err: Exception | None = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            last_err = e
            if e.code in (429, 503) and attempt < 4:
                time.sleep(1.5 * (2**attempt) + random.uniform(0, 0.5))
                continue
            raise
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            last_err = e
            if attempt < 4:
                time.sleep(1.0 + random.uniform(0, 0.3))
                continue
            raise
    assert last_err is not None
    raise last_err


def load_pil_from_bytes(data: bytes) -> Image.Image:
    return Image.open(io.BytesIO(data)).convert("RGB")


def row_image_source(row: pd.Series, columns: pd.Index) -> tuple[str, str] | None:
    """Retourne (mode, ref) avec mode 'url' ou 'path', ou None si rien d'utilisable."""
    if "image_url" in columns and pd.notna(row["image_url"]):
        u = str(row["image_url"]).strip()
        if u and is_http_url(u):
            return ("url", u)
    if "image_path" in columns and pd.notna(row["image_path"]):
        p = str(row["image_path"]).strip()
        if not p:
            return None
        if is_http_url(p):
            return ("url", p)
        return ("path", p)
    return None


class LogoCSVDataset(Dataset):
    def __init__(
        self,
        csv_path: Path,
        transform,
        cache_dir: Path | None = None,
        prefetch: bool = True,
    ):
        self.root = project_root()
        self.csv_path = csv_path
        self.df = pd.read_csv(csv_path)
        self.transform = transform
        self.cache_dir = cache_dir or (self.root / "data" / "cache" / "logos")
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.sources: list[tuple[str, str]] = []
        self.labels: list[str] = []
        self.missing: list[str] = []
        self.url_failures: list[str] = []

        cols = self.df.columns
        for _, row in self.df.iterrows():
            src = row_image_source(row, cols)
            if src is None:
                self.missing.append("(ligne sans image_url / image_path valide)")
                continue
            mode, ref = src
            if mode == "path":
                abs_p = resolve_image_path(self.root, ref)
                if not abs_p.is_file():
                    self.missing.append(ref)
                    continue
            self.sources.append((mode, ref))
            self.labels.append(str(row["label"]))

        if self.missing:
            print("Entrées ignorées (fichier absent ou URL vide) :")
            for m in self.missing[:15]:
                print(f"  - {m}")
            if len(self.missing) > 15:
                print(f"  ... et {len(self.missing) - 15} autres")
        if not self.sources:
            raise FileNotFoundError(
                "Aucune image utilisable. Renseignez image_url (https://) ou image_path (local ou URL)."
            )

        if prefetch:
            kept_sources: list[tuple[str, str]] = []
            kept_labels: list[str] = []
            for (mode, ref), label in tqdm(
                list(zip(self.sources, self.labels)),
                total=len(self.sources),
                desc="Téléchargement / cache des images",
            ):
                if mode == "url":
                    try:
                        self._load_image(mode, ref)
                        kept_sources.append((mode, ref))
                        kept_labels.append(label)
                        time.sleep(0.55)
                    except Exception as e:
                        self.url_failures.append(f"{ref} ({e})")
                else:
                    kept_sources.append((mode, ref))
                    kept_labels.append(label)
            self.sources = kept_sources
            self.labels = kept_labels

        if not self.sources:
            raise FileNotFoundError(
                "Aucune image après pré-téléchargement : vérifiez les URLs ou utilisez --no-prefetch."
            )

        if self.url_failures:
            print(f"{len(self.url_failures)} URL(s) ignorées (404, réseau, format, etc.) :")
            for u in self.url_failures[:12]:
                print(f"  - {u[:160]}")
            if len(self.url_failures) > 12:
                print(f"  ... et {len(self.url_failures) - 12} autre(s)")

    def _load_image(self, mode: str, ref: str) -> Image.Image:
        if mode == "path":
            return Image.open(resolve_image_path(self.root, ref)).convert("RGB")
        cached = url_cache_path(self.cache_dir, ref)
        if cached.is_file():
            data = cached.read_bytes()
        else:
            try:
                data = download_url_bytes(ref)
            except (urllib.error.URLError, OSError, ValueError) as e:
                raise RuntimeError(f"Échec téléchargement : {ref!r} ({e})") from e
            cached.write_bytes(data)
        return load_pil_from_bytes(data)

    def __len__(self) -> int:
        return len(self.sources)

    def __getitem__(self, idx: int):
        mode, ref = self.sources[idx]
        img = self._load_image(mode, ref)
        x = self.transform(img)
        y = self.labels[idx]
        return x, y


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.resnet18(weights=weights)
    in_f = m.fc.in_features
    m.fc = nn.Linear(in_f, num_classes)
    return m


@torch.inference_mode()
def extract_features(loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, list[str]]:
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    backbone = models.resnet18(weights=weights)
    backbone.fc = nn.Identity()
    backbone.eval()
    backbone.to(device)
    feats: list[torch.Tensor] = []
    labels: list[str] = []
    for x, y in tqdm(loader, desc="Extraction des caractéristiques"):
        x = x.to(device)
        out = backbone(x)
        feats.append(out.cpu())
        labels.extend(y)
    return torch.cat(feats, dim=0), labels


def run_eval_loo(
    csv_path: Path,
    batch_size: int = 8,
    cache_dir: Path | None = None,
    prefetch: bool = True,
) -> None:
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
    ds = LogoCSVDataset(csv_path, tfm, cache_dir=cache_dir, prefetch=prefetch)
    le = LabelEncoder()
    y_idx = le.fit_transform(ds.labels)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    X, _ = extract_features(loader, device)
    X_np = X.numpy()
    n_samples = len(ds.labels)
    n_unique = len(set(ds.labels))
    if n_samples == n_unique:
        clf = LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            random_state=42,
        )
        clf.fit(X_np, y_idx)
        acc_fit = float(clf.score(X_np, y_idx))
        print(
            "Jeu « 1 image par équipe » : leave-one-out supervisé n'est pas interprétable "
            "(la classe à prédire n'apparaît jamais à l'entraînement)."
        )
        print(
            f"Séparabilité des descripteurs (régression logistique sur tout le jeu, biaisée) : {acc_fit:.3f}"
        )
        return
    loo = LeaveOneOut()
    preds: list[int] = []
    trues: list[int] = []
    for train_i, test_i in tqdm(loo.split(X_np), total=len(ds), desc="Leave-one-out"):
        clf = LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            random_state=42,
        )
        clf.fit(X_np[train_i], y_idx[train_i])
        pred = clf.predict(X_np[test_i])[0]
        preds.append(pred)
        trues.append(y_idx[test_i][0])
    acc = accuracy_score(trues, preds)
    print(f"Précision leave-one-out (ResNet18 gelé + régression logistique) : {acc:.3f}")


def run_train(
    csv_path: Path,
    epochs: int,
    lr: float,
    batch_size: int,
    out_path: Path,
    cache_dir: Path | None = None,
    prefetch: bool = True,
) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_tfm = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.7, 1.0)),
            transforms.RandomRotation(15),
            transforms.ColorJitter(0.3, 0.3, 0.2, 0.1),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    ds = LogoCSVDataset(csv_path, train_tfm, cache_dir=cache_dir, prefetch=prefetch)
    classes = sorted(set(ds.labels))
    num_classes = len(classes)
    class_to_i = {c: i for i, c in enumerate(classes)}
    y_tensor = torch.tensor([class_to_i[l] for l in ds.labels], dtype=torch.long)

    class MapDataset(Dataset):
        def __init__(self, base: LogoCSVDataset, targets: torch.Tensor):
            self.base = base
            self.targets = targets

        def __len__(self) -> int:
            return len(self.base)

        def __getitem__(self, i: int):
            x, _ = self.base[i]
            return x, self.targets[i]

    mapped = MapDataset(ds, y_tensor)
    loader = DataLoader(mapped, batch_size=batch_size, shuffle=True, num_workers=0)

    model = build_model(num_classes, pretrained=True)
    model.to(device)
    for p in list(model.parameters())[:-2]:
        p.requires_grad = False
    opt = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    crit = nn.CrossEntropyLoss()

    model.train()
    for ep in range(1, epochs + 1):
        total, correct, loss_sum = 0, 0, 0.0
        for x, y in tqdm(loader, desc=f"Epoch {ep}/{epochs}"):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * y.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            total += y.size(0)
        print(
            f"  loss={loss_sum/total:.4f}  acc batch (biaisée)={correct/total:.3f}"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "classes": classes,
            "arch": "resnet18",
        },
        out_path,
    )
    print(f"Modèle enregistré : {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--csv",
        type=Path,
        default=project_root() / "data" / "teams.csv",
        help="CSV avec label + image_url (https) et/ou image_path (local ou URL)",
    )
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Cache des images téléchargées (défaut : data/cache/logos)",
    )
    ap.add_argument(
        "--no-prefetch",
        action="store_true",
        help="Ne pas pré-télécharger ; charge à la volée (plus lent au 1er epoch)",
    )
    ap.add_argument(
        "--mode",
        choices=["eval", "train"],
        default="eval",
        help="eval = leave-one-out honnête ; train = fine-tuning + sauvegarde",
    )
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument(
        "--out",
        type=Path,
        default=project_root() / "checkpoints" / "logo_resnet18.pt",
    )
    args = ap.parse_args()

    prefetch = not args.no_prefetch
    if args.mode == "eval":
        run_eval_loo(
            args.csv,
            batch_size=args.batch_size,
            cache_dir=args.cache_dir,
            prefetch=prefetch,
        )
    else:
        run_train(
            args.csv,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            out_path=args.out,
            cache_dir=args.cache_dir,
            prefetch=prefetch,
        )


if __name__ == "__main__":
    main()
