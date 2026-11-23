"""Train the per-bay occupancy CNN (Option B).

A small convolutional network decides empty/occupied for one bay crop. It is
deliberately trained from scratch: the crops are 64x32, the task is binary, and
a three-block CNN converges on CPU in minutes without downloading any weights.

Photometric augmentation is the point of the exercise. The classical detector
in main.py uses one fixed pixel-count threshold, so it drifts when lighting
changes. Training the network under randomised brightness, contrast, gamma and
noise is what buys robustness the threshold cannot have.

Usage:
    python train_classifier.py
    python train_classifier.py --epochs 15 --out models/occupancy_cnn.pt
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from main import BASE_DIR

DEFAULT_DATA = BASE_DIR / "data" / "bays.npz"
DEFAULT_MODEL = BASE_DIR / "models" / "occupancy_cnn.pt"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train the bay occupancy classifier.")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="Dataset .npz file.")
    parser.add_argument("--out", default=str(DEFAULT_MODEL), help="Where to save weights.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=0,
                        help="DataLoader workers. Keep 0 on Windows to avoid spawn cost.")
    return parser.parse_args(argv)


class BayDataset(Dataset):
    """Bay crops, with photometric augmentation applied on the training split."""

    def __init__(self, crops, labels, augment):
        self.crops = crops
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.crops)

    def __getitem__(self, idx):
        # uint8 BGR HWC -> float RGB CHW in [0, 1]
        img = self.crops[idx][:, :, ::-1].astype(np.float32) / 255.0

        if self.augment:
            rng = np.random
            if rng.rand() < 0.5:  # horizontal flip: a bay is symmetric left-right
                img = img[:, ::-1]
            img = img * rng.uniform(0.55, 1.45)                       # brightness
            mean = img.mean()
            img = (img - mean) * rng.uniform(0.6, 1.4) + mean          # contrast
            img = np.clip(img, 0.0, 1.0) ** rng.uniform(0.7, 1.4)      # gamma
            img = img + rng.normal(0.0, rng.uniform(0.0, 0.05), img.shape)  # sensor noise

        # The augmentation draws from float64 RNGs, which promotes img; conv2d
        # needs float32, so cast back before building the tensor.
        img = np.clip(img, 0.0, 1.0).astype(np.float32)
        tensor = torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))
        return tensor, int(self.labels[idx])


class OccupancyCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()

        def block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.head(self.features(x))


def metrics(y_true, y_pred):
    """Accuracy plus precision/recall/F1 for the 'occupied' class."""
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    accuracy = (tp + tn) / max(len(y_true), 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {"accuracy": accuracy, "precision": precision, "recall": recall,
            "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, targets = [], []
    for images, labels in loader:
        logits = model(images.to(device))
        preds.append(logits.argmax(1).cpu().numpy())
        targets.append(labels.numpy())
    return metrics(np.concatenate(targets), np.concatenate(preds))


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    data_path = Path(args.data)
    if not data_path.is_file():
        raise SystemExit(
            "Dataset not found: {}\nRun build_dataset.py first.".format(data_path))

    blob = np.load(data_path)
    crops, labels, split = blob["crops"], blob["labels"], blob["split"]

    loaders = {}
    for name in ("train", "val", "test"):
        sel = split == name
        dataset = BayDataset(crops[sel], labels[sel], augment=(name == "train"))
        loaders[name] = DataLoader(dataset, batch_size=args.batch_size,
                                   shuffle=(name == "train"),
                                   num_workers=args.workers)
        print("{:<5} {:>6} crops".format(name, len(dataset)))

    test_labels = labels[split == "test"]
    majority = max(test_labels.mean(), 1 - test_labels.mean())
    print("Majority-class baseline on test: {:.2%}\n".format(majority))

    device = torch.device(args.device)
    model = OccupancyCNN().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print("Model has {:,} parameters.\n".format(n_params))

    # The training split is heavily occupied-biased; weight the loss to compensate.
    train_labels = labels[split == "train"]
    freq = np.bincount(train_labels, minlength=2).astype(np.float32)
    weights = torch.tensor(freq.sum() / (2.0 * np.maximum(freq, 1)), device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_f1, best_state = -1.0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, seen = 0.0, 0
        for images, targets in loaders["train"]:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(images), targets)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(images)
            seen += len(images)
        scheduler.step()

        val = evaluate(model, loaders["val"], device)
        print("epoch {:>2}/{}  loss {:.4f}  val acc {:.2%}  val F1 {:.4f}".format(
            epoch, args.epochs, total / max(seen, 1), val["accuracy"], val["f1"]))

        if val["f1"] > best_f1:
            best_f1 = val["f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    test = evaluate(model, loaders["test"], device)
    print("\n--- Test set (bays never seen in training) ---")
    print("accuracy  {:.2%}".format(test["accuracy"]))
    print("precision {:.4f}".format(test["precision"]))
    print("recall    {:.4f}".format(test["recall"]))
    print("F1        {:.4f}".format(test["f1"]))
    print("confusion: TP {} FP {} FN {} TN {}".format(
        test["tp"], test["fp"], test["fn"], test["tn"]))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "test_metrics": test}, out)
    print("\nSaved {}".format(out))


if __name__ == "__main__":
    main()
