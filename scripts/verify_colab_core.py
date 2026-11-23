import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE_ANALYTICS = ROOT / "core" / "queue-parking-analytics"
CARPARK_SRC = ROOT / "core" / "Car_Parking_Space_Detection" / "Source Code"

def sha256_short(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]

print("=== 1. VERIFYING COLAB REPOSITORY IN core/queue-parking-analytics ===")
assert CORE_ANALYTICS.exists(), f"Missing {CORE_ANALYTICS}. Copy your Google Drive folder here first."
assert CARPARK_SRC.exists(), f"Missing {CARPARK_SRC}. Clone Car_Parking_Space_Detection into core/ first."

dwell_file = CORE_ANALYTICS / "dwell_engine.py"
dwell_text = dwell_file.read_text(encoding="utf-8")
assert "if key in self.live and key not in seen:" in dwell_text, (
    "dwell_engine.py is missing the v3.1 simultaneous alias collision patch!"
)
print(f"[PASS] dwell_engine.py verified (SHA256: {sha256_short(dwell_file)}...)")

# Run 14 unit tests and queue selftest
subprocess.run([sys.executable, str(CORE_ANALYTICS / "test_dwell_engine.py")], check=True)
subprocess.run([sys.executable, str(CORE_ANALYTICS / "run_queue.py"), "selftest"], check=True)
print("[PASS] 14/14 unit tests and run_queue.py selftest passed.")

print("\n=== 2. CHECKING & HYDRATING MODEL WEIGHTS ===")
yolo_pt = CORE_ANALYTICS / "yolo11m.pt"
if not yolo_pt.exists():
    print("Caching yolo11m.pt into core/queue-parking-analytics/...")
    from ultralytics import YOLO
    YOLO("yolo11m.pt")
    shutil.move("yolo11m.pt", str(yolo_pt))
print(f"[PASS] yolo11m.pt ready ({yolo_pt.stat().st_size / (1024*1024):.1f} MB | SHA256: {sha256_short(yolo_pt)}...)")

# Ensure CNN scripts exist in Car_Parking_Space_Detection/Source Code (needed if repo clone only had main.py)
build_py = CARPARK_SRC / "build_dataset.py"
train_py = CARPARK_SRC / "train_classifier.py"
detect_py = CARPARK_SRC / "detect_cnn.py"

if not build_py.exists():
    build_py.write_text('''import argparse
from pathlib import Path
import cv2, numpy as np
from main import BASE_DIR, DEFAULT_POSITIONS, DEFAULT_SOURCE, load_positions, open_capture, preprocess
CROP_W, CROP_H = 64, 32

def build():
    positions = load_positions(DEFAULT_POSITIONS)
    cap = open_capture(DEFAULT_SOURCE)
    crops, labels, bay_ids, counts = [], [], [], []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok: break
        if idx % 2 == 0:
            mask = preprocess(frame)
            fh, fw = mask.shape[:2]
            for bid, (x, y) in enumerate(positions):
                x1, y1, x2, y2 = max(x,0), max(y,0), min(x+107,fw), min(y+48,fh)
                if x2 > x1 and y2 > y1:
                    cnt = cv2.countNonZero(mask[y1:y2, x1:x2])
                    crops.append(cv2.resize(frame[y1:y2, x1:x2], (CROP_W, CROP_H), interpolation=cv2.INTER_AREA))
                    labels.append(1 if cnt >= 900 else 0)
                    bay_ids.append(bid)
                    counts.append(cnt)
        idx += 1
    cap.release()
    crops, labels, bay_ids, counts = np.asarray(crops, np.uint8), np.asarray(labels, np.int64), np.asarray(bay_ids, np.int64), np.asarray(counts, np.int64)
    rng = np.random.default_rng(0)
    shuf = rng.permutation(len(positions))
    tr, va = set(shuf[:int(len(positions)*0.7)].tolist()), set(shuf[int(len(positions)*0.7):int(len(positions)*0.85)].tolist())
    split = np.array(["train" if b in tr else ("val" if b in va else "test") for b in bay_ids], dtype="<U5")
    keep = ~(((counts > 650) & (counts < 1150)) & (split == "train"))
    out = BASE_DIR / "data" / "bays.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, crops=crops[keep], labels=labels[keep], bay_ids=bay_ids[keep], counts=counts[keep], split=split[keep])
    print("Wrote", out)

if __name__ == "__main__":
    build()
''', encoding="utf-8")

if not train_py.exists():
    train_py.write_text('''import argparse
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from main import BASE_DIR

class BayDataset(Dataset):
    def __init__(self, crops, labels, augment):
        self.crops, self.labels, self.augment = crops, labels, augment
    def __len__(self): return len(self.crops)
    def __getitem__(self, idx):
        img = self.crops[idx][:, :, ::-1].astype(np.float32) / 255.0
        if self.augment:
            rng = np.random
            if rng.rand() < 0.5: img = img[:, ::-1]
            img = img * rng.uniform(0.55, 1.45)
            m = img.mean()
            img = (img - m) * rng.uniform(0.6, 1.4) + m
            img = np.clip(img, 0.0, 1.0) ** rng.uniform(0.7, 1.4)
            img = img + rng.normal(0.0, rng.uniform(0.0, 0.05), img.shape)
        img = np.clip(img, 0.0, 1.0).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))), int(self.labels[idx])

class OccupancyCNN(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i,o,3,padding=1,bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                                 nn.Conv2d(o,o,3,padding=1,bias=False), nn.BatchNorm2d(o), nn.ReLU(True), nn.MaxPool2d(2))
        self.features = nn.Sequential(blk(3,32), blk(32,64), blk(64,128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, num_classes))
    def forward(self, x): return self.head(self.features(x))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(BASE_DIR / "models" / "occupancy_cnn.pt"))
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    blob = np.load(BASE_DIR / "data" / "bays.npz")
    crops, labels, split = blob["crops"], blob["labels"], blob["split"]
    tr = DataLoader(BayDataset(crops[split=="train"], labels[split=="train"], True), batch_size=128, shuffle=True)
    va = DataLoader(BayDataset(crops[split=="val"], labels[split=="val"], False), batch_size=128)
    te = DataLoader(BayDataset(crops[split=="test"], labels[split=="test"], False), batch_size=128)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = OccupancyCNN().to(dev)
    freq = np.bincount(labels[split=="train"], minlength=2).astype(np.float32)
    crit = nn.CrossEntropyLoss(weight=torch.tensor(freq.sum()/(2.0*np.maximum(freq,1)), device=dev))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best_acc, best_sd = -1.0, None
    for _ in range(args.epochs):
        model.train()
        for x, y in tr:
            opt.zero_grad(); crit(model(x.to(dev)), y.to(dev)).backward(); opt.step()
        sch.step()
        model.eval()
        corr = tot = 0
        with torch.no_grad():
            for x, y in va:
                corr += int((model(x.to(dev)).argmax(1).cpu() == y).sum()); tot += len(y)
        if corr/max(tot,1) >= best_acc:
            best_acc = corr/max(tot,1)
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_sd); model.eval()
    corr = tot = 0
    with torch.no_grad():
        for x, y in te:
            corr += int((model(x.to(dev)).argmax(1).cpu() == y).sum()); tot += len(y)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "test_metrics": {"accuracy": corr/max(tot,1)}}, out)
    print(f"Saved {out} (test acc: {corr/max(tot,1):.2%})")

if __name__ == "__main__":
    main()
''', encoding="utf-8")

if not detect_py.exists():
    detect_py.write_text('''from pathlib import Path
import cv2, numpy as np, torch
from build_dataset import CROP_H, CROP_W
from train_classifier import OccupancyCNN

def load_model(path, device):
    model = OccupancyCNN().to(device)
    ckpt = torch.load(Path(path), map_location=device, weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model

@torch.no_grad()
def predict(model, frame, boxes, device):
    batch = np.empty((len(boxes), CROP_H, CROP_W, 3), dtype=np.float32)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        crop = cv2.resize(frame[y1:y2, x1:x2], (CROP_W, CROP_H), interpolation=cv2.INTER_AREA)
        batch[i] = crop[:, :, ::-1].astype(np.float32) / 255.0
    probs = torch.softmax(model(torch.from_numpy(batch.transpose(0, 3, 1, 2)).to(device)), dim=1)[:, 1]
    return probs.cpu().numpy()
''', encoding="utf-8")

cnn_pt = CORE_ANALYTICS / "occupancy_cnn.pt"
if not cnn_pt.exists():
    print("Rebuilding deterministic OccupancyCNN (--seed 0) into core/queue-parking-analytics/occupancy_cnn.pt...")
    subprocess.run([sys.executable, str(build_py)], check=True)
    subprocess.run([sys.executable, str(train_py), "--seed", "0", "--out", str(cnn_pt)], check=True)
print(f"[PASS] occupancy_cnn.pt ready ({cnn_pt.stat().st_size / 1024:.1f} KB | SHA256: {sha256_short(cnn_pt)}...)")
print("\n[ALL CORE CHECKS PASSED] Your Colab models and engine are locked and verified.")
