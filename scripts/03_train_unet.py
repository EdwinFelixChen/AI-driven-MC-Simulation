"""Train the 3D U-Net to imitate Monte Carlo dose.

Usage: python scripts/03_train_unet.py [--epochs 40] [--device cuda]
Runs on CPU (~15-30 min for 40 epochs); much faster on a GPU (e.g. Google Colab).
"""
import argparse
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mcdose.ai.data import load_split   # noqa: E402
from mcdose.ai.unet import UNet3D       # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--batch", type=int, default=4)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = p.parse_args()
torch.manual_seed(0)

X, Y, _, _ = load_split(ROOT / "data" / "train.npz")
scale = float(np.mean(Y.reshape(len(Y), -1).max(axis=1)))   # typical max dose
Y = Y / scale                                                 # targets ~O(1)
n_val = max(1, len(X) // 10)
Xtr, Ytr = torch.from_numpy(X[n_val:]), torch.from_numpy(Y[n_val:])
Xva, Yva = torch.from_numpy(X[:n_val]), torch.from_numpy(Y[:n_val])
print(f"train {len(Xtr)}  val {len(Xva)}  device {a.device}")

model = UNet3D().to(a.device)
print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
steps = a.epochs * ((len(Xtr) + a.batch - 1) // a.batch)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)
# MSE: with noisy MC targets, minimising squared error makes the network learn
# the *average* dose, i.e. it averages out the Monte Carlo noise.
loss_fn = torch.nn.MSELoss()

history = {"train": [], "val": []}
for epoch in range(a.epochs):
    t0 = time.time()
    model.train()
    perm = torch.randperm(len(Xtr))
    total = 0.0
    for i in range(0, len(Xtr), a.batch):
        idx = perm[i:i + a.batch]
        x, y = Xtr[idx].to(a.device), Ytr[idx].to(a.device)
        # augmentation: physics is symmetric under mirroring in x and y
        if torch.rand(1) < 0.5:
            x, y = x.flip(2), y.flip(1)
        if torch.rand(1) < 0.5:
            x, y = x.flip(3), y.flip(2)
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        total += loss.item() * len(idx)
    model.eval()
    with torch.no_grad():
        val = sum(loss_fn(model(Xva[i:i + 8].to(a.device)), Yva[i:i + 8].to(a.device)).item()
                  * len(Xva[i:i + 8]) for i in range(0, len(Xva), 8)) / len(Xva)
    history["train"].append(total / len(Xtr))
    history["val"].append(val)
    print(f"epoch {epoch + 1:3d}  train {history['train'][-1]:.5f}  val {val:.5f}  "
          f"({time.time() - t0:.0f} s)")

(ROOT / "models").mkdir(exist_ok=True)
torch.save({"state_dict": model.state_dict(), "scale": scale}, ROOT / "models" / "unet.pt")
(ROOT / "figures").mkdir(exist_ok=True)
plt.figure(figsize=(5, 3.5))
plt.semilogy(history["train"], label="train")
plt.semilogy(history["val"], label="validation")
plt.xlabel("epoch"), plt.ylabel("MSE (normalised dose)"), plt.legend(), plt.tight_layout()
plt.savefig(ROOT / "figures" / "training_curve.png", dpi=130)
print("saved models/unet.pt and figures/training_curve.png")
