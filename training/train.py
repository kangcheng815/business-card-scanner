"""Train the card segmenter on synthetic pages (run with training\\.venv, CPU only).

    training\\.venv\\Scripts\\python.exe training\\train.py [--steps 6000] [--workers 6] [--resume]

Before the first run:
    .venv\\Scripts\\python.exe training\\export_real_cards.py      (real card crops, optional)
    .venv\\Scripts\\python.exe training\\synth.py render-bank 1500  (synthetic cards)

Writes training/work/ckpt.pt as it goes and app/models/card_seg.onnx at the end.
"""
from __future__ import annotations

import argparse
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "training"))

import synth  # noqa: E402

CROP = 448
CKPT = synth.WORK / "ckpt.pt"
ONNX_OUT = ROOT / "app" / "models" / "card_seg.onnx"


# ------------------------------------------------------------------ model

class Block(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class CardNet(nn.Module):
    """U-Net: stride-2 stem, 5 more halvings (receptive field covers a whole card), 2 output maps."""

    def __init__(self, ch=(16, 32, 48, 64, 96, 128)):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, ch[0], 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(ch[0]),
                                  nn.ReLU(inplace=True), Block(ch[0], ch[0]))
        self.down = nn.ModuleList([Block(ch[i - 1], ch[i]) for i in range(1, len(ch))])
        self.up = nn.ModuleList([Block(ch[i] + ch[i - 1], ch[i - 1]) for i in range(len(ch) - 1, 0, -1)])
        self.head = nn.Conv2d(ch[0], 2, 1)

    def forward(self, x):
        skips = [self.stem(x)]
        for blk in self.down:
            skips.append(blk(F.max_pool2d(skips[-1], 2)))
        y = skips.pop()
        for blk in self.up:
            y = F.interpolate(y, scale_factor=2.0, mode="bilinear", align_corners=False)
            y = blk(torch.cat([y, skips.pop()], 1))
        y = self.head(y)
        return F.interpolate(y, scale_factor=2.0, mode="bilinear", align_corners=False)


# ------------------------------------------------------------------ data

def to_input(img: np.ndarray) -> np.ndarray:
    return ((img.astype(np.float32) / 255.0 - 0.5) / 0.25).transpose(2, 0, 1)


class Pages(torch.utils.data.IterableDataset):
    def __init__(self, seed: int = 0, crops_per_page: int = 2):
        self.seed, self.k = seed, crops_per_page

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info else 0
        cv2.setNumThreads(1)
        rng = random.Random(self.seed * 1000 + wid + int(time.time()))
        bank = synth.Bank()
        while True:
            img, mask, core, _ = synth.make_page(rng, bank)
            s = rng.uniform(0.7, 1.3)
            if abs(s - 1) > 0.02:
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
                mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
                core = cv2.resize(core, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            H, W = img.shape[:2]
            ph, pw = max(0, CROP - H), max(0, CROP - W)
            if ph or pw:
                img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REPLICATE)
                mask = cv2.copyMakeBorder(mask, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
                core = cv2.copyMakeBorder(core, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
                H, W = img.shape[:2]
            for _ in range(self.k):
                y, x = rng.randint(0, H - CROP), rng.randint(0, W - CROP)
                a, b, c = img[y:y + CROP, x:x + CROP], mask[y:y + CROP, x:x + CROP], core[y:y + CROP, x:x + CROP]
                r = rng.randint(0, 3)
                a, b, c = np.rot90(a, r), np.rot90(b, r), np.rot90(c, r)
                yield (torch.from_numpy(to_input(np.ascontiguousarray(a))),
                       torch.from_numpy(np.stack([b, c]).astype(np.float32)))


def val_set(n: int = 48, seed: int = 12345):
    rng = random.Random(seed)
    bank = synth.Bank()
    return [synth.make_page(rng, bank) for _ in range(n)]


# ------------------------------------------------------------------ training

def loss_fn(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="mean")
    p = torch.sigmoid(logits)
    inter = (p * target).sum((2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((2, 3)) + target.sum((2, 3)) + 1)
    w = torch.tensor([1.0, 1.5])  # the core map decides the count: weigh it more
    return bce + (dice.mean(0) * w).sum() / w.sum()


def pad64(img):
    h, w = img.shape[:2]
    return cv2.copyMakeBorder(img, 0, -h % 64, 0, -w % 64, cv2.BORDER_REPLICATE), (h, w)


@torch.no_grad()
def evaluate(model, pages):
    from app import cardnet

    model.eval()
    ious, exact, total = [], 0, 0
    for img, mask, core, quads in pages:
        x, (h, w) = pad64(img)
        out = torch.sigmoid(model(torch.from_numpy(to_input(x))[None]))[0, :, :h, :w].numpy()
        pc = out[1] > 0.5
        ious.append((pc & (core > 0)).sum() / max(1, (pc | (core > 0)).sum()))
        found = cardnet.quads_from_maps(out[0], out[1])
        truth = []
        for q in quads:  # cards fully (or nearly) on the page and card-shaped
            inside = (q[:, 0] >= -2).all() and (q[:, 1] >= -2).all() and (q[:, 0] <= w + 2).all() and (q[:, 1] <= h + 2).all()
            truth.append(inside)
        n_true = sum(truth)
        exact += int(abs(len(found) - n_true) == 0)
        total += 1
    model.train()
    return float(np.mean(ious)), exact / total


def export_onnx(model, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    model.eval()
    dummy = torch.zeros(1, 3, 512, 384)
    torch.onnx.export(model, dummy, str(path), input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {2: "h", 3: "w"}, "logits": {2: "h", 3: "w"}},
                      opset_version=17, dynamo=False)
    model.train()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=12)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--export-only", metavar="ONNX", help="write the latest checkpoint to this .onnx file and stop")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)

    model = CardNet()
    if args.export_only:
        model.load_state_dict(torch.load(CKPT, weights_only=False)["model"])
        export_onnx(model, Path(args.export_only))
        print("saved", args.export_only)
        return
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    start = 0
    if args.resume and CKPT.exists():
        ck = torch.load(CKPT, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        start = ck["step"]
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M, from step {start}", flush=True)

    sched = lambda step: 0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps)))  # noqa: E731
    loader = torch.utils.data.DataLoader(Pages(), batch_size=args.batch, num_workers=args.workers,
                                         persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None)
    pages = val_set()
    t0, run = time.time(), 0.0
    step = start
    for x, y in loader:
        if step >= args.steps:
            break
        warm = min(1.0, (step + 1) / 200)
        for g in opt.param_groups:
            g["lr"] = args.lr * warm * max(0.02, sched(step))
        loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        run = 0.98 * run + 0.02 * loss.item() if step > start else loss.item()
        step += 1
        if step % 50 == 0:
            print(f"step {step} loss {run:.4f} lr {opt.param_groups[0]['lr']:.5f} {time.time() - t0:.0f}s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            iou, acc = evaluate(model, pages)
            print(f"  eval step {step}: core IoU {iou:.3f}, exact count {acc:.2%}", flush=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, CKPT)
    export_onnx(model, ONNX_OUT)
    print("saved", ONNX_OUT, flush=True)


if __name__ == "__main__":
    main()
