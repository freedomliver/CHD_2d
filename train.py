"""
Train CHD 2D ResNet50 regression network.

Input: 421x421 radial-filled diffraction patterns (single-channel).
Output: 9-dim label vector [C1-C6, C1-C2, C1-C3, C1-C5, C6-C5, C6-C4, C6-C2, h_C1, h_C6].

Resume training:  --resume <ckpt_path>
Init weights:     --init_ckpt <ckpt_path>
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import config as cfg
import functions as fn


# ============================================================
# Logging helper
# ============================================================

def log(msg: str) -> None:
    print(msg, flush=True)


# ============================================================
# Dataset
# ============================================================

class H5Dataset2D(Dataset):
    """
    Loads a 2D diffraction pattern H5 file.

    H5 layout:
        "x"  -> (N, H, W)  float32
        "y"  -> (N, 9)     float32

    Normalisation is applied on-the-fly via scalar x_mean/x_std and
    per-dimension y_mean/y_std arrays.  When in_memory=True the entire
    dataset is loaded into RAM as float32 tensors once at construction.
    """

    def __init__(
        self,
        h5_path: Path,
        x_mean: float,
        x_std: float,
        y_mean: np.ndarray,
        y_std: np.ndarray,
        max_samples: Optional[int] = None,
        in_memory: bool = False,
    ) -> None:
        self.h5_path = Path(h5_path)
        self.x_mean = float(x_mean)
        self.x_std = float(x_std)
        self.y_mean = np.asarray(y_mean, dtype=np.float32)
        self.y_std = np.asarray(y_std, dtype=np.float32)
        self.max_samples = max_samples
        self.in_memory = in_memory

        # Determine dataset length without loading all data.
        with h5py.File(self.h5_path, "r") as h5f:
            n_total = h5f["x"].shape[0]
        self.n = n_total if max_samples is None else min(max_samples, n_total)

        if in_memory:
            log(f"[data] Loading {self.h5_path} into RAM (max_samples={max_samples})...")
            with h5py.File(self.h5_path, "r") as h5f:
                x_raw = np.array(h5f["x"][: self.n], dtype=np.float32)
                y_raw = np.array(h5f["y"][: self.n], dtype=np.float32)
            self._x = torch.from_numpy(x_raw)   # (N, H, W)
            self._y = torch.from_numpy(y_raw)   # (N, 9)
            log(f"[data]   cached {self.n} samples, x={self._x.shape}, y={self._y.shape}")
        else:
            self._x = None
            self._y = None
            log(f"[data] H5Dataset2D: {self.h5_path.name}, {self.n} samples (lazy)")

    # ----------------------------------------------------------

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        if self.in_memory:
            x = self._x[idx]   # (H, W)
            y = self._y[idx]   # (9,)
        else:
            with h5py.File(self.h5_path, "r") as h5f:
                x = torch.from_numpy(np.array(h5f["x"][idx], dtype=np.float32))
                y = torch.from_numpy(np.array(h5f["y"][idx], dtype=np.float32))

        # Normalise x
        x = (x - self.x_mean) / self.x_std
        # Normalise y
        y_mean_t = torch.from_numpy(self.y_mean)
        y_std_t = torch.from_numpy(self.y_std)
        y = (y - y_mean_t) / y_std_t

        # Add channel dimension: (H, W) -> (1, H, W)
        return x.unsqueeze(0), y


# ============================================================
# Loss
# ============================================================

def weighted_smooth_l1(
    pred: torch.Tensor,
    target: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """
    Manual SmoothL1 with per-dimension weights.

    For each element d = |pred - target|:
        d < 1  =>  0.5 * d^2
        d >= 1 =>  d - 0.5

    Multiply element-wise by weights[None, :], then return mean over all
    elements.
    """
    diff = pred - target
    abs_d = diff.abs()
    smooth_l1 = torch.where(abs_d < 1.0, 0.5 * diff * diff, abs_d - 0.5)
    return (smooth_l1 * weights[None, :]).mean()


# ============================================================
# Evaluation
# ============================================================

def evaluate(
    model: nn.Module,
    loader: DataLoader,
    y_mean: np.ndarray,
    y_std: np.ndarray,
    device: torch.device,
    label_names: List[str],
) -> Dict:
    """
    Run validation and return metrics in physical units (Angstrom).

    Returns:
        dict with keys:
            val_mae   - mean MAE across all 9 dimensions
            key_mae   - MAE of dim 0 (C1-C6, the breaking bond)
            per_dim   - ndarray (9,), per-dimension MAE
    """
    model.eval()
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []

    y_mean_t = torch.from_numpy(y_mean.astype(np.float32)).to(device)
    y_std_t = torch.from_numpy(y_std.astype(np.float32)).to(device)

    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            pred = model(xb)

            # Denormalise to physical units
            pred_phys = pred * y_std_t + y_mean_t
            tgt_phys = yb * y_std_t + y_mean_t

            all_preds.append(pred_phys.cpu().numpy())
            all_targets.append(tgt_phys.cpu().numpy())

    preds_np = np.concatenate(all_preds, axis=0)       # (N, 9)
    targets_np = np.concatenate(all_targets, axis=0)   # (N, 9)

    per_dim = np.abs(preds_np - targets_np).mean(axis=0)   # (9,)
    val_mae = float(per_dim.mean())
    key_mae = float(per_dim[0])  # C1-C6

    return {
        "val_mae": val_mae,
        "key_mae": key_mae,
        "per_dim": per_dim,
    }


# ============================================================
# Checkpoint helpers
# ============================================================

def save_inference_ckpt(
    path: Path,
    model: nn.Module,
    args: argparse.Namespace,
    norm_json: dict,
    label_names: List[str],
) -> None:
    """Save a self-contained inference checkpoint (no optimizer state)."""
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_arch": args.arch,
            "norm_json": str(Path(args.norm_json)),
            "config": {
                "label_dim": cfg.LABEL_FLAT_DIM,
                "label_names": label_names,
                "label_atoms": cfg.LABEL_ATOMS,
                "pattern_size": cfg.PATTERN_SIZE,
            },
        },
        path,
    )


def save_resume_ckpt(
    path: Path,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    scheduler,
    scaler,
    epoch: int,
    best_val_mae: float,
    patience_counter: int,
    global_step: int,
    args: argparse.Namespace,
    norm_json: dict,
    label_names: List[str],
) -> None:
    """Save a full resume checkpoint (model + optimizer + training state)."""
    torch.save(
        {
            "model_state": model.state_dict(),
            "opt_state": opt.state_dict(),
            "scheduler_state": scheduler.state_dict(),
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            "epoch": epoch,
            "best_val_mae": best_val_mae,
            "patience_counter": patience_counter,
            "global_step": global_step,
            "model_arch": args.arch,
            "norm_json": str(Path(args.norm_json)),
            "config": {
                "label_dim": cfg.LABEL_FLAT_DIM,
                "label_names": label_names,
                "label_atoms": cfg.LABEL_ATOMS,
                "pattern_size": cfg.PATTERN_SIZE,
            },
            "train_args": vars(args),
        },
        path,
    )


# ============================================================
# Main
# ============================================================

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Train CHD 2D ResNet50 regression model."
    )

    # Required paths
    ap.add_argument("--train_h5", type=str, required=True, help="Path to training H5 file")
    ap.add_argument("--val_h5", type=str, required=True, help="Path to validation H5 file")
    ap.add_argument("--norm_json", type=str, required=True, help="Path to normalization JSON")
    ap.add_argument("--out_ckpt", type=str, required=True, help="Output inference checkpoint path")

    # Architecture
    ap.add_argument("--arch", type=str, default="resnet50", help="Model architecture (default: resnet50)")

    # Training hyperparameters
    ap.add_argument("--epochs", type=int, default=22)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2.0e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--warmup_epochs", type=int, default=3)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--grad_clip", type=float, default=1.0)

    # Data
    ap.add_argument("--seed", type=int, default=cfg.GEN_RANDOM_SEED)
    ap.add_argument("--max_samples", type=int, default=None)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--in_memory", action="store_true", help="Load dataset into RAM")

    # Resume / init
    ap.add_argument("--resume", type=str, default=None, help="Resume checkpoint path")
    ap.add_argument("--init_ckpt", type=str, default=None, help="Init model weights from checkpoint")

    # Per-epoch saves
    ap.add_argument("--save_each_epoch_dir", type=str, default=None,
                    help="Directory to save per-epoch inference checkpoints")

    # AMP
    ap.add_argument("--no_amp", action="store_true", help="Disable automatic mixed precision")

    # Best-model metric
    ap.add_argument("--best_metric", type=str, default="key_mae",
                    choices=["val_mae", "key_mae"],
                    help="Metric used to select the best checkpoint")

    args = ap.parse_args()

    if args.init_ckpt and args.resume:
        raise ValueError("--init_ckpt and --resume are mutually exclusive")

    # Seed
    fn.set_global_seed(args.seed)

    # Device
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    log(f"[train] device={device}, arch={args.arch}")

    # AMP: only on CUDA
    use_amp = (not args.no_amp) and (device.type == "cuda")
    scaler = torch.cuda.amp.GradScaler() if use_amp else None
    log(f"[train] AMP={'enabled' if use_amp else 'disabled'}")

    # Load normalization JSON directly to get scalar x_mean/x_std
    with open(args.norm_json, "r", encoding="utf-8") as fj:
        norm_json = json.load(fj)

    x_mean = float(norm_json["x_mean"][0])
    x_std = float(norm_json["x_std"][0])
    y_mean = np.asarray(norm_json["y_mean"], dtype=np.float32)  # (9,)
    y_std = np.asarray(norm_json["y_std"], dtype=np.float32)    # (9,)

    log(f"[norm] x_mean={x_mean:.4f}, x_std={x_std:.4f}")
    log(f"[norm] y_mean={y_mean}")
    log(f"[norm] y_std={y_std}")

    # Datasets
    ds_tr = H5Dataset2D(
        h5_path=args.train_h5,
        x_mean=x_mean, x_std=x_std,
        y_mean=y_mean, y_std=y_std,
        max_samples=args.max_samples,
        in_memory=args.in_memory,
    )
    val_max = args.max_samples // 10 if args.max_samples is not None else None
    ds_va = H5Dataset2D(
        h5_path=args.val_h5,
        x_mean=x_mean, x_std=x_std,
        y_mean=y_mean, y_std=y_std,
        max_samples=val_max,
        in_memory=args.in_memory,
    )
    log(f"[train] train={len(ds_tr)}, val={len(ds_va)}")

    pin = device.type == "cuda"
    dl_tr = DataLoader(
        ds_tr, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=pin,
        persistent_workers=(args.num_workers > 0),
    )
    dl_va = DataLoader(
        ds_va, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=pin,
        persistent_workers=(args.num_workers > 0),
    )

    # Model
    model = fn.build_model(args.arch, out_dim=cfg.LABEL_FLAT_DIM).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"[train] model params: {n_params:,}")

    # Optimizer
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    # LR schedule: linear warmup + cosine annealing (step-level)
    warmup_steps = args.warmup_epochs * len(dl_tr)
    total_steps = args.epochs * len(dl_tr)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # CHD loss weights: [C1-C6, C1-C2, C1-C3, C1-C5, C6-C5, C6-C4, C6-C2, h_C1, h_C6]
    raw_weights = torch.tensor(
        [3.0, 1.5, 2.0, 2.0, 1.5, 2.0, 2.0, 1.5, 1.5],
        dtype=torch.float32, device=device,
    )
    loss_weights = raw_weights / raw_weights.sum() * len(raw_weights)

    # Training state
    start_epoch = 1
    best_metric_val = float("inf")
    patience_counter = 0
    global_step = 0

    # Init weights from a prior checkpoint (no optimizer state)
    if args.init_ckpt:
        init_path = Path(args.init_ckpt)
        log(f"[train] Initialising model weights from {init_path}")
        ckpt_init = torch.load(init_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt_init["model_state"], strict=True)

    # Resume full training state
    if args.resume:
        resume_path = Path(args.resume)
        log(f"[train] Resuming from {resume_path}")
        ckpt_r = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt_r["model_state"])
        opt.load_state_dict(ckpt_r["opt_state"])
        scheduler.load_state_dict(ckpt_r["scheduler_state"])
        if scaler is not None and ckpt_r.get("scaler_state") is not None:
            scaler.load_state_dict(ckpt_r["scaler_state"])
        start_epoch = ckpt_r["epoch"] + 1
        best_metric_val = ckpt_r["best_val_mae"]
        patience_counter = ckpt_r["patience_counter"]
        global_step = ckpt_r["global_step"]
        log(
            f"[train] Resumed: start_epoch={start_epoch}, "
            f"best_val_mae={best_metric_val:.4f} A"
        )

    # Output paths
    out_ckpt = Path(args.out_ckpt)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    resume_ckpt = out_ckpt.with_suffix(".resume.pt")

    epoch_ckpt_dir = Path(args.save_each_epoch_dir) if args.save_each_epoch_dir else None
    if epoch_ckpt_dir is not None:
        epoch_ckpt_dir.mkdir(parents=True, exist_ok=True)

    label_names = cfg.LABEL_PAIR_NAMES

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    log("[train] Starting training loop...")

    for ep in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_losses: List[float] = []

        for batch_idx, (xb, yb) in enumerate(dl_tr, 1):
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)

            if use_amp:
                with torch.cuda.amp.autocast():
                    pred = model(xb)
                    loss = weighted_smooth_l1(pred, yb, loss_weights)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
                scaler.step(opt)
                scaler.update()
            else:
                pred = model(xb)
                loss = weighted_smooth_l1(pred, yb, loss_weights)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
                opt.step()

            scheduler.step()
            global_step += 1
            tr_losses.append(float(loss.item()))

            if batch_idx % 50 == 0 or batch_idx == len(dl_tr):
                recent_loss = float(np.mean(tr_losses[-50:]))
                lr_now = opt.param_groups[0]["lr"]
                log(
                    f"  ep{ep} [{batch_idx}/{len(dl_tr)}] "
                    f"loss={recent_loss:.6f} lr={lr_now:.2e}"
                )

        # Validation
        metrics = evaluate(model, dl_va, y_mean, y_std, device, label_names)
        val_mae = metrics["val_mae"]
        key_mae = metrics["key_mae"]
        per_dim = metrics["per_dim"]

        tr_loss = float(np.mean(tr_losses))
        dt = time.time() - t0

        # Select metric for early stopping and best-model tracking
        tracked = key_mae if args.best_metric == "key_mae" else val_mae

        improved_tag = ""
        if tracked < best_metric_val:
            best_metric_val = tracked
            patience_counter = 0
            save_inference_ckpt(out_ckpt, model, args, norm_json, label_names)
            improved_tag = " *BEST*"
        else:
            patience_counter += 1

        dim_str = " ".join(
            f"{label_names[i]}={per_dim[i]:.4f}" for i in range(len(per_dim))
        )
        log(
            f"[ep {ep:03d}/{args.epochs}] train_loss={tr_loss:.6f} | "
            f"val_mae={val_mae:.4f}A key_mae={key_mae:.4f}A | "
            f"{dim_str} | {dt:.1f}s{improved_tag}"
        )

        # Resume checkpoint (always saved)
        save_resume_ckpt(
            resume_ckpt, model, opt, scheduler, scaler,
            ep, best_metric_val, patience_counter, global_step,
            args, norm_json, label_names,
        )

        # Per-epoch inference checkpoint (optional)
        if epoch_ckpt_dir is not None:
            epoch_ckpt_path = epoch_ckpt_dir / f"epoch_{ep:03d}.pt"
            save_inference_ckpt(epoch_ckpt_path, model, args, norm_json, label_names)

        if patience_counter >= args.patience:
            log(f"[train] Early stopping at epoch {ep} (patience={args.patience})")
            break

    log(f"[train] Done. Best {args.best_metric}: {best_metric_val:.4f} A, saved to {out_ckpt}")


if __name__ == "__main__":
    main()
