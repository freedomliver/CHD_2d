"""
CHD 2D training data generator — 421x421 radial-filled diffraction patterns

Pipeline per sample:
  1. Sample backbone (ring-opening of C1-C6 bond)
  2. Compute 1D DeltasM = sM(struct) - sM(equilibrium)   [681 pts]
  3. Add noise to 1D DeltasM
  4. Radial-fill 1D signal into 2D circular pattern (421x421)
  5. Subtract 2D ground pattern, clip to [clip_lo, clip_hi]
  6. Write (N,H,W) "x" and (N,9) "y" to H5 with gzip compression

Normalization: scalar x_mean/x_std computed over all pixels of all training samples.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np

import config as cfg
import functions as fn


def get_rss_mb() -> float:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024


def log(msg: str) -> None:
    print(msg, flush=True)


def generate_dataset_to_h5_2d(
    h5_path: Path,
    n_samples: int,
    seed: int,
    chunk_size: int = 1000,
    max_tries_factor: int = 50,
    equil_fraction: float = 0.0,
    pattern_size: int = cfg.PATTERN_SIZE,
    pattern_scale: float = cfg.PATTERN_SCALE,
    s_pixel: float = cfg.S_PIXEL,
    use_2d_ground: bool = True,
    clip: bool = True,
    clip_lo: float = -9.0,
    clip_hi: float = 9.0,
) -> dict:
    """
    Generate a 2D diffraction pattern dataset and write it to an H5 file.

    Parameters
    ----------
    h5_path : Path
        Output H5 file path.
    n_samples : int
        Number of samples to generate.
    seed : int
        RNG seed.
    chunk_size : int
        Number of samples per H5 write chunk.
    max_tries_factor : int
        Maximum rejection-sampling tries = n_samples * max_tries_factor.
    equil_fraction : float
        Fraction of samples drawn near equilibrium.
    pattern_size : int
        2D pattern side length in pixels (square).
    pattern_scale : float
        Angstrom^-1 per pixel.
    s_pixel : float
        Radial index step size matching the 1D s grid spacing.
    use_2d_ground : bool
        If True, subtract the 2D equilibrium ground pattern before clip.
    clip : bool
        If True, clip the pattern values to [clip_lo, clip_hi].
    clip_lo, clip_hi : float
        Clip range when clip=True.

    Returns
    -------
    dict with keys:
        x_mean, x_std  : scalar float (mean/std over all pixels)
        y_mean, y_std  : (9,) float arrays
        n_collected    : int
    """
    rng = np.random.default_rng(seed)
    h5_path.parent.mkdir(parents=True, exist_ok=True)

    # Build radial index once
    radial_idx = fn.build_radial_index(
        pattern_size=pattern_size,
        pattern_scale=pattern_scale,
        s_pixel=s_pixel,
        s_len=cfg.S_LEN,
    )

    # Precompute equilibrium ground signal and 2D ground pattern
    coords_eq, _, elems_eq = fn.build_full_coords_with_locked_H(cfg.CHD_BASE_COORDS_ANG)
    sM_ground_1d = fn.compute_1d_scattering_signal(coords_eq, elems_eq)
    log(
        f"[gen2d] sM_ground_1d computed "
        f"(std in [1.5,9] = {sM_ground_1d[(cfg.S_GRID >= 1.5) & (cfg.S_GRID <= 9.0)].std():.4f})"
    )

    if use_2d_ground:
        ground_2d = fn.compute_ground_pattern_2d(radial_idx)
        log(f"[gen2d] 2D ground pattern computed (shape={ground_2d.shape})")
    else:
        ground_2d = None

    H, W = pattern_size, pattern_size
    max_tries = int(n_samples * max_tries_factor)
    tries = 0
    total_collected = 0
    rejected = 0

    # Online statistics: accumulate scalar sum and sum-of-squares over all pixels
    # For per-sample scalar: treat every pixel as one observation
    x_pixel_sum: float = 0.0
    x_pixel_sq_sum: float = 0.0
    x_pixel_count: int = 0

    y_sum = np.zeros(cfg.LABEL_FLAT_DIM, dtype=np.float64)
    y_sq_sum = np.zeros(cfg.LABEL_FLAT_DIM, dtype=np.float64)

    t0 = time.time()
    last_log_time = t0

    with h5py.File(h5_path, "w") as h5f:
        chunk_s = min(chunk_size, max(1, n_samples))
        ds_x = h5f.create_dataset(
            "x",
            shape=(0, H, W),
            maxshape=(None, H, W),
            dtype=np.float32,
            chunks=(chunk_s, H, W),
            compression="gzip",
            compression_opts=4,
        )
        ds_y = h5f.create_dataset(
            "y",
            shape=(0, cfg.LABEL_FLAT_DIM),
            maxshape=(None, cfg.LABEL_FLAT_DIM),
            dtype=np.float32,
            chunks=(chunk_s, cfg.LABEL_FLAT_DIM),
            compression="gzip",
            compression_opts=4,
        )

        x_buf: list = []
        y_buf: list = []

        def flush_buf() -> None:
            nonlocal total_collected
            if not x_buf:
                return
            x_chunk = np.stack(x_buf, axis=0).astype(np.float32)   # (B, H, W)
            y_chunk = np.stack(y_buf, axis=0).astype(np.float32)   # (B, 9)
            old_len = ds_x.shape[0]
            new_len = old_len + len(x_buf)
            ds_x.resize(new_len, axis=0)
            ds_y.resize(new_len, axis=0)
            ds_x[old_len:new_len] = x_chunk
            ds_y[old_len:new_len] = y_chunk
            total_collected = new_len
            x_buf.clear()
            y_buf.clear()

        while total_collected + len(x_buf) < n_samples and tries < max_tries:
            tries += 1
            try:
                if equil_fraction > 0 and rng.random() < equil_fraction:
                    backbone = fn.generate_backbone_near_equil(rng)
                else:
                    dof = fn.sample_dof(rng)
                    backbone = fn.generate_backbone_coords_from_dof(dof)

                coords_all, _names, elems = fn.build_full_coords_with_locked_H(backbone)
                signal_1d = fn.compute_1d_scattering_signal(coords_all, elems)
                delta_sm_1d = signal_1d - sM_ground_1d
                delta_sm_1d = fn.add_noise(delta_sm_1d, rng)

                pattern_2d = fn.fill_2d_from_1d(delta_sm_1d, radial_idx)

                if use_2d_ground:
                    pattern_2d = pattern_2d - ground_2d

                if clip:
                    pattern_2d = np.clip(pattern_2d, clip_lo, clip_hi)

                label = fn.label_from_backbone(backbone)

            except Exception:
                rejected += 1
                continue

            pattern_2d = pattern_2d.astype(np.float32)

            x_buf.append(pattern_2d)
            y_buf.append(label)

            # Online scalar statistics over all pixels
            flat = pattern_2d.astype(np.float64).ravel()
            x_pixel_sum += float(flat.sum())
            x_pixel_sq_sum += float((flat * flat).sum())
            x_pixel_count += flat.size

            y_sum += label.astype(np.float64)
            y_sq_sum += (label.astype(np.float64)) ** 2

            if len(x_buf) >= chunk_size:
                flush_buf()
                dt = time.time() - t0
                rate = total_collected / dt if dt > 0 else 0.0
                eta = (n_samples - total_collected) / rate if rate > 0 else 0.0
                accept_rate = total_collected / tries * 100.0
                log(
                    f"[gen2d] {total_collected:>8d}/{n_samples} "
                    f"({total_collected / n_samples * 100:5.1f}%) | "
                    f"rejected={rejected} accept={accept_rate:.1f}% | "
                    f"{rate:.0f} samples/s | "
                    f"elapsed={dt:.0f}s ETA={eta:.0f}s | "
                    f"RSS={get_rss_mb():.0f}MB"
                )

            now = time.time()
            if now - last_log_time > 10:
                dt = now - t0
                done = total_collected + len(x_buf)
                rate = done / dt if dt > 0 else 0.0
                eta = (n_samples - done) / rate if rate > 0 else 0.0
                log(
                    f"[gen2d] {done:>8d}/{n_samples} "
                    f"({done / n_samples * 100:5.1f}%) | "
                    f"rate={rate:.0f}/s ETA={eta:.0f}s | "
                    f"RSS={get_rss_mb():.0f}MB (buf={len(x_buf)})"
                )
                last_log_time = now

        flush_buf()

    dt = time.time() - t0
    log(f"[gen2d] DONE: {total_collected}/{n_samples} in {dt:.1f}s | RSS={get_rss_mb():.0f}MB")

    if total_collected < n_samples:
        raise RuntimeError(
            f"only collected {total_collected}/{n_samples}, "
            f"rejected={rejected}, increase ranges or max_tries_factor"
        )

    eps = 1e-8
    n_pix = float(x_pixel_count)
    x_mean_scalar = float(x_pixel_sum / n_pix)
    x_var_scalar = float(x_pixel_sq_sum / n_pix) - x_mean_scalar ** 2
    x_std_scalar = float(np.sqrt(max(x_var_scalar, 0.0)) + eps)

    n = float(total_collected)
    y_mean = (y_sum / n).astype(np.float32)
    y_std = (np.sqrt(np.maximum(y_sq_sum / n - (y_sum / n) ** 2, 0.0)) + eps).astype(np.float32)

    return {
        "x_mean": x_mean_scalar,
        "x_std": x_std_scalar,
        "y_mean": y_mean,
        "y_std": y_std,
        "n_collected": total_collected,
    }


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Generate CHD 2D radial-filled diffraction pattern dataset."
    )
    ap.add_argument("--train_n", type=int, default=30000,
                    help="Number of training samples (default: 30000)")
    ap.add_argument("--val_n", type=int, default=10000,
                    help="Number of validation samples (default: 10000)")
    ap.add_argument("--seed", type=int, default=cfg.GEN_RANDOM_SEED,
                    help="Base RNG seed (val uses seed+1)")
    ap.add_argument("--train_h5", type=str, required=True,
                    help="Output path for train H5 file")
    ap.add_argument("--val_h5", type=str, required=True,
                    help="Output path for val H5 file")
    ap.add_argument("--norm_json", type=str, required=True,
                    help="Output path for normalization JSON")
    ap.add_argument("--chunk_size", type=int, default=1000,
                    help="Samples per H5 write chunk (default: 1000)")
    ap.add_argument("--pattern_size", type=int, default=421,
                    help="2D pattern side length in pixels (default: 421)")
    ap.add_argument("--pattern_scale", type=float, default=0.05,
                    help="Angstrom^-1 per pixel (default: 0.05)")
    ap.add_argument("--s_pixel", type=float, default=0.0245,
                    help="Radial index step size (default: 0.0245)")
    ap.add_argument("--equil_fraction", type=float, default=0.0,
                    help="Fraction of near-equilibrium samples (default: 0.0)")
    ap.add_argument("--no_drift", dest="no_drift", action="store_true", default=True,
                    help="Disable low-frequency drift noise (default: True)")
    ap.add_argument("--with_drift", dest="no_drift", action="store_false",
                    help="Enable low-frequency drift noise")
    ap.add_argument("--no_2d_ground", dest="use_2d_ground", action="store_false",
                    default=True,
                    help="Skip subtracting the 2D equilibrium ground pattern")
    ap.add_argument("--no_clip", dest="clip", action="store_false", default=True,
                    help="Skip clipping pattern values")
    ap.add_argument("--clip_lo", type=float, default=-9.0,
                    help="Clip lower bound (default: -9)")
    ap.add_argument("--clip_hi", type=float, default=9.0,
                    help="Clip upper bound (default: 9)")
    args = ap.parse_args()

    train_h5 = Path(args.train_h5)
    val_h5 = Path(args.val_h5)
    norm_json = Path(args.norm_json)

    if args.no_drift:
        log("[gen2d] disabling low-frequency drift noise")
        cfg.NOISE_DRIFT_ENABLE = False

    log("[gen2d] *** 2D RADIAL-FILL MODE: DeltasM -> 421x421 pattern ***")
    log(f"[gen2d] pattern_size={args.pattern_size}, pattern_scale={args.pattern_scale}, "
        f"s_pixel={args.s_pixel}")
    log(f"[gen2d] use_2d_ground={args.use_2d_ground}, clip={args.clip} "
        f"[{args.clip_lo}, {args.clip_hi}]")
    if args.equil_fraction > 0:
        log(f"[gen2d] equil_fraction={args.equil_fraction:.3f}")

    log(f"[gen2d] === Generating train set: {args.train_n} samples ===")
    train_stats = generate_dataset_to_h5_2d(
        h5_path=train_h5,
        n_samples=args.train_n,
        seed=args.seed,
        chunk_size=args.chunk_size,
        equil_fraction=args.equil_fraction,
        pattern_size=args.pattern_size,
        pattern_scale=args.pattern_scale,
        s_pixel=args.s_pixel,
        use_2d_ground=args.use_2d_ground,
        clip=args.clip,
        clip_lo=args.clip_lo,
        clip_hi=args.clip_hi,
    )

    # Save normalization JSON derived from training set statistics
    norm_data = {
        "x_mean": [train_stats["x_mean"]],
        "x_std": [train_stats["x_std"]],
        "y_mean": train_stats["y_mean"].tolist(),
        "y_std": train_stats["y_std"].tolist(),
        "pattern_size": args.pattern_size,
        "pattern_scale": args.pattern_scale,
        "s_pixel": args.s_pixel,
        "use_2d_ground": args.use_2d_ground,
        "label_names": list(cfg.LABEL_PAIR_NAMES),
    }
    norm_json.parent.mkdir(parents=True, exist_ok=True)
    with open(norm_json, "w", encoding="utf-8") as f:
        json.dump(norm_data, f, ensure_ascii=False, indent=2)
    log(f"[gen2d] saved normalization: {norm_json}")
    log(
        f"[gen2d] x_mean={train_stats['x_mean']:.6f}, "
        f"x_std={train_stats['x_std']:.6f}"
    )
    log(f"[gen2d] y_mean={train_stats['y_mean'].tolist()}")
    log(f"[gen2d] y_std={train_stats['y_std'].tolist()}")

    log(f"[gen2d] === Generating val set: {args.val_n} samples ===")
    generate_dataset_to_h5_2d(
        h5_path=val_h5,
        n_samples=args.val_n,
        seed=args.seed + 1,
        chunk_size=args.chunk_size,
        equil_fraction=args.equil_fraction,
        pattern_size=args.pattern_size,
        pattern_scale=args.pattern_scale,
        s_pixel=args.s_pixel,
        use_2d_ground=args.use_2d_ground,
        clip=args.clip,
        clip_lo=args.clip_lo,
        clip_hi=args.clip_hi,
    )

    log("[gen2d] ALL DONE.")
    log(f"[gen2d]   train: {train_h5}")
    log(f"[gen2d]   val:   {val_h5}")
    log(f"[gen2d]   norm:  {norm_json}")


if __name__ == "__main__":
    main()
