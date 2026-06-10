"""
CHD 2D 推理脚本

模式:
  synth  -- 合成数据 sanity-check (从 val H5 或即时生成)
  exp    -- 实验 bootstrap 数据推理 (读取 file_CHD_bootstrap.mat)

CHD 实验数据格式 (HDF5 / MATLAB v7.3):
  bootstrap_PD: (190, N_time, N_s) -- percent difference
  s: (N_s,) -- s 轴
  t: (N_time,) -- 时间轴 (fs)

流程 (exp 模式):
1. 加载 bootstrap HDF5 -> (B, T, S_exp)
2. 1D 预处理 (NaN 插值 + baseline + s 截断 + 插值到 681 点)
3. delta(t) = (preprocessed(t) - s0_ref) * alpha
4. 1D delta -> 2D 径向填充 (421x421), 减去 2D ground, clip [-9, 9]
5. ResNet50 推理 -> y (9,)
6. bootstrap 循环 -> y_all (B, T, 9), y_mean (T, 9), y_std (T, 9)
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.interpolate import interp1d

import config as cfg
import functions as fn


def log(msg: str):
    print(msg, flush=True)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ============================================================
# 模型加载
# ============================================================

def load_2d_model(ckpt_path: Path, device: torch.device):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = ck.get("model_arch", "resnet50")
    state = ck["model_state"]
    fc_w = state.get("fc.weight", None)
    out_dim = int(fc_w.shape[0]) if fc_w is not None else cfg.LABEL_FLAT_DIM
    model = fn.build_model(arch, out_dim=out_dim).to(device).eval()
    model.load_state_dict(state, strict=True)
    norm_json_path = Path(ck["norm_json"])
    with open(norm_json_path, "r", encoding="utf-8") as f:
        norm = json.load(f)
    log(f"[load] {arch}  out_dim={out_dim}  norm_json={norm_json_path}")
    return model, norm, ck


# ============================================================
# 2D 批量推理
# ============================================================

def predict_batch_2d(model, norm: dict, x_2d: np.ndarray,
                     device: torch.device, batch_size: int = 16) -> np.ndarray:
    """x_2d: (T, H, W) float32. Returns y (T, D) denormalized."""
    x_mean = float(norm["x_mean"][0]) if isinstance(norm["x_mean"], list) else float(norm["x_mean"])
    x_std = float(norm["x_std"][0]) if isinstance(norm["x_std"], list) else float(norm["x_std"])
    y_mean = np.asarray(norm["y_mean"], dtype=np.float32)
    y_std = np.asarray(norm["y_std"], dtype=np.float32)

    x_n = (x_2d - x_mean) / max(x_std, 1e-8)
    n = x_n.shape[0]
    out = []
    with torch.no_grad():
        for i in range(0, n, batch_size):
            xb = torch.from_numpy(x_n[i:i + batch_size, None, :, :]).float().to(device)
            yb = model(xb).cpu().numpy()
            out.append(yb)
    y_n = np.concatenate(out, axis=0)
    return (y_n * y_std[None, :] + y_mean[None, :]).astype(np.float32)


# ============================================================
# 实验数据预处理
# ============================================================

def _fill_nan(sig: np.ndarray) -> np.ndarray:
    sig = sig.copy().astype(float)
    nan_m = np.isnan(sig)
    if nan_m.any():
        vidx = np.where(~nan_m)[0]
        if len(vidx) > 1:
            f = interp1d(vidx, sig[vidx], bounds_error=False, fill_value=0.0)
            sig[nan_m] = f(np.where(nan_m)[0])
        else:
            sig[nan_m] = 0.0
    return sig


def _baseline_correct(sig: np.ndarray, s_exp: np.ndarray, bl_start: float) -> np.ndarray:
    if bl_start <= 0:
        return sig
    mask_bl = s_exp > bl_start
    if mask_bl.sum() > 5:
        sig = sig.copy()
        c = np.polyfit(s_exp[mask_bl], sig[mask_bl], 2)
        sig[mask_bl] -= np.polyval(c, s_exp[mask_bl])
    return sig


def preprocess_single(
    sig_raw: np.ndarray,
    s_exp: np.ndarray,
    s_model: np.ndarray = cfg.S_GRID,
    s_low: float = 1.5,
    s_high: float = 9.0,
    bl_start: float = 5.0,
) -> np.ndarray:
    sig = _fill_nan(sig_raw)
    sig = _baseline_correct(sig, s_exp, bl_start)
    sig[s_exp < s_low] = 0.0
    sig[s_exp > s_high] = 0.0
    f = interp1d(s_exp, sig, bounds_error=False, fill_value=0.0)
    return f(s_model).astype(np.float32)


def batch_preprocess(
    x_raw: np.ndarray,
    s_exp: np.ndarray,
    s_model: np.ndarray = cfg.S_GRID,
    s_low: float = 1.5,
    s_high: float = 9.0,
    bl_start: float = 5.0,
) -> np.ndarray:
    n = x_raw.shape[0]
    out = np.zeros((n, len(s_model)), dtype=np.float32)
    for i in range(n):
        out[i] = preprocess_single(x_raw[i], s_exp, s_model, s_low, s_high, bl_start)
    return out


def preprocess_delta(
    sig_preprocessed: np.ndarray,
    s0_ref_model: np.ndarray,
    alpha: float,
    s_model: np.ndarray,
    s_low: float,
    s_high: float,
) -> np.ndarray:
    delta = (sig_preprocessed - s0_ref_model) * alpha
    delta[(s_model < s_low) | (s_model > s_high)] = 0.0
    return delta.astype(np.float32)


# ============================================================
# 实验数据加载 (CHD bootstrap HDF5)
# ============================================================

def load_chd_bootstrap(mat_path: Path):
    """
    读取 CHD bootstrap 数据 (HDF5/MATLAB v7.3).
    Returns: raw (B, T, S), s_exp (S,), t_exp (T,)
    """
    log(f"[load] reading {mat_path}")
    with h5py.File(mat_path, "r") as f:
        s_exp = np.array(f[cfg.EXP_S_KEY]).flatten().astype(np.float64)
        t_exp = np.array(f[cfg.EXP_T_KEY]).flatten().astype(np.float64)
        pd_raw = np.array(f[cfg.EXP_SIGNAL_KEY], dtype=np.float32)

    if pd_raw.ndim == 3:
        shapes = pd_raw.shape
        n_s = len(s_exp)
        n_t = len(t_exp)
        if shapes[2] == n_s and shapes[1] == n_t:
            raw = pd_raw
        elif shapes[0] == n_s and shapes[1] == n_t:
            raw = pd_raw.transpose(2, 1, 0)
        elif shapes[0] == n_s and shapes[2] == n_t:
            raw = pd_raw.transpose(1, 2, 0)
        else:
            raw = pd_raw.transpose(2, 1, 0)
    else:
        raise ValueError(f"Expected 3D bootstrap_PD, got shape {pd_raw.shape}")

    n_b, n_t_act, n_s_act = raw.shape
    log(f"[load] {n_b} bootstrap x {n_t_act} time pts x {n_s_act} s-pts")
    log(f"[load] s range: [{s_exp.min():.3f}, {s_exp.max():.3f}]")
    log(f"[load] t range: [{t_exp.min():.1f}, {t_exp.max():.1f}] fs")

    for b in range(n_b):
        for t in range(n_t_act):
            raw[b, t] = _fill_nan(raw[b, t])

    return raw, s_exp, t_exp


def compute_delta_calibration(raw: np.ndarray, s_exp: np.ndarray,
                               prepump_end: int = cfg.EXP_PREPUMP_END_IDX,
                               alpha_override: float | None = None):
    coords_eq, _, elems_eq = fn.build_full_coords_with_locked_H(cfg.CHD_BASE_COORDS_ANG)
    sM_ground = fn.compute_1d_scattering_signal(coords_eq, elems_eq)

    pre_pump = raw[:, :prepump_end, :].mean(axis=(0, 1))
    valid = (s_exp >= 1.5) & (s_exp <= 9.0)

    if alpha_override is not None:
        alpha = alpha_override
        log(f"[calib] alpha override={alpha:.5f}  pre_pump_residual_std={pre_pump[valid].std():.4f}")
    else:
        raw_mean = raw.mean(axis=0)
        post_pump_stds = np.array([
            (raw_mean[t] - pre_pump)[valid].std() for t in range(raw.shape[1])
        ])
        peak_t = int(np.argmax(post_pump_stds))
        peak_std_exp = post_pump_stds[peak_t]
        synth_std = sM_ground[(cfg.S_GRID >= 1.5) & (cfg.S_GRID <= 9.0)].std()
        alpha = synth_std / (peak_std_exp + 1e-8)
        log(f"[calib] auto alpha: peak_t={peak_t} peak_std_exp={peak_std_exp:.4f} "
            f"synth_std={synth_std:.4f} alpha={alpha:.5f}")

    return pre_pump, alpha, sM_ground


# ============================================================
# 合成数据 sanity-check
# ============================================================

def synth_sanity_check(model, norm: dict, device: torch.device,
                       n: int = 2000, seed: int = 99999):
    rng = np.random.default_rng(seed)
    pattern_size = int(norm.get("pattern_size", cfg.PATTERN_SIZE))
    pattern_scale = float(norm.get("pattern_scale", cfg.PATTERN_SCALE))
    s_pixel = float(norm.get("s_pixel", cfg.S_PIXEL))
    use_2d_ground = bool(norm.get("use_2d_ground", 1))

    radial_idx = fn.build_radial_index(pattern_size, pattern_scale, s_pixel, cfg.S_LEN)
    ground_2d = fn.compute_ground_pattern_2d(radial_idx) if use_2d_ground else None

    coords_eq, _, elems_eq = fn.build_full_coords_with_locked_H(cfg.CHD_BASE_COORDS_ANG)
    sM_ground = fn.compute_1d_scattering_signal(coords_eq, elems_eq)

    x_list, y_list = [], []
    for _ in range(n * 5):
        if len(x_list) >= n:
            break
        try:
            if rng.random() < cfg.GEN_EQUIL_FRACTION:
                backbone = fn.generate_backbone_near_equil(rng)
            else:
                dof = fn.sample_dof(rng)
                backbone = fn.generate_backbone_coords_from_dof(dof)
            coords_all, _, elems = fn.build_full_coords_with_locked_H(backbone)
            sig = fn.compute_1d_scattering_signal(coords_all, elems)
            delta = sig - sM_ground
            delta = fn.add_noise(delta, rng)
            pat = fn.fill_2d_from_1d(delta, radial_idx)
            if use_2d_ground:
                pat = pat - ground_2d
            np.clip(pat, -9.0, 9.0, out=pat)
            lab = fn.label_from_backbone(backbone)
            x_list.append(pat)
            y_list.append(lab)
        except Exception:
            continue

    x_2d = np.stack(x_list, axis=0)
    y_true = np.stack(y_list, axis=0)
    y_hat = predict_batch_2d(model, norm, x_2d, device)
    err = np.abs(y_hat - y_true)
    per_dim = err.mean(axis=0)
    for i, name in enumerate(cfg.LABEL_PAIR_NAMES):
        log(f"[synth] {name} mae: {per_dim[i]:.6f}")
    log(f"[synth] overall mae: {err.mean():.6f}")
    return y_hat, y_true, per_dim


# ============================================================
# 主函数
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--mode", type=str, choices=["synth", "exp"], default="exp")
    ap.add_argument("--out_npz", type=str, required=True)
    ap.add_argument("--exp_mat", type=str, default=str(cfg.PATHS.exp_bootstrap_mat))
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--prepump_end", type=int, default=cfg.EXP_PREPUMP_END_IDX)
    ap.add_argument("--s_low_mask", type=float, default=1.5)
    ap.add_argument("--s_high_mask", type=float, default=9.0)
    ap.add_argument("--baseline_start", type=float, default=5.0)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--synth_n", type=int, default=2000)
    ap.add_argument("--synth_seed", type=int, default=99999)
    ap.add_argument("--save_final_2d", action="store_true")
    args = ap.parse_args()

    device = get_device()
    model, norm, _ck = load_2d_model(Path(args.ckpt), device)
    log(f"[inf] device={device}  mode={args.mode}")

    if args.mode == "synth":
        y_hat, y_true, per_dim = synth_sanity_check(
            model, norm, device, n=args.synth_n, seed=args.synth_seed
        )
        out = dict(
            y_hat=y_hat, y_true=y_true,
            mae_dim=per_dim, mae=float(per_dim.mean()),
            label_names=np.array(cfg.LABEL_PAIR_NAMES, dtype="U32"),
            equilibrium=fn.equilibrium_labels_for_dim(cfg.LABEL_FLAT_DIM).astype(np.float32),
        )
        out_path = Path(args.out_npz)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_path, **out)
        log(f"[inf:synth] saved: {out_path}")
        return

    # ---- exp mode ----
    pattern_size = int(norm.get("pattern_size", cfg.PATTERN_SIZE))
    pattern_scale = float(norm.get("pattern_scale", cfg.PATTERN_SCALE))
    s_pixel = float(norm.get("s_pixel", cfg.S_PIXEL))
    use_2d_ground = bool(norm.get("use_2d_ground", 1))
    label_names = norm.get("label_names", cfg.LABEL_PAIR_NAMES)
    log(f"[inf] pattern={pattern_size}x{pattern_size}  scale={pattern_scale}  "
        f"s_pixel={s_pixel}  use_2d_ground={use_2d_ground}")

    s_model_1d = cfg.S_GRID
    radial_idx = fn.build_radial_index(pattern_size, pattern_scale, s_pixel, cfg.S_LEN)
    ground_2d = fn.compute_ground_pattern_2d(radial_idx) if use_2d_ground else None

    raw, s_exp, t_exp = load_chd_bootstrap(Path(args.exp_mat))
    n_b, n_t, _ = raw.shape

    pre_pump, alpha_used, _sM_ground = compute_delta_calibration(
        raw, s_exp, args.prepump_end, alpha_override=args.alpha
    )
    s0_ref_681 = preprocess_single(
        pre_pump, s_exp, s_model=s_model_1d,
        s_low=args.s_low_mask, s_high=args.s_high_mask,
        bl_start=args.baseline_start,
    )

    log(f"[inf] running 2D inference on {n_b} bootstraps x {n_t} time pts ...")
    y_all = np.zeros((n_b, n_t, cfg.LABEL_FLAT_DIM), dtype=np.float32)

    if args.save_final_2d:
        final_2d = np.zeros((n_b, n_t, pattern_size, pattern_size), dtype=np.float32)
    else:
        final_2d = None
    final_2d_first = np.zeros((n_t, pattern_size, pattern_size), dtype=np.float32)

    t0 = time.time()
    for b in range(n_b):
        preprocessed = batch_preprocess(
            raw[b], s_exp, s_model=s_model_1d,
            s_low=args.s_low_mask, s_high=args.s_high_mask,
            bl_start=args.baseline_start,
        )
        x_2d = np.zeros((n_t, pattern_size, pattern_size), dtype=np.float32)
        for t in range(n_t):
            delta_1d = preprocess_delta(
                preprocessed[t], s0_ref_681, alpha_used,
                s_model=s_model_1d,
                s_low=args.s_low_mask, s_high=args.s_high_mask,
            )
            pat = fn.fill_2d_from_1d(delta_1d, radial_idx)
            if use_2d_ground:
                pat = pat - ground_2d
            np.clip(pat, -9.0, 9.0, out=pat)
            x_2d[t] = pat
        if b == 0:
            final_2d_first[:] = x_2d
        if final_2d is not None:
            final_2d[b] = x_2d

        y_all[b] = predict_batch_2d(model, norm, x_2d, device, batch_size=args.batch_size)

        if (b + 1) % 20 == 0 or b == n_b - 1:
            dt = time.time() - t0
            rate = (b + 1) / dt if dt > 0 else 0
            eta = (n_b - (b + 1)) / max(rate, 1e-9)
            log(f"  bootstrap {b+1}/{n_b}  rate={rate:.2f}/s  ETA={eta:.0f}s")

    y_mean = y_all.mean(axis=0)
    y_std = y_all.std(axis=0)

    eq = fn.equilibrium_labels_for_dim(cfg.LABEL_FLAT_DIM)
    log(f"\n[inf:exp] Predicted distances per time point (mean +/- std):")
    for t in range(n_t):
        msg = "  ".join(
            f"{label_names[i]}={y_mean[t,i]:.3f}+/-{y_std[t,i]:.3f}"
            for i in range(cfg.LABEL_FLAT_DIM)
        )
        log(f"  t={t_exp[t]:.0f}fs: {msg}")

    out = dict(
        y_all=y_all.astype(np.float32),
        y_mean=y_mean.astype(np.float32),
        y_std=y_std.astype(np.float32),
        t_exp=t_exp.astype(np.float64),
        s_exp=s_exp.astype(np.float64),
        s_model_1d=s_model_1d.astype(np.float32),
        equilibrium=eq.astype(np.float32),
        label_names=np.array(label_names, dtype="U32"),
        alpha=np.array(alpha_used, dtype=np.float32),
        ckpt=np.array(str(args.ckpt), dtype="U256"),
        pattern_size=np.array(pattern_size, dtype=np.int32),
        pattern_scale=np.array(pattern_scale, dtype=np.float32),
        s_pixel=np.array(s_pixel, dtype=np.float32),
        preprocess_params=np.array([args.s_low_mask, args.s_high_mask,
                                    args.baseline_start, args.prepump_end], dtype=np.float32),
        final_2d_first=final_2d_first.astype(np.float32),
    )
    if final_2d is not None:
        out["final_2d"] = final_2d

    out_path = Path(args.out_npz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **out)
    log(f"[inf] saved {out_path}")


if __name__ == "__main__":
    main()
