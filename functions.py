"""
CHD 核心函数集合（几何/信号/噪声/归一化/数据IO/网络）

CHD 与 NMM 的主要区别：
- 6 个重原子 (全部为 C) + 8 个 H = 14 个原子
- 只需 C/H 散射因子
- 标签维度为 9 (7 距离 + 2 个 signed height)
- 固定原子: C2,C3,C4,C5 (二烯部分)
- 可动原子: C1,C6 (sp3, ring-opening)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import json
import math
import numpy as np
import h5py

import torch
import torch.nn as nn

import config as cfg


# ============================================================
# 基础工具
# ============================================================

def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < eps:
        return v * 0.0
    return v / n


def pairwise_dist_matrix(coords: np.ndarray) -> np.ndarray:
    dif = coords[:, None, :] - coords[None, :, :]
    return np.linalg.norm(dif, axis=-1)


def trilaterate_three_spheres(
    p1: np.ndarray, p2: np.ndarray, p3: np.ndarray,
    r1: float, r2: float, r3: float,
    min_h: float = 1e-6,
) -> Tuple[np.ndarray, np.ndarray]:
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    p3 = np.asarray(p3, dtype=np.float64)

    ex = unit(p2 - p1)
    i = float(np.dot(ex, p3 - p1))
    tmp = p3 - p1 - i * ex
    ey = unit(tmp)
    ez = np.cross(ex, ey)

    d = float(np.linalg.norm(p2 - p1))
    j = float(np.dot(ey, p3 - p1))

    if d < 1e-12 or abs(j) < 1e-12:
        raise ValueError("trilateration: degenerate anchor geometry")

    x = (r1 * r1 - r2 * r2 + d * d) / (2.0 * d)
    y = (r1 * r1 - r3 * r3 + i * i + j * j) / (2.0 * j) - (i / j) * x
    h2 = r1 * r1 - x * x - y * y
    if h2 < 0:
        raise ValueError("trilateration: no real intersection")
    h = math.sqrt(h2)
    if h < min_h:
        raise ValueError("trilateration: unstable (h too small)")

    sol1 = p1 + x * ex + y * ey + h * ez
    sol2 = p1 + x * ex + y * ey - h * ez
    return sol1, sol2


# ============================================================
# 采样自由度
# ============================================================

@dataclass(frozen=True)
class SampledDOF:
    c1_offset: np.ndarray
    c6_offset: np.ndarray


def _sample_truncated_isotropic(
    rng: np.random.Generator, sigma: float, max_radius: float,
    max_tries: int = 256,
) -> np.ndarray:
    for _ in range(max_tries):
        v = rng.normal(0.0, sigma, size=3).astype(np.float64)
        if float(np.linalg.norm(v)) <= max_radius:
            return v
    v = rng.normal(0.0, sigma, size=3).astype(np.float64)
    n = float(np.linalg.norm(v))
    if n > max_radius and n > 1e-12:
        v *= max_radius / n
    return v


def _ring_opening_basis() -> Dict[str, np.ndarray]:
    """
    计算 C1 和 C6 的 ring-opening 主方向。
    C1 的主方向: C1 ← C6 (向远离 C6 的方向运动)
    C6 的主方向: C6 ← C1 (向远离 C1 的方向运动)
    """
    base = cfg.CHD_BASE_COORDS_ANG
    iC1 = cfg.CHD_ATOM_INDEX["C1"]
    iC6 = cfg.CHD_ATOM_INDEX["C6"]

    c1_eq = base[iC1]
    c6_eq = base[iC6]

    # C1 的主方向: 从 C6 指向 C1
    e1_c1 = unit(c1_eq - c6_eq)
    # 构造垂直方向
    iC2 = cfg.CHD_ATOM_INDEX["C2"]
    aux = base[iC2] - c1_eq
    e2_c1 = aux - np.dot(aux, e1_c1) * e1_c1
    e2_c1 = unit(e2_c1)
    e3_c1 = unit(np.cross(e1_c1, e2_c1))

    # C6 的主方向: 从 C1 指向 C6
    e1_c6 = unit(c6_eq - c1_eq)
    iC5 = cfg.CHD_ATOM_INDEX["C5"]
    aux6 = base[iC5] - c6_eq
    e2_c6 = aux6 - np.dot(aux6, e1_c6) * e1_c6
    e2_c6 = unit(e2_c6)
    e3_c6 = unit(np.cross(e1_c6, e2_c6))

    return {
        "c1_e1": e1_c1, "c1_e2": e2_c1, "c1_e3": e3_c1,
        "c6_e1": e1_c6, "c6_e2": e2_c6, "c6_e3": e3_c6,
    }


_RO_BASIS_CACHE = None


def _get_ro_basis():
    global _RO_BASIS_CACHE
    if _RO_BASIS_CACHE is None:
        _RO_BASIS_CACHE = _ring_opening_basis()
    return _RO_BASIS_CACHE


def _sample_biased_offset(
    rng: np.random.Generator,
    e1: np.ndarray, e2: np.ndarray, e3: np.ndarray,
    main_mean: float, main_sigma: float,
    main_min: float, main_max: float,
    perp_sigma: float, normal_sigma: float,
    total_max: float,
) -> np.ndarray:
    a1 = float(np.clip(
        rng.normal(main_mean, main_sigma), main_min, main_max
    ))
    a2 = float(rng.normal(0.0, perp_sigma))
    a3 = float(rng.normal(0.0, normal_sigma))
    offset = (a1 * e1 + a2 * e2 + a3 * e3).astype(np.float64)
    n = float(np.linalg.norm(offset))
    if n > total_max and n > 1e-12:
        offset *= total_max / n
    return offset


def sample_dof(rng: np.random.Generator) -> SampledDOF:
    basis = _get_ro_basis()

    # C1
    if float(rng.random()) < cfg.GEN_C1_ISO_PROB:
        c1_off = _sample_truncated_isotropic(
            rng, cfg.GEN_C1_ISO_SIGMA_ANG, cfg.GEN_C1_ISO_MAX_RADIUS_ANG
        )
    else:
        c1_off = _sample_biased_offset(
            rng,
            basis["c1_e1"], basis["c1_e2"], basis["c1_e3"],
            cfg.GEN_C1_MAIN_MEAN_ANG, cfg.GEN_C1_MAIN_SIGMA_ANG,
            cfg.GEN_C1_MAIN_MIN_ANG, cfg.GEN_C1_MAIN_MAX_ANG,
            cfg.GEN_C1_PERP_SIGMA_ANG, cfg.GEN_C1_NORMAL_SIGMA_ANG,
            cfg.GEN_C1_TOTAL_MAX_RADIUS_ANG,
        )

    # C6
    if float(rng.random()) < cfg.GEN_C6_ISO_PROB:
        c6_off = _sample_truncated_isotropic(
            rng, cfg.GEN_C6_ISO_SIGMA_ANG, cfg.GEN_C6_ISO_MAX_RADIUS_ANG
        )
    else:
        c6_off = _sample_biased_offset(
            rng,
            basis["c6_e1"], basis["c6_e2"], basis["c6_e3"],
            cfg.GEN_C6_MAIN_MEAN_ANG, cfg.GEN_C6_MAIN_SIGMA_ANG,
            cfg.GEN_C6_MAIN_MIN_ANG, cfg.GEN_C6_MAIN_MAX_ANG,
            cfg.GEN_C6_PERP_SIGMA_ANG, cfg.GEN_C6_NORMAL_SIGMA_ANG,
            cfg.GEN_C6_TOTAL_MAX_RADIUS_ANG,
        )

    return SampledDOF(c1_offset=c1_off, c6_offset=c6_off)


def generate_backbone_near_equil(rng: np.random.Generator,
                                  max_disp: float = 0.25) -> np.ndarray:
    base = np.asarray(cfg.CHD_BASE_COORDS_ANG, dtype=np.float64).copy()
    iC1 = cfg.CHD_ATOM_INDEX["C1"]
    iC6 = cfg.CHD_ATOM_INDEX["C6"]
    sigma = max_disp / 3.0
    base[iC1] += rng.normal(0.0, sigma, 3)
    base[iC6] += rng.normal(0.0, sigma, 3)
    return base


def generate_backbone_coords_from_dof(
    dof: SampledDOF,
    base_coords: np.ndarray = cfg.CHD_BASE_COORDS_ANG,
) -> np.ndarray:
    base_coords = np.asarray(base_coords, dtype=np.float64)
    coords = base_coords.copy()

    iC1 = cfg.CHD_ATOM_INDEX["C1"]
    iC6 = cfg.CHD_ATOM_INDEX["C6"]

    coords[iC1] = coords[iC1] + np.asarray(dof.c1_offset, dtype=np.float64)
    coords[iC6] = coords[iC6] + np.asarray(dof.c6_offset, dtype=np.float64)

    # C1-C6 距离约束
    d_c1c6 = float(np.linalg.norm(coords[iC1] - coords[iC6]))
    if d_c1c6 < cfg.GEN_C1C6_MIN_ANG or d_c1c6 > cfg.GEN_C1C6_MAX_ANG:
        raise ValueError(
            f"C1-C6 distance {d_c1c6:.3f} outside [{cfg.GEN_C1C6_MIN_ANG}, {cfg.GEN_C1C6_MAX_ANG}]"
        )

    return coords


# ============================================================
# 构型扩展 (骨架 + H)
# ============================================================

def build_full_coords_with_locked_H(
    backbone_coords_6x3: np.ndarray,
    h_locked_offsets: Dict[str, List[np.ndarray]] = cfg.H_LOCKED_OFFSETS_ANG,
) -> Tuple[np.ndarray, List[str], List[str]]:
    backbone_coords_6x3 = np.asarray(backbone_coords_6x3, dtype=np.float64)
    if backbone_coords_6x3.shape != (6, 3):
        raise ValueError("backbone_coords must be (6,3) in CHD_ATOM_ORDER")

    names: List[str] = []
    elems: List[str] = []
    coords: List[np.ndarray] = []

    for name, xyz in zip(cfg.CHD_ATOM_ORDER, backbone_coords_6x3):
        names.append(name)
        elems.append("C")
        coords.append(xyz.astype(np.float64))

    for parent_name, offsets in h_locked_offsets.items():
        if parent_name not in cfg.CHD_ATOM_INDEX:
            raise ValueError(f"H parent {parent_name} not in CHD_ATOM_ORDER")
        parent_idx = cfg.CHD_ATOM_INDEX[parent_name]
        parent_xyz = backbone_coords_6x3[parent_idx]
        for k, off in enumerate(offsets):
            names.append(f"H_{parent_name}_{k}")
            elems.append("H")
            coords.append(parent_xyz + np.asarray(off, dtype=np.float64))

    coords_all = np.stack(coords, axis=0)
    return coords_all, names, elems


# ============================================================
# 散射因子与一维信号计算
# ============================================================

_DPWA_CACHE: Dict[str, np.ndarray] | None = None


def _load_dpwa_factors() -> Dict[str, np.ndarray]:
    global _DPWA_CACHE
    if _DPWA_CACHE is not None:
        return _DPWA_CACHE

    import scipy.io as sio
    from scipy.interpolate import interp1d

    dpwa_dir = cfg.PATHS.dpwa_dir
    name_map = {"C": "fC", "H": "fH"}
    s_dpwa = cfg.S_GRID[1:]
    s_full = cfg.S_GRID

    raw: Dict[str, np.ndarray] = {}
    for elem, fname in name_map.items():
        fpath = dpwa_dir / f"{fname}.mat"
        if not fpath.exists():
            raise FileNotFoundError(f"DPWA file not found: {fpath}")
        data = sio.loadmat(str(fpath))[fname].flatten()
        raw[elem] = np.abs(data).astype(np.float64)

    f_C0 = raw["C"][0]
    Z_C = 6.0
    scale = Z_C / f_C0

    cache: Dict[str, np.ndarray] = {}
    for elem, f_raw in raw.items():
        f_scaled = f_raw * scale
        interp = interp1d(s_dpwa, f_scaled, kind="linear",
                          bounds_error=False, fill_value=(f_scaled[0], f_scaled[-1]))
        f_grid = np.empty(len(s_full), dtype=np.float64)
        f_grid[0] = f_scaled[0]
        f_grid[1:] = interp(s_full[1:])
        cache[elem] = f_grid

    _DPWA_CACHE = cache
    return cache


def atomic_scattering_factor(element: str, s: np.ndarray) -> np.ndarray:
    s = np.asarray(s, dtype=np.float64)
    if len(s) != len(cfg.S_GRID) or not np.allclose(s, cfg.S_GRID):
        raise ValueError(f"requires signals on cfg.S_GRID (got len={len(s)})")
    return _load_dpwa_factors()[element]


def compute_1d_scattering_signal(
    coords_all: np.ndarray,
    elements_all: List[str],
    s: np.ndarray = cfg.S_GRID,
    s_cut_min: float = cfg.S_CUTOFF_MIN,
    s_cut_max: float = cfg.S_CUTOFF_MAX,
    eps: float = 1e-8,
) -> np.ndarray:
    s = np.asarray(s, dtype=np.float64)
    coords_all = np.asarray(coords_all, dtype=np.float64)

    n = coords_all.shape[0]
    if len(elements_all) != n:
        raise ValueError("elements_all length mismatch")

    uniq = sorted(set(elements_all))
    f_cache: Dict[str, np.ndarray] = {e: atomic_scattering_factor(e, s) for e in uniq}
    f = np.stack([f_cache[e] for e in elements_all], axis=0)

    IA = np.sum(f * f, axis=0)

    dif = coords_all[:, None, :] - coords_all[None, :, :]
    rij = np.linalg.norm(dif, axis=-1) + np.eye(n)

    IM = np.zeros_like(s, dtype=np.float64)
    for i in range(n):
        fi = f[i]
        for j in range(i + 1, n):
            fj = f[j]
            r = float(rij[i, j])
            IM += 2.0 * fi * fj * (np.sin(s * r) / (s * r + eps))

    signal = s * IM / (IA + eps)

    signal = signal.copy()
    signal[s < s_cut_min] = 0.0
    signal[s > s_cut_max] = 0.0
    return signal.astype(np.float32)


# ============================================================
# 噪声模型
# ============================================================

def smooth_moving_average(x: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return x
    if window % 2 == 0:
        raise ValueError("window must be odd")
    pad = window // 2
    xp = np.pad(x, (pad, pad), mode="reflect")
    k = np.ones(window, dtype=np.float64) / float(window)
    return np.convolve(xp, k, mode="valid")


def add_noise(
    signal: np.ndarray,
    rng: np.random.Generator,
    s: np.ndarray = cfg.S_GRID,
) -> np.ndarray:
    if not cfg.NOISE_ENABLE:
        return signal

    y = signal.astype(np.float64).copy()

    std = float(rng.uniform(*cfg.NOISE_GAUSS_STD_RANGE))
    if cfg.NOISE_GAUSS_SCALE_WITH_S:
        scale = 1.0 / (s + 0.5)
        y += rng.normal(0.0, std, size=y.shape) * scale
    else:
        y += rng.normal(0.0, std, size=y.shape)

    if cfg.NOISE_DRIFT_ENABLE:
        dstd = float(rng.uniform(*cfg.NOISE_DRIFT_STD_RANGE))
        drift = rng.normal(0.0, dstd, size=y.shape)
        drift = smooth_moving_average(drift, cfg.NOISE_DRIFT_SMOOTH_WINDOW)
        y += drift

    if cfg.NOISE_SPIKE_ENABLE:
        mask = rng.random(size=y.shape) < float(cfg.NOISE_SPIKE_PROB)
        spikes = rng.normal(0.0, float(cfg.NOISE_SPIKE_SCALE), size=y.shape)
        y += mask * spikes

    return y.astype(np.float32)


# ============================================================
# 标签与评估
# ============================================================

def label_names_for_dim(dim: int) -> List[str]:
    if dim != cfg.LABEL_FLAT_DIM:
        raise ValueError(f"expected {cfg.LABEL_FLAT_DIM} labels, got {dim}")
    return list(cfg.LABEL_PAIR_NAMES)


def _diene_plane_signed_distance(
    point: np.ndarray,
    base_coords: np.ndarray = cfg.CHD_BASE_COORDS_ANG,
) -> float:
    """计算 point 相对二烯平面 (C2,C3,C4,C5) 的有符号距离"""
    iC2 = cfg.CHD_ATOM_INDEX["C2"]
    iC3 = cfg.CHD_ATOM_INDEX["C3"]
    iC4 = cfg.CHD_ATOM_INDEX["C4"]
    iC5 = cfg.CHD_ATOM_INDEX["C5"]
    ring = np.stack([base_coords[iC2], base_coords[iC3],
                     base_coords[iC4], base_coords[iC5]], axis=0).astype(np.float64)
    centroid = ring.mean(axis=0)
    _u, _s, vh = np.linalg.svd(ring - centroid, full_matrices=False)
    normal = vh[-1]
    n = float(np.linalg.norm(normal))
    if n < 1e-12:
        return 0.0
    normal = normal / n
    # 用基态 C1 确定符号约定 (C1 在平面"下方")
    eq_C1 = np.asarray(cfg.CHD_BASE_COORDS_ANG[cfg.CHD_ATOM_INDEX["C1"]], dtype=np.float64)
    eq_sign = float(np.dot(eq_C1 - centroid, normal))
    if eq_sign > 0:
        normal = -normal
    return float(np.dot(np.asarray(point, dtype=np.float64) - centroid, normal))


def label_from_backbone(backbone_6x3: np.ndarray) -> np.ndarray:
    """
    9 维标签:
    [C1-C6, C1-C2, C1-C3, C1-C5, C6-C5, C6-C4, C6-C2, h_C1, h_C6]
    """
    coords = np.asarray(backbone_6x3, dtype=np.float64)
    iC1 = cfg.CHD_ATOM_INDEX["C1"]
    iC2 = cfg.CHD_ATOM_INDEX["C2"]
    iC3 = cfg.CHD_ATOM_INDEX["C3"]
    iC4 = cfg.CHD_ATOM_INDEX["C4"]
    iC5 = cfg.CHD_ATOM_INDEX["C5"]
    iC6 = cfg.CHD_ATOM_INDEX["C6"]

    d = lambda a, b: float(np.linalg.norm(coords[a] - coords[b]))

    d_c1c6 = d(iC1, iC6)
    d_c1c2 = d(iC1, iC2)
    d_c1c3 = d(iC1, iC3)
    d_c1c5 = d(iC1, iC5)
    d_c6c5 = d(iC6, iC5)
    d_c6c4 = d(iC6, iC4)
    d_c6c2 = d(iC6, iC2)

    # 二烯平面有符号高度
    diene = np.stack([coords[iC2], coords[iC3], coords[iC4], coords[iC5]], axis=0)
    centroid = diene.mean(axis=0)
    _u, _s, vh = np.linalg.svd(diene - centroid, full_matrices=False)
    normal = vh[-1]
    n = float(np.linalg.norm(normal))
    if n < 1e-12:
        h_c1 = 0.0
        h_c6 = 0.0
    else:
        normal = normal / n
        eq_C1 = np.asarray(cfg.CHD_BASE_COORDS_ANG[iC1], dtype=np.float64)
        eq_ring = np.stack([
            cfg.CHD_BASE_COORDS_ANG[iC2], cfg.CHD_BASE_COORDS_ANG[iC3],
            cfg.CHD_BASE_COORDS_ANG[iC4], cfg.CHD_BASE_COORDS_ANG[iC5],
        ], axis=0)
        eq_centroid = eq_ring.mean(axis=0)
        _u_eq, _s_eq, vh_eq = np.linalg.svd(eq_ring - eq_centroid, full_matrices=False)
        eq_normal = vh_eq[-1]
        eq_sign = float(np.dot(eq_C1 - eq_centroid, eq_normal))
        if eq_sign > 0:
            normal = -normal
        h_c1 = float(np.dot(coords[iC1] - centroid, normal))
        h_c6 = float(np.dot(coords[iC6] - centroid, normal))

    return np.array([d_c1c6, d_c1c2, d_c1c3, d_c1c5,
                     d_c6c5, d_c6c4, d_c6c2, h_c1, h_c6], dtype=np.float32)


def equilibrium_labels_for_dim(dim: int) -> np.ndarray:
    if dim != cfg.LABEL_FLAT_DIM:
        raise ValueError(f"expected {cfg.LABEL_FLAT_DIM} labels, got {dim}")
    return label_from_backbone(cfg.CHD_BASE_COORDS_ANG)


# ============================================================
# 归一化参数
# ============================================================

@dataclass
class Normalization:
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: np.ndarray
    y_std: np.ndarray

    def to_json(self) -> Dict:
        return dict(
            x_mean=self.x_mean.tolist(), x_std=self.x_std.tolist(),
            y_mean=self.y_mean.tolist(), y_std=self.y_std.tolist(),
        )

    @staticmethod
    def from_json(d: Dict) -> "Normalization":
        return Normalization(
            x_mean=np.array(d["x_mean"], dtype=np.float32),
            x_std=np.array(d["x_std"], dtype=np.float32),
            y_mean=np.array(d["y_mean"], dtype=np.float32),
            y_std=np.array(d["y_std"], dtype=np.float32),
        )


def compute_normalization(x: np.ndarray, y: np.ndarray, eps: float = 1e-8) -> Normalization:
    return Normalization(
        x_mean=(x.mean(axis=0)).astype(np.float32),
        x_std=(x.std(axis=0) + eps).astype(np.float32),
        y_mean=(y.mean(axis=0)).astype(np.float32),
        y_std=(y.std(axis=0) + eps).astype(np.float32),
    )


def save_normalization(norm: Normalization, path: Path = cfg.PATHS.norm_json) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(norm.to_json(), f, ensure_ascii=False, indent=2)


def load_normalization(path: Path = cfg.PATHS.norm_json) -> Normalization:
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    return Normalization.from_json(d)


def normalize_x(x: np.ndarray, norm: Normalization) -> np.ndarray:
    return (x - norm.x_mean) / norm.x_std


def normalize_y(y: np.ndarray, norm: Normalization) -> np.ndarray:
    return (y - norm.y_mean) / norm.y_std


def denormalize_y(y_hat: np.ndarray, norm: Normalization) -> np.ndarray:
    return y_hat * norm.y_std + norm.y_mean


# ============================================================
# H5 数据集
# ============================================================

def write_h5_dataset(path: Path, x: np.ndarray, y: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as h5f:
        h5f.create_dataset("x", data=x, compression="gzip", compression_opts=4, shuffle=True)
        h5f.create_dataset("y", data=y, compression="gzip", compression_opts=4, shuffle=True)


def read_h5_dataset(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as h5f:
        return np.array(h5f["x"]), np.array(h5f["y"])


class InMemoryDataset(torch.utils.data.Dataset):
    def __init__(self, h5_path: Path):
        print(f"[data] Loading {h5_path} into memory...", flush=True)
        with h5py.File(h5_path, "r") as h5f:
            self.x = torch.from_numpy(np.array(h5f["x"])).float()
            self.y = torch.from_numpy(np.array(h5f["y"])).float()
        print(f"[data] Loaded {self.x.shape[0]} samples, x={self.x.shape}, y={self.y.shape}", flush=True)

    def __len__(self) -> int:
        return self.x.shape[0]

    def __getitem__(self, idx: int):
        return self.x[idx].unsqueeze(0), self.y[idx]


# ============================================================
# 1D → 2D 径向填充 (radial fill)
# ============================================================

def build_radial_index(
    pattern_size: int = cfg.PATTERN_SIZE,
    pattern_scale: float = cfg.PATTERN_SCALE,
    s_pixel: float = cfg.S_PIXEL,
    s_len: int = cfg.S_LEN,
) -> np.ndarray:
    """计算 (H, W) 网格每个像素对应 1D 信号的索引 (1-based, clip 到 [1, s_len-1])。"""
    half = (pattern_size - 1) // 2
    coords = np.arange(-half, half + 1)
    if len(coords) != pattern_size:
        coords = np.arange(pattern_size) - (pattern_size - 1) / 2.0
    X, Y = np.meshgrid(coords, coords)
    radius = np.sqrt(X * X + Y * Y) * pattern_scale
    idx = np.round(radius / s_pixel).astype(np.int32)
    idx = np.clip(idx, 1, s_len - 1)
    return idx


def fill_2d_from_1d(signal_1d: np.ndarray, radial_idx: np.ndarray) -> np.ndarray:
    """按径向索引将 1D ΔsM(s) 填充到 2D (H, W) 衍射圆环图。"""
    return signal_1d[radial_idx - 1].astype(np.float32)


def compute_ground_pattern_2d(radial_idx: np.ndarray) -> np.ndarray:
    """计算 CHD 平衡结构的 2D ground 衍射图 (用于差分)。"""
    coords_eq, _, elems_eq = build_full_coords_with_locked_H(cfg.CHD_BASE_COORDS_ANG)
    sM_ground = compute_1d_scattering_signal(coords_eq, elems_eq)
    return fill_2d_from_1d(sM_ground, radial_idx)


# ============================================================
# ResNet50 2D 回归网络
# ============================================================

class ConvolutionalBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=2):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels[0], kernel_size=1, stride=stride, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels[0])
        self.conv2 = nn.Conv2d(out_channels[0], out_channels[1], kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels[1])
        self.conv3 = nn.Conv2d(out_channels[1], out_channels[2], kernel_size=1, stride=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels[2])
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_channels, out_channels[2], kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels[2])
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += identity
        return self.relu(out)


class IdentityBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels[0], kernel_size=1, stride=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels[0])
        self.conv2 = nn.Conv2d(out_channels[0], out_channels[1], kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels[1])
        self.conv3 = nn.Conv2d(out_channels[1], out_channels[2], kernel_size=1, stride=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_channels[2])
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out += identity
        return self.relu(out)


class ResNet50(nn.Module):
    def __init__(self, input_channels: int = 1, output_dim: int = cfg.LABEL_FLAT_DIM):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = nn.Sequential(
            ConvolutionalBlock(64, [64, 64, 256], stride=1),
            IdentityBlock(256, [64, 64, 256]),
            IdentityBlock(256, [64, 64, 256]),
        )
        self.layer2 = nn.Sequential(
            ConvolutionalBlock(256, [128, 128, 512], stride=2),
            IdentityBlock(512, [128, 128, 512]),
            IdentityBlock(512, [128, 128, 512]),
            IdentityBlock(512, [128, 128, 512]),
        )
        self.layer3 = nn.Sequential(
            ConvolutionalBlock(512, [256, 256, 1024], stride=2),
            IdentityBlock(1024, [256, 256, 1024]),
            IdentityBlock(1024, [256, 256, 1024]),
            IdentityBlock(1024, [256, 256, 1024]),
            IdentityBlock(1024, [256, 256, 1024]),
            IdentityBlock(1024, [256, 256, 1024]),
        )
        self.layer4 = nn.Sequential(
            ConvolutionalBlock(1024, [512, 512, 2048], stride=2),
            IdentityBlock(2048, [512, 512, 2048]),
            IdentityBlock(2048, [512, 512, 2048]),
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(2048, output_dim)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.fc(torch.flatten(self.avgpool(x), 1))
        return x


def build_model(version: str = cfg.DEFAULT_MODEL_VERSION,
                out_dim: int = cfg.LABEL_FLAT_DIM,
                **kwargs) -> nn.Module:
    if version == "resnet50":
        return ResNet50(input_channels=1, output_dim=out_dim)
    raise ValueError(f"unknown model version: {version}")
