"""
从预测的 9 维标签重建 CHD 分子 3D 结构并可视化

输入: 9 维标签 [C1-C6, C1-C2, C1-C3, C1-C5, C6-C5, C6-C4, C6-C2, h_C1, h_C6]
输出: C1 和 C6 的 3D 坐标（固定原子 C2,C3,C4,C5 已知）

重建步骤:
1. C1 定位: trilaterate(C2, C3, C5, d_C1C2, d_C1C3, d_C1C5) → 2 个镜像解
2. C6 定位: trilaterate(C5, C4, C2, d_C6C5, d_C6C4, d_C6C2) → 2 个镜像解
3. 用 d(C1-C6) 从 4 种组合中选出最匹配的解
4. 用 h_C1, h_C6 作为辅助判别（高度符号一致性）
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config as cfg
import functions as fn


def _diene_plane_normal(base_coords: np.ndarray = cfg.CHD_BASE_COORDS_ANG):
    """计算二烯平面 (C2,C3,C4,C5) 的法向量和质心。"""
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
        return np.array([0, 0, 1.0]), centroid
    normal = normal / n
    # 用基态 C1 确定符号: C1 在负方向
    eq_C1 = np.asarray(cfg.CHD_BASE_COORDS_ANG[cfg.CHD_ATOM_INDEX["C1"]], dtype=np.float64)
    if float(np.dot(eq_C1 - centroid, normal)) > 0:
        normal = -normal
    return normal, centroid


def _signed_height(point: np.ndarray, normal: np.ndarray, centroid: np.ndarray) -> float:
    return float(np.dot(np.asarray(point, dtype=np.float64) - centroid, normal))


def reconstruct_from_labels(
    labels: np.ndarray,  # (9,)
    base_coords: np.ndarray = cfg.CHD_BASE_COORDS_ANG,
    prev_c1: np.ndarray | None = None,
    prev_c6: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    从 9 维标签重建 C1 和 C6 的 3D 坐标。
    返回: (C1_xyz, C6_xyz, success)
    """
    d_c1c6, d_c1c2, d_c1c3, d_c1c5, d_c6c5, d_c6c4, d_c6c2, h_c1, h_c6 = labels

    iC1 = cfg.CHD_ATOM_INDEX["C1"]
    iC2 = cfg.CHD_ATOM_INDEX["C2"]
    iC3 = cfg.CHD_ATOM_INDEX["C3"]
    iC4 = cfg.CHD_ATOM_INDEX["C4"]
    iC5 = cfg.CHD_ATOM_INDEX["C5"]
    iC6 = cfg.CHD_ATOM_INDEX["C6"]

    C2 = base_coords[iC2]
    C3 = base_coords[iC3]
    C4 = base_coords[iC4]
    C5 = base_coords[iC5]

    normal, centroid = _diene_plane_normal(base_coords)

    try:
        # C1 via trilaterate(C2, C3, C5)
        C1_sol1, C1_sol2 = fn.trilaterate_three_spheres(
            C2, C3, C5, d_c1c2, d_c1c3, d_c1c5, min_h=1e-6
        )
        # C6 via trilaterate(C5, C4, C2)
        C6_sol1, C6_sol2 = fn.trilaterate_three_spheres(
            C5, C4, C2, d_c6c5, d_c6c4, d_c6c2, min_h=1e-6
        )
    except ValueError:
        return base_coords[iC1].copy(), base_coords[iC6].copy(), False

    # 评估 4 种组合
    candidates = []
    for C1_cand in [C1_sol1, C1_sol2]:
        for C6_cand in [C6_sol1, C6_sol2]:
            c1c6_pred = float(np.linalg.norm(C1_cand - C6_cand))
            dist_err = abs(c1c6_pred - d_c1c6)

            # 高度一致性评分
            h1_pred = _signed_height(C1_cand, normal, centroid)
            h6_pred = _signed_height(C6_cand, normal, centroid)
            h_err = abs(h1_pred - h_c1) + abs(h6_pred - h_c6)

            score = dist_err + 0.3 * h_err
            candidates.append((
                np.asarray(C1_cand, dtype=np.float64),
                np.asarray(C6_cand, dtype=np.float64),
                score,
                dist_err,
            ))

    # 时间连续性: 如果有前一帧，优先选近的
    if prev_c1 is not None and prev_c6 is not None:
        best_score = min(c[2] for c in candidates)
        near_best = [c for c in candidates if c[2] <= best_score + 0.15]
        if len(near_best) > 1:
            near_best.sort(key=lambda c: (
                float(np.linalg.norm(c[0] - prev_c1)) +
                float(np.linalg.norm(c[1] - prev_c6))
            ))
            best = near_best[0]
        else:
            best = min(candidates, key=lambda c: c[2])
    else:
        best = min(candidates, key=lambda c: c[2])

    return best[0].copy(), best[1].copy(), True


def reconstruct_trajectory(
    y_mean: np.ndarray,  # (T, 9)
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    对每个时间点重建 C1 和 C6 坐标。
    返回: (C1_traj, C6_traj, success_flags)
    """
    n_t = y_mean.shape[0]
    C1_traj = np.zeros((n_t, 3), dtype=np.float64)
    C6_traj = np.zeros((n_t, 3), dtype=np.float64)
    success = np.zeros(n_t, dtype=bool)

    prev_c1 = None
    prev_c6 = None
    for t in range(n_t):
        C1_traj[t], C6_traj[t], success[t] = reconstruct_from_labels(
            y_mean[t], prev_c1=prev_c1, prev_c6=prev_c6
        )
        if success[t]:
            prev_c1 = C1_traj[t].copy()
            prev_c6 = C6_traj[t].copy()

    return C1_traj, C6_traj, success


def plot_key_distances(
    y_mean: np.ndarray,
    y_std: np.ndarray | None,
    td: np.ndarray,
    out_path: str,
):
    """绘制关键距离随时间变化。"""
    label_names = cfg.LABEL_PAIR_NAMES
    eq = fn.equilibrium_labels_for_dim(cfg.LABEL_FLAT_DIM)

    fig, axes = plt.subplots(3, 3, figsize=(15, 12), sharex=True)
    fig.suptitle("CHD Predicted Distances vs Time", fontsize=13, fontweight="bold")

    colors = ["#e74c3c", "#2ecc71", "#3498db", "#f39c12", "#9b59b6", "#1abc9c", "#e67e22", "#c0392b", "#27ae60"]

    for i, (name, ax) in enumerate(zip(label_names, axes.flat)):
        ax.axhline(eq[i], color="gray", ls="--", lw=1, alpha=0.6,
                   label=f"eq={eq[i]:.3f}")
        ax.axvline(0, color="gray", ls="--", lw=0.8, alpha=0.5)
        ax.plot(td[:len(y_mean)], y_mean[:, i], "-o", ms=3, color=colors[i],
                label=name)
        if y_std is not None:
            ax.fill_between(td[:len(y_mean)],
                            y_mean[:, i] - y_std[:, i],
                            y_mean[:, i] + y_std[:, i],
                            color=colors[i], alpha=0.15)
        ax.set_ylabel("Å" if i < 7 else "Å (height)")
        ax.set_title(name, fontsize=10)
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=7)

    for ax in axes[-1]:
        ax.set_xlabel("Time delay (fs)")

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"[reconstruct] saved: {out_path}")


def plot_structure_snapshots(
    C1_traj: np.ndarray,
    C6_traj: np.ndarray,
    success: np.ndarray,
    td: np.ndarray,
    out_path: str,
    n_frames: int = 12,
    view_elev: float = 25.0,
    view_azim: float = 135.0,
):
    """绘制多帧分子结构快照（3D）。"""
    base = cfg.CHD_BASE_COORDS_ANG
    iC1 = cfg.CHD_ATOM_INDEX["C1"]
    iC6 = cfg.CHD_ATOM_INDEX["C6"]

    # 环连接: C1-C2-C3-C4-C5-C6-C1
    ring_order = ["C1", "C2", "C3", "C4", "C5", "C6"]

    valid_frames = np.where(success)[0]
    if len(valid_frames) == 0:
        print("[reconstruct] WARNING: no successful frames for snapshot plot")
        return
    if len(valid_frames) <= n_frames:
        frame_indices = valid_frames.tolist()
    else:
        grid = np.linspace(0, len(valid_frames) - 1, n_frames)
        frame_indices = valid_frames[np.round(grid).astype(int)].tolist()

    n_frames = len(frame_indices)
    n_cols = min(4, n_frames)
    n_rows = (n_frames + n_cols - 1) // n_cols

    fig = plt.figure(figsize=(4.6 * n_cols, 4.6 * n_rows))
    fig.suptitle("CHD Structure Reconstruction", fontsize=13, fontweight="bold")

    for panel_idx, t_idx in enumerate(frame_indices):
        ax = fig.add_subplot(n_rows, n_cols, panel_idx + 1, projection='3d')

        frame_backbone = base.copy()
        frame_backbone[iC1] = C1_traj[t_idx]
        frame_backbone[iC6] = C6_traj[t_idx]
        coords_all, atom_names, atom_elems = fn.build_full_coords_with_locked_H(frame_backbone)
        atom_map = {name: coords_all[idx] for idx, name in enumerate(atom_names)}

        # H 原子
        for name, elem, pos in zip(atom_names, atom_elems, coords_all):
            if elem == "H":
                ax.scatter(*pos, s=12, c="#cccccc", alpha=0.45, edgecolors="none", zorder=1)

        # 固定骨架原子 (C2,C3,C4,C5)
        for name in ["C2", "C3", "C4", "C5"]:
            pos = atom_map[name]
            ax.scatter(*pos, s=70, c="gray", edgecolors="black", linewidths=0.4, zorder=4)
            ax.text(pos[0], pos[1], pos[2] + 0.13, name, fontsize=6.5, ha="center")

        # 可动原子
        C1 = atom_map["C1"]
        C6 = atom_map["C6"]
        ax.scatter(*C1, s=115, c="blue", edgecolors="black", linewidths=0.5, zorder=5)
        ax.text(C1[0], C1[1], C1[2] + 0.13, "C1", fontsize=7, ha="center", color="blue")
        ax.scatter(*C6, s=115, c="green", edgecolors="black", linewidths=0.5, zorder=5)
        ax.text(C6[0], C6[1], C6[2] + 0.13, "C6", fontsize=7, ha="center", color="green")

        # 基态位置 (半透明)
        ax.scatter(*base[iC1], s=60, c="blue", alpha=0.2, marker="x", zorder=3)
        ax.scatter(*base[iC6], s=60, c="green", alpha=0.2, marker="x", zorder=3)

        # 环骨架
        for i in range(len(ring_order)):
            a1 = ring_order[i]
            a2 = ring_order[(i + 1) % len(ring_order)]
            p1, p2 = atom_map[a1], atom_map[a2]
            lw = 2.0 if (a1 in ("C1", "C6") and a2 in ("C1", "C6")) else 1.5
            ls = "--" if (a1 == "C1" and a2 == "C6") or (a1 == "C6" and a2 == "C1") else "-"
            ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]],
                    f"k{ls}", lw=lw, alpha=0.6)

        # C1-C6 键长
        d_c1c6 = float(np.linalg.norm(C1 - C6))
        mid = (C1 + C6) / 2
        ax.text(mid[0], mid[1], mid[2] + 0.2,
                f"{d_c1c6:.2f}Å", fontsize=7, color="red", ha="center", fontweight="bold")

        ax.set_xlabel("X (Å)", fontsize=7)
        ax.set_ylabel("Y (Å)", fontsize=7)
        ax.set_zlabel("Z (Å)", fontsize=7)
        t_label = f"{td[t_idx]:.0f} fs" if t_idx < len(td) else f"t{t_idx}"
        ax.set_title(f"t = {t_label}", fontsize=10)
        ax.view_init(elev=view_elev, azim=view_azim)

        all_pos = coords_all
        center = all_pos.mean(axis=0)
        max_range = max(all_pos.max(axis=0) - all_pos.min(axis=0)) / 2 + 1.0
        ax.set_xlim(center[0] - max_range, center[0] + max_range)
        ax.set_ylim(center[1] - max_range, center[1] + max_range)
        ax.set_zlim(center[2] - max_range, center[2] + max_range)
        ax.tick_params(labelsize=6)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"[reconstruct] saved: {out_path}")


def plot_c1c6_distance_vs_time(
    y_mean: np.ndarray,
    y_std: np.ndarray | None,
    td: np.ndarray,
    out_path: str,
):
    """C1-C6 breaking bond 距离随时间变化 — 核心结果图。"""
    eq_c1c6 = fn.equilibrium_labels_for_dim(cfg.LABEL_FLAT_DIM)[0]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axhline(eq_c1c6, color="gray", ls="--", lw=1.5, alpha=0.6,
               label=f"Equilibrium C1-C6 = {eq_c1c6:.3f} Å")
    ax.axhline(3.0, color="red", ls=":", lw=1, alpha=0.5,
               label="Ring-opening threshold (3.0 Å)")
    ax.axvline(0, color="gray", ls="--", lw=0.8, alpha=0.5)

    n = min(len(td), len(y_mean))
    ax.plot(td[:n], y_mean[:n, 0], "-o", ms=4, color="#e74c3c",
            label="C1-C6 (predicted)")
    if y_std is not None:
        ax.fill_between(td[:n],
                        y_mean[:n, 0] - y_std[:n, 0],
                        y_mean[:n, 0] + y_std[:n, 0],
                        color="#e74c3c", alpha=0.15, label="±1σ bootstrap")

    ax.set_xlabel("Time delay (fs)", fontsize=11)
    ax.set_ylabel("C1-C6 distance (Å)", fontsize=11)
    ax.set_title("CHD Ring-Opening: C1-C6 Bond Distance vs Time",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"[reconstruct] saved: {out_path}")


def plot_displacement_from_equilibrium(
    C1_traj: np.ndarray,
    C6_traj: np.ndarray,
    success: np.ndarray,
    td: np.ndarray,
    out_path: str,
):
    base = cfg.CHD_BASE_COORDS_ANG
    iC1 = cfg.CHD_ATOM_INDEX["C1"]
    iC6 = cfg.CHD_ATOM_INDEX["C6"]

    C1_disp = C1_traj - base[iC1][None, :]
    C6_disp = C6_traj - base[iC6][None, :]
    C1_mag = np.linalg.norm(C1_disp, axis=1)
    C6_mag = np.linalg.norm(C6_disp, axis=1)

    mask = success
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    fig.suptitle("CHD: Atomic Displacement from Equilibrium",
                 fontsize=13, fontweight="bold")

    ax = axes[0]
    ax.axvline(0, color="gray", ls="--", lw=0.8)
    ax.plot(td[mask], C1_mag[mask], "-o", ms=3, color="blue", label="C1 |Δr|")
    ax.plot(td[mask], C6_mag[mask], "-o", ms=3, color="green", label="C6 |Δr|")
    ax.set_ylabel("Displacement (Å)")
    ax.set_title("Total Displacement Magnitude")
    ax.legend()
    ax.grid(True, alpha=0.25)

    coord_labels = ["X", "Y", "Z"]
    ax = axes[1]
    ax.axvline(0, color="gray", ls="--", lw=0.8)
    ax.axhline(0, color="black", lw=0.5)
    for j, (lbl, c) in enumerate(zip(coord_labels, ["#e74c3c", "#2ecc71", "#3498db"])):
        ax.plot(td[mask], C1_disp[mask, j], "-o", ms=2, color=c, label=f"C1 Δ{lbl}", alpha=0.8)
        ax.plot(td[mask], C6_disp[mask, j], "--s", ms=2, color=c, label=f"C6 Δ{lbl}", alpha=0.6)
    ax.set_ylabel("Per-axis Displacement (Å)")
    ax.set_xlabel("Time delay (fs)")
    ax.set_title("Per-Axis Displacement")
    ax.legend(fontsize=7, ncol=3)
    ax.grid(True, alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"[reconstruct] saved: {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", type=str, required=True,
                    help="推理结果 npz 文件（需含 y_mean, 9-dim）")
    ap.add_argument("--out_dir", type=str, default="results/reconstruction")
    ap.add_argument("--n_frames", type=int, default=12)
    args = ap.parse_args()

    d = np.load(args.npz, allow_pickle=True)
    y_mean = d["y_mean"]
    y_std = d.get("y_std", None)
    t_exp = d.get("t_exp", None)

    n_t, n_dim = y_mean.shape
    print(f"[reconstruct] loaded: {args.npz}, shape={y_mean.shape}")

    if n_dim < 9:
        print(f"[reconstruct] ERROR: need 9-dim labels for CHD reconstruction, got {n_dim}")
        return

    if t_exp is None:
        t_exp = np.arange(n_t, dtype=np.float64)
        print("[reconstruct] WARNING: no t_exp in npz, using index as time axis")

    td = t_exp[:n_t]

    # 重建轨迹
    C1_traj, C6_traj, success = reconstruct_trajectory(y_mean)
    n_success = success.sum()
    print(f"[reconstruct] success: {n_success}/{n_t} time points")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 保存重建结果
    np.savez(out_dir / "reconstruction.npz",
             C1_traj=C1_traj, C6_traj=C6_traj, success=success,
             td=td, y_mean=y_mean)

    # C1-C6 距离 vs 时间（核心结果）
    plot_c1c6_distance_vs_time(y_mean, y_std, td,
                                str(out_dir / "c1c6_distance_vs_time.png"))

    # 全部距离 vs 时间
    plot_key_distances(y_mean, y_std, td,
                       str(out_dir / "all_distances_vs_time.png"))

    # 3D 结构快照
    plot_structure_snapshots(C1_traj, C6_traj, success, td,
                            str(out_dir / "structure_snapshots.png"),
                            n_frames=args.n_frames)

    # 位移图
    plot_displacement_from_equilibrium(C1_traj, C6_traj, success, td,
                                       str(out_dir / "displacement_from_equilibrium.png"))


if __name__ == "__main__":
    main()
