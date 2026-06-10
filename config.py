"""
CHD (1,3-cyclohexadiene) 深度学习重建反演 — 配置文件

原子编号采用 Dao Xiang (SJTU) 论文约定：
  Ring: C1—C2=C3—C4=C5—C6—(C1)
  - C2=C3, C4=C5 为双键 (sp2)
  - C1, C6 为 sp3 碳 (各带 2H)
  - C1–C6 为断裂的 σ 键 (ring-opening)

参考文献:
  Jiang, Zhang, Wang, …, Xiang, Nature Communications (2025)
  "Super-resolution femtosecond electron diffraction reveals electronic
   and nuclear dynamics at conical intersections"
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np


DEFAULT_MODEL_VERSION = "resnet50"

# =========================
# 路径配置
# =========================

@dataclass(frozen=True)
class Paths:
    root: Path = Path(__file__).resolve().parent
    params_dir: Path = root / "params"
    training_data_dir: Path = root / "file_training_data"
    models_dir: Path = root / "params" / "models"
    results_dir: Path = root / "results"

    norm_json: Path = params_dir / "normalization_CHD.json"
    train_h5: Path = training_data_dir / "train_CHD.h5"
    val_h5: Path = training_data_dir / "val_CHD.h5"
    checkpoint_pt: Path = models_dir / "chd_best.pt"

    # DPWA 散射因子 (复用 NMM 项目中的 C / H 散射因子)
    dpwa_dir: Path = root.parent / "params" / "DPWA"

    # 实验数据
    exp_bootstrap_mat: Path = root.parent / "file_CHD_bootstrap.mat"


PATHS = Paths()


# =========================
# S 轴配置
# =========================

S_LEN = 681
S_MIN = 0.0
S_MAX = 15.0
S_GRID = np.linspace(S_MIN, S_MAX, S_LEN).astype(np.float64)

S_CUTOFF_MIN = 1.0
S_CUTOFF_MAX = 12.0

# 截断到实验数据有效范围 [0.75, 10.1] → ~425 pts
S_TRUNC_MIN = 0.75
S_TRUNC_MAX = 10.1
_s_trunc_mask = (S_GRID >= S_TRUNC_MIN) & (S_GRID <= S_TRUNC_MAX)
S_GRID_TRUNC = S_GRID[_s_trunc_mask].copy()
S_LEN_TRUNC = len(S_GRID_TRUNC)

# 2D 径向填充配置 (1D ΔsM → 2D 衍射圆环图)
PATTERN_SIZE = 421          # 像素 (421×421)
PATTERN_SCALE = 0.05        # Å⁻¹ per pixel
S_PIXEL = 0.0245            # 径向索引步长 (与 1D s 网格步长一致)


# =========================
# CHD 原子顺序与元素信息
# =========================

CHD_ATOM_ORDER = ["C1", "C2", "C3", "C4", "C5", "C6"]

CHD_ATOM_Z = {
    "C": 6,
    "H": 1,
}

CHD_ATOM_INDEX = {name: i for i, name in enumerate(CHD_ATOM_ORDER)}


# =========================
# 基态骨架坐标（Å）— Dao Xiang convention
# =========================
# C1, C6 为 sp3 (各带 2H)；C2,C3,C4,C5 为 sp2 (各带 1H)
# C1-C6 = 1.540 Å (σ bond, breaking bond)
# C2=C3 = 1.340 Å, C4=C5 = 1.340 Å (double bonds)
# C3-C4 = 1.440 Å (conjugated single bond)
# C1-C2 = C5-C6 = 1.502 Å (allylic single bonds)

CHD_BASE_COORDS_ANG = np.array(
    [
        [-0.78870000, -1.26440000, -0.09070000],  # C1 (sp3)
        [-1.41740000,  0.09490000,  0.02470000],  # C2 (sp2, =C3)
        [-0.69590000,  1.22360000,  0.04780000],  # C3 (sp2, =C2)
        [ 0.74110000,  1.19680000, -0.04790000],  # C4 (sp2, =C5)
        [ 1.42000000,  0.04210000, -0.02470000],  # C5 (sp2, =C4)
        [ 0.74090000, -1.29290000,  0.09070000],  # C6 (sp3)
    ],
    dtype=np.float64,
)


# =========================
# H 原子"锁死"偏移（Å）
# =========================
# H 坐标 = parent_C + 固定偏移向量

H_LOCKED_OFFSETS_ANG = {
    "C1": [
        np.array([-0.4565, -0.6709,  0.7375]),
        np.array([-0.2535, -0.4082, -0.9865]),
    ],
    "C2": [
        np.array([-1.0833,  0.0560,  0.0524]),
    ],
    "C3": [
        np.array([-0.4860,  0.9665,  0.0750]),
    ],
    "C4": [
        np.array([ 0.5217,  0.9478, -0.0749]),
    ],
    "C5": [
        np.array([ 1.0845,  0.0155, -0.0524]),
    ],
    "C6": [
        np.array([ 0.4313, -0.6875, -0.7375]),
        np.array([ 0.2382, -0.4173,  0.9865]),
    ],
}


# =========================
# 固定与可动原子
# =========================
# 固定: 二烯骨架 (C2,C3,C4,C5)
# 可动: sp3 碳 (C1,C6) — 参与 ring-opening

FIXED_ATOMS = ["C2", "C3", "C4", "C5"]
MOVING_ATOMS = ["C1", "C6"]


# =========================
# 训练数据生成：采样参数
# =========================
# 参考 Dao Xiang (SJTU) 2025: ring-opening 判据 C1-C6 > 3 Å @ 400 fs

GEN_N_SAMPLES_TRAIN = 50000
GEN_N_SAMPLES_VAL = 5000
GEN_RANDOM_SEED = 20260610

# ---- C1 采样 ----
# 近平衡各向同性
GEN_C1_ISO_PROB = 0.15
GEN_C1_ISO_SIGMA_ANG = 0.18
GEN_C1_ISO_MAX_RADIUS_ANG = 0.50

# ring-opening 偏置采样 (沿 C1←C6 方向)
GEN_C1_MAIN_MEAN_ANG = 0.80
GEN_C1_MAIN_SIGMA_ANG = 0.70
GEN_C1_MAIN_MIN_ANG = 0.0
GEN_C1_MAIN_MAX_ANG = 2.5
GEN_C1_PERP_SIGMA_ANG = 0.40
GEN_C1_NORMAL_SIGMA_ANG = 0.35
GEN_C1_TOTAL_MAX_RADIUS_ANG = 3.0

# ---- C6 采样 ---- (对称，沿 C6←C1 方向)
GEN_C6_ISO_PROB = 0.15
GEN_C6_ISO_SIGMA_ANG = 0.18
GEN_C6_ISO_MAX_RADIUS_ANG = 0.50

GEN_C6_MAIN_MEAN_ANG = 0.80
GEN_C6_MAIN_SIGMA_ANG = 0.70
GEN_C6_MAIN_MIN_ANG = 0.0
GEN_C6_MAIN_MAX_ANG = 2.5
GEN_C6_PERP_SIGMA_ANG = 0.40
GEN_C6_NORMAL_SIGMA_ANG = 0.35
GEN_C6_TOTAL_MAX_RADIUS_ANG = 3.0

# 平衡态采样比例
GEN_EQUIL_FRACTION = 0.20

# ---- 约束 ----
# C1-C6 距离范围：排除物理不合理的样本
GEN_C1C6_MIN_ANG = 0.80
GEN_C1C6_MAX_ANG = 6.00


# =========================
# 噪声策略
# =========================

NOISE_ENABLE = True
NOISE_GAUSS_STD_RANGE = (0.002, 0.02)
NOISE_GAUSS_SCALE_WITH_S = True
NOISE_DRIFT_ENABLE = False
NOISE_DRIFT_STD_RANGE = (0.0, 0.01)
NOISE_DRIFT_SMOOTH_WINDOW = 31
NOISE_SPIKE_ENABLE = False
NOISE_SPIKE_PROB = 0.002
NOISE_SPIKE_SCALE = 0.2


# =========================
# 标签定义（9 维）
# =========================
# 7 个距离 + 2 个有符号高度

LABEL_ATOMS = ["C1", "C2", "C3", "C4", "C5", "C6"]
LABEL_PAIR_NAMES = [
    "C1-C6",   # breaking bond
    "C1-C2",   # C1 to adjacent diene
    "C1-C3",   # C1 cross-ring
    "C1-C5",   # C1 to far diene
    "C6-C5",   # C6 to adjacent diene
    "C6-C4",   # C6 cross-ring
    "C6-C2",   # C6 to far diene
    "h_C1",    # C1 signed height above diene plane
    "h_C6",    # C6 signed height above diene plane
]
LABEL_FLAT_DIM = 9


# =========================
# 实验数据参数
# =========================
# CHD bootstrap mat 内的 key
EXP_SIGNAL_KEY = "bootstrap_PD"  # percent difference ΔI/I₀
EXP_S_KEY = "s"
EXP_T_KEY = "t"
EXP_PREPUMP_END_IDX = 17  # t < 0 的索引
