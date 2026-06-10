#!/usr/bin/env bash
# CHD 2D ResNet50 full pipeline: datagen -> train (3-seed ensemble) -> inference -> reconstruct
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# ============================================================
# Parameters (matching NMM V10 / ensemble best settings)
# ============================================================
TRAIN_N=${TRAIN_N:-30000}
VAL_N=${VAL_N:-10000}
EPOCHS=${EPOCHS:-22}
BATCH_SIZE=${BATCH_SIZE:-128}
LR=${LR:-2.0e-4}
WARMUP=${WARMUP:-3}
PATIENCE=${PATIENCE:-15}
ARCH=${ARCH:-resnet50}
BEST_METRIC=${BEST_METRIC:-key_mae}
ALPHA=${ALPHA:-0.015}
SEEDS=(42 12345 20260311)

DATA_DIR="$SCRIPT_DIR/file_training_data"
TRAIN_H5="$DATA_DIR/train_2d.h5"
VAL_H5="$DATA_DIR/val_2d.h5"
NORM_JSON="$SCRIPT_DIR/params/normalization_2d.json"
EXP_MAT="$SCRIPT_DIR/../file_CHD_bootstrap.mat"

echo "============================================================"
echo "CHD 2D ResNet50 Pipeline"
echo "============================================================"
echo "train_n=$TRAIN_N val_n=$VAL_N epochs=$EPOCHS batch=$BATCH_SIZE lr=$LR"
echo "arch=$ARCH best_metric=$BEST_METRIC alpha=$ALPHA"
echo "seeds=${SEEDS[*]}"
echo "============================================================"

# ============================================================
# Step 1: Generate 2D training data
# ============================================================
if [ ! -f "$TRAIN_H5" ] || [ ! -f "$VAL_H5" ]; then
    echo "[pipeline] Step 1: Generating 2D training data..."
    python datagen_2d.py \
        --train_n "$TRAIN_N" \
        --val_n "$VAL_N" \
        --train_h5 "$TRAIN_H5" \
        --val_h5 "$VAL_H5" \
        --norm_json "$NORM_JSON" \
        --no_drift \
        --pattern_size 421 \
        --pattern_scale 0.05 \
        --s_pixel 0.0245
    echo "[pipeline] Step 1 done."
else
    echo "[pipeline] Step 1: Training data already exists, skipping."
fi

# ============================================================
# Step 2: Train 3-seed ensemble
# ============================================================
echo "[pipeline] Step 2: Training 3-seed ensemble..."

for SEED in "${SEEDS[@]}"; do
    CKPT_DIR="$SCRIPT_DIR/params/models/seed_${SEED}"
    CKPT_PATH="$CKPT_DIR/best.pt"
    EPOCH_DIR="$CKPT_DIR/epochs"

    if [ -f "$CKPT_PATH" ]; then
        echo "  [seed=$SEED] Already trained, skipping."
        continue
    fi

    echo "  [seed=$SEED] Training..."
    mkdir -p "$CKPT_DIR" "$EPOCH_DIR"

    python train.py \
        --train_h5 "$TRAIN_H5" \
        --val_h5 "$VAL_H5" \
        --norm_json "$NORM_JSON" \
        --out_ckpt "$CKPT_PATH" \
        --arch "$ARCH" \
        --epochs "$EPOCHS" \
        --batch_size "$BATCH_SIZE" \
        --lr "$LR" \
        --warmup_epochs "$WARMUP" \
        --patience "$PATIENCE" \
        --seed "$SEED" \
        --in_memory \
        --best_metric "$BEST_METRIC" \
        --save_each_epoch_dir "$EPOCH_DIR"

    echo "  [seed=$SEED] Training done. Best ckpt: $CKPT_PATH"
done

echo "[pipeline] Step 2 done."

# ============================================================
# Step 3: Synth sanity check (first seed only)
# ============================================================
FIRST_SEED=${SEEDS[0]}
SYNTH_NPZ="$SCRIPT_DIR/results/synth_seed${FIRST_SEED}.npz"

if [ ! -f "$SYNTH_NPZ" ]; then
    echo "[pipeline] Step 3: Synth sanity check (seed=$FIRST_SEED)..."
    mkdir -p "$SCRIPT_DIR/results"
    python inference.py \
        --ckpt "$SCRIPT_DIR/params/models/seed_${FIRST_SEED}/best.pt" \
        --mode synth \
        --out_npz "$SYNTH_NPZ" \
        --synth_n 2000
    echo "[pipeline] Step 3 done."
else
    echo "[pipeline] Step 3: Synth results exist, skipping."
fi

# ============================================================
# Step 4: Experimental inference (each seed)
# ============================================================
if [ -f "$EXP_MAT" ]; then
    echo "[pipeline] Step 4: Experimental inference..."
    for SEED in "${SEEDS[@]}"; do
        EXP_NPZ="$SCRIPT_DIR/results/inference_exp_seed${SEED}.npz"
        if [ -f "$EXP_NPZ" ]; then
            echo "  [seed=$SEED] Exp inference already done, skipping."
            continue
        fi
        echo "  [seed=$SEED] Running exp inference..."
        python inference.py \
            --ckpt "$SCRIPT_DIR/params/models/seed_${SEED}/best.pt" \
            --mode exp \
            --out_npz "$EXP_NPZ" \
            --exp_mat "$EXP_MAT" \
            --alpha "$ALPHA"
        echo "  [seed=$SEED] Exp inference done."
    done
    echo "[pipeline] Step 4 done."
else
    echo "[pipeline] Step 4: Experimental data not found ($EXP_MAT), skipping."
fi

# ============================================================
# Step 5: Ensemble average
# ============================================================
if [ -f "$EXP_MAT" ]; then
    ENSEMBLE_NPZ="$SCRIPT_DIR/results/inference_exp_ensemble.npz"
    if [ ! -f "$ENSEMBLE_NPZ" ]; then
        echo "[pipeline] Step 5: Ensemble averaging..."
        python -c "
import numpy as np
from pathlib import Path

seeds = [42, 12345, 20260311]
results_dir = Path('$SCRIPT_DIR/results')

y_all_list = []
for s in seeds:
    f = results_dir / f'inference_exp_seed{s}.npz'
    if not f.exists():
        print(f'  WARNING: {f} not found, skipping')
        continue
    d = np.load(f)
    y_all_list.append(d['y_mean'])
    print(f'  loaded {f.name}: y_mean shape={d[\"y_mean\"].shape}')

if not y_all_list:
    print('  ERROR: no seed results found')
    exit(1)

y_stack = np.stack(y_all_list, axis=0)  # (n_seeds, T, 9)
y_mean = y_stack.mean(axis=0)
y_std = y_stack.std(axis=0)

# Also load common metadata from first file
d0 = np.load(results_dir / f'inference_exp_seed{seeds[0]}.npz', allow_pickle=True)
out = dict(
    y_mean=y_mean.astype(np.float32),
    y_std=y_std.astype(np.float32),
    t_exp=d0['t_exp'],
    label_names=d0['label_names'],
    equilibrium=d0['equilibrium'],
    alpha=d0['alpha'],
    n_seeds=np.array(len(y_all_list)),
)
np.savez(results_dir / 'inference_exp_ensemble.npz', **out)
print(f'  Ensemble saved: {results_dir / \"inference_exp_ensemble.npz\"}')
print(f'  Seeds used: {len(y_all_list)}')
"
        echo "[pipeline] Step 5 done."
    else
        echo "[pipeline] Step 5: Ensemble already exists, skipping."
    fi
fi

# ============================================================
# Step 6: Reconstruction
# ============================================================
if [ -f "$SCRIPT_DIR/results/inference_exp_ensemble.npz" ]; then
    echo "[pipeline] Step 6: Reconstruction..."
    python reconstruct.py \
        --npz "$SCRIPT_DIR/results/inference_exp_ensemble.npz" \
        --out_dir "$SCRIPT_DIR/results/reconstruction"
    echo "[pipeline] Step 6 done."
fi

echo "============================================================"
echo "CHD 2D Pipeline Complete!"
echo "============================================================"
