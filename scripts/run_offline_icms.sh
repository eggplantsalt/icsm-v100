#!/usr/bin/env bash
set -euo pipefail

# 用法: bash scripts/run_offline_icms.sh <NPROC>
NPROC=${1:-1}

# ================= 修改区开始 =================
# 1. 定义根目录 (根据你的描述)
PROJ_ROOT="/tmp/icms"
cd "${PROJ_ROOT}"
# 2. 数据集目录 (rlds)
DATA_ROOT="${PROJ_ROOT}/data"

# 3. 模型目录
MODEL_PATH="${PROJ_ROOT}/models/openvla-7b"

# 4. 输出目录 (artifacts)
ARTIFACT_DIR="${PROJ_ROOT}/outputs/offline_stats"

# 5. 缓存目录 (放在 tmp 下避免撑爆 home)
CACHE_DIR="${PROJ_ROOT}/hf_cache"
# ================= 修改区结束 =================

# 自动创建必要目录
mkdir -p "${ARTIFACT_DIR}"
mkdir -p "${CACHE_DIR}"

# 设置环境变量
export HF_HOME=${CACHE_DIR}
export TRANSFORMERS_CACHE=${CACHE_DIR}
export HF_DATASETS_CACHE=${CACHE_DIR}
export TORCH_HOME="${PROJ_ROOT}/torch_cache"

echo "Running Offline ICSM..."
echo "Model: ${MODEL_PATH}"
echo "Data:  ${DATA_ROOT}"
echo "Out:   ${ARTIFACT_DIR}"

python -m research.icms.offline_icms \
  --vla_path "${MODEL_PATH}" \
  --cache_dir "${CACHE_DIR}" \
  --data_root_dir "${DATA_ROOT}" \
  --probe_root_dir "${DATA_ROOT}" \
  --artifact_dir "${ARTIFACT_DIR}" \
  --batch_size 8 \
  --max_samples 500 \
  --sensitivity_samples 128 \
  --probe_shuffle_buffer_size 1000 \
  --probe_num_parallel_calls 4 \
  --r 128 \
  --epsilon 1e-3 \
  --probe_dataset_name libero_spatial_no_noops \
  --load_in_8bit False