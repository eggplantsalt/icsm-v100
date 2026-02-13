#!/usr/bin/env bash
set -euo pipefail

# 用法: bash scripts/run_method_train.sh [NPROC] [TARGET_STEPS]
# 示例: bash scripts/run_method_train.sh 8 10000

NPROC=${1:-8}           # 默认 8 卡
TARGET_STEPS=${2:-10000}
SAVE_STEPS=${3:-1000}
EVAL_EVERY=${4:-1000}
PATIENCE=${5:-5}

# ================= 1. 核心路径修改 (适配 V100 环境) =================
PROJ_ROOT=/tmp/icms
cd "${PROJ_ROOT}"
CFG_PATH=configs/method_icsm_hsw_thermostat.yaml

# 确保 Python 环境路径正确 (如果不确定 conda 路径，可以用 `which python`)
OPENVLA_ENV=${OPENVLA_ENV:-/root/miniconda3/envs/openvla}
OPENVLA_PY=${OPENVLA_PY:-${OPENVLA_ENV}/bin/python}
OPENVLA_TORCHRUN=${OPENVLA_TORCHRUN:-${OPENVLA_ENV}/bin/torchrun}

# 如果找不到指定环境的 python，尝试使用系统默认的
if [[ ! -x "${OPENVLA_PY}" ]]; then
  echo "[warn] Specified env python not found. Using system python: $(which python)"
  OPENVLA_PY=$(which python)
  OPENVLA_TORCHRUN=$(which torchrun)
fi

export PATH=$(dirname "${OPENVLA_PY}"):${PATH}

# ================= 2. 缓存与日志路径映射 =================
export HF_HOME=${PROJ_ROOT}/hf_cache
export TRANSFORMERS_CACHE=${PROJ_ROOT}/hf_cache
export HF_DATASETS_CACHE=${PROJ_ROOT}/hf_cache
export TORCH_HOME=${PROJ_ROOT}/torch_cache
export WANDB_DIR=${PROJ_ROOT}/outputs  # WandB 日志放 outputs 里
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export PYTHONUNBUFFERED=1

# 这里的 PYTHONPATH 必须包含当前代码库根目录
export PYTHONPATH=${PROJ_ROOT}:${PROJ_ROOT}/LIBERO:${PYTHONPATH:-}

# 优化 V100 显存分配
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# ================= 3. 硬件配置 (强制 V100 8卡配置) =================
# 你也可以在 yaml 里写 server_profile: v100_8gpu，这里做个强制兜底
SERVER_PROFILE="v100_8gpu"

case "${SERVER_PROFILE}" in
  v100_8gpu)
    DEFAULT_NPROC=8
    DEFAULT_BATCH=2        # V100 32G 可以试 2，如果是 16G 改成 1
    DEFAULT_ACCUM=4        # 8卡 * 2Batch * 4Accum = 64 (有效Batch)
    DEFAULT_PROBE_BATCH=4
    DEFAULT_THERMO_UPDATE=100
    DEFAULT_THERMO_WARMUP=100
    DEFAULT_RLDS_FRAME_CALLS=8   # 8卡机器 CPU 负载高，调低 worker
    DEFAULT_RLDS_TRAJ_THREADS=4
    DEFAULT_RLDS_READ_THREADS=4
    ;;
  *)
    # 默认回退
    DEFAULT_NPROC=1
    DEFAULT_BATCH=2
    DEFAULT_ACCUM=16
    DEFAULT_PROBE_BATCH=4
    ;;
esac

if [[ "${NPROC}" == "auto" ]]; then
  NPROC=${DEFAULT_NPROC}
fi

# 允许环境变量覆盖默认值
BATCH_SIZE=${BATCH_SIZE:-${DEFAULT_BATCH}}
GRAD_ACCUM=${GRAD_ACCUM:-${DEFAULT_ACCUM}}
PROBE_BATCH_SIZE=${PROBE_BATCH_SIZE:-${DEFAULT_PROBE_BATCH}}

# ================= 4. 智能续训逻辑 (支持从头训练) =================
# 只有当显式指定了 RESUME_ADAPTER 环境变量时，才启用续训
# 否则默认从头训练 (Fresh Train)

RESUME_ARGS=""
if [[ -n "${RESUME_ADAPTER:-}" ]] && [[ -d "${RESUME_ADAPTER}" ]]; then
  echo "[info] Resuming from: ${RESUME_ADAPTER}"
  
  # 自动计算 Resume Step
  RESUME_STEP=$("${OPENVLA_PY}" - <<'PY'
import os, torch
p = os.environ['RESUME_ADAPTER']
s = os.path.join(p, 'trainer_state.pt')
if os.path.exists(s):
    d = torch.load(s, map_location='cpu')
    print(int(d.get('global_step', 0)))
else:
    print(0)
PY
  )
  RESUME_ARGS="--resume_adapter_dir ${RESUME_ADAPTER} --resume_global_step ${RESUME_STEP}"
else
  echo "[info] No RESUME_ADAPTER specified or found. Starting FRESH training."
  RESUME_ARGS=""
fi

echo "=================================================="
echo "Starting Training on ${NPROC} GPUs (${SERVER_PROFILE})"
echo "Batch Size: ${BATCH_SIZE} | Accum: ${GRAD_ACCUM} | Total BS: $(( NPROC * BATCH_SIZE * GRAD_ACCUM ))"
echo "Config: ${CFG_PATH}"
echo "=================================================="

# ================= 5. 启动命令 =================
"${OPENVLA_TORCHRUN}" --standalone --nnodes 1 --nproc_per_node ${NPROC} vla-scripts/finetune.py \
  --config ${CFG_PATH} \
  --learning_rate 2e-4 \
  --batch_size ${BATCH_SIZE} \
  --grad_accumulation_steps ${GRAD_ACCUM} \
  --probe_batch_size ${PROBE_BATCH_SIZE} \
  --thermostat_update_interval ${DEFAULT_THERMO_UPDATE} \
  --thermostat_warmup_steps ${DEFAULT_THERMO_WARMUP} \
  --rlds_frame_parallel_calls ${DEFAULT_RLDS_FRAME_CALLS} \
  --rlds_traj_transform_threads ${DEFAULT_RLDS_TRAJ_THREADS} \
  --rlds_traj_read_threads ${DEFAULT_RLDS_READ_THREADS} \
  --max_steps ${TARGET_STEPS} \
  --save_steps ${SAVE_STEPS} \
  --enable_periodic_eval True \
  --eval_every_steps ${EVAL_EVERY} \
  --eval_num_trials_per_task 1 \
  --early_stopping_enabled True \
  --early_stopping_patience ${PATIENCE} \
  --early_stopping_min_delta 0.1 \
  ${RESUME_ARGS}