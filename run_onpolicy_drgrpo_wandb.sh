#!/usr/bin/env bash
set -euo pipefail
set -x

# ====== Environment Optimization ======
export HF_ENDPOINT=https://hf-mirror.com
export no_proxy="127.0.0.1,localhost"
export NO_PROXY="127.0.0.1,localhost"
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1

# Limit CPU threads to prevent Ray Worker conflicts
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

# Force vLLM to clean memory fragments
export VLLM_TORCH_PROFILER_DIR=/dev/null

# Ray memory optimization
export RAY_OBJECT_STORE_MAX_MEMORY=$(( $(free -b | grep Mem | awk '{print $2}') * 7 / 10 ))
export RAY_NUM_CPUS=32
export RAY_LOG_LEVEL=debug
export RAY_DISABLE_MEMORY_MONITOR=1

# Network optimization
export TCP_KEEPALIVE_TIME=60
export TCP_KEEPALIVE_INTVL=10
export TCP_KEEPALIVE_PROBES=3

# Ray connection timeout settings
export RAY_RPC_SERVER_CALL_TIMEOUT_MS=60000
export RAY_GRPC_SERVER_MAX_CONCURRENT_STREAMS=1000

unset VLLM_ATTENTION_BACKEND
eval "$(conda shell.bash hook)"
CONDA_ENV=${CONDA_ENV:-env_name}
conda activate "$CONDA_ENV"

# System status pre-check
echo "=== System Status Check ==="
echo "GPU status:"
nvidia-smi | grep -A 10 "Processes:" || echo "No GPU processes running"
echo "\nMemory usage:"
free -h
echo "\nShared memory:"
df -h /dev/shm
echo "\nSystem load:"
top -b -n 1 | head -n 20
echo "\n=== Check Complete ==="

# Increase file descriptor limit
ulimit -n 65536 2>/dev/null || echo "Warning: Failed to increase file descriptor limit"
ulimit -u 65536 2>/dev/null || echo "Warning: Failed to increase user process limit"

# Clean up
ray stop --force || true
rm -rf /dev/shm/ray/* || true

cd ./

# ====== GPU Configuration ======
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7

# ====== Data & Model ======
TRAIN_FILES=${TRAIN_FILES:-./data/train.with_bv_clusters.parquet}
VAL_FILES=${VAL_FILES:-./data/val.parquet}
MODEL_PATH=${MODEL_PATH:-./models/model_name}

# ====== Core Parameters ======
TP=2
GPU_MEM_UTIL=0.70
ROLLOUT_N=8
TEMP=1.0

# Batch Size
TRAIN_BSZ=16
PPO_MINI=16
PPO_MICRO_PER_GPU=1
LOGPROB_MICRO_PER_GPU=1

# Validation Batch
VAL_BSZ=16

# Length Settings
MAX_PROMPT_LEN=4096
MAX_RESP_LEN=4096

# Run PPO training with BV-Blend
python -m verl.trainer.main_ppo \
  --config-name=ppo_trainer \
  algorithm.adv_estimator=bv_blend \
  algorithm.bv_blend_K=1024 \
  algorithm.bv_blend_gamma=0.9 \
  algorithm.bv_blend_T=0.1 \
  algorithm.bv_blend_N0=8.0 \
  algorithm.bv_blend_V_prior=0.25 \
  algorithm.bv_blend_delta_N=1.0 \
  algorithm.bv_blend_delta=1e-8 \
  algorithm.advantage_normalization=False \
  \
  data.train_files=$TRAIN_FILES \
  data.val_files=$VAL_FILES \
  data.train_batch_size=$TRAIN_BSZ \
  data.val_batch_size=$VAL_BSZ \
  data.max_prompt_length=$MAX_PROMPT_LEN \
  data.max_response_length=$MAX_RESP_LEN \
  \
  actor_rollout_ref.model.path=$MODEL_PATH \
  actor_rollout_ref.actor.optim.lr=5e-7 \
  actor_rollout_ref.actor.use_kl_loss=True \
  actor_rollout_ref.actor.kl_loss_coef=0.01 \
  actor_rollout_ref.actor.entropy_coeff=0.01 \
  actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$PPO_MICRO_PER_GPU \
  actor_rollout_ref.rollout.tensor_model_parallel_size=$TP \
  actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_MEM_UTIL \
  actor_rollout_ref.rollout.n=$ROLLOUT_N \
  actor_rollout_ref.rollout.temperature=$TEMP \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$LOGPROB_MICRO_PER_GPU \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$LOGPROB_MICRO_PER_GPU \
  \
  'trainer.logger=["console","wandb"]'
