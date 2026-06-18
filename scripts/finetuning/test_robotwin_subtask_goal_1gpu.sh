#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.."

: "${HALO_MODEL_DIR:=./downloads/pretrained_models}"
: "${HALO_CKPT_DIR:=./downloads/my_checkpoints}"
: "${HALO_OUTPUT_DIR:=./outputs}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

NNODES=1
NODE_RANK=0
GPUS_PER_NODE=1
MASTER_HOST="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-29501}"

RUN_NAME="${RUN_NAME:-robotwin_subtask_goal_1gpu_test}"
TOTAL_STEPS="${TOTAL_STEPS:-20}"
LOG_EVERY="${LOG_EVERY:-1}"
SAVE_EVERY="${SAVE_EVERY:-1000000}"
NUM_WORKERS="${NUM_WORKERS:-1}"

torchrun \
  --nnodes="${NNODES}" \
  --node_rank="${NODE_RANK}" \
  --nproc_per_node="${GPUS_PER_NODE}" \
  --master_addr="${MASTER_HOST}" \
  --master_port="${MASTER_PORT}" \
  train/pretrain_unified_navit.py \
  --ckpt_path "${HALO_CKPT_DIR}/halo_pt_weight" \
  --model_path "${HALO_MODEL_DIR}/BAGEL-7B-MoT" \
  --llm_path "${HALO_MODEL_DIR}/Qwen_1.5B_model" \
  --vit_path "${HALO_MODEL_DIR}/siglip-so400m-14-980-flash-attn2-navit" \
  --vae_path "${HALO_MODEL_DIR}/flux/vae/ae.safetensors" \
  --layer_module Qwen2MoTDecoderLayer \
  --max_latent_size 64 \
  --dataset_config_file ./data/configs/robotwin_emcot_recaptioned_1gpu_test.yaml \
  --num_workers "${NUM_WORKERS}" \
  --prefetch_factor 2 \
  --max_num_tokens_per_sample 24576 \
  --max_num_tokens 24576 \
  --prefer_buffer_before 12288 \
  --max_buffer_size 8 \
  --visual_gen True \
  --visual_und True \
  --action_gen True \
  --results_dir "${HALO_OUTPUT_DIR}/tests/${RUN_NAME}" \
  --log_dir "${HALO_OUTPUT_DIR}/tests/${RUN_NAME}/log" \
  --checkpoint_dir "${HALO_OUTPUT_DIR}/tests/${RUN_NAME}/ckpt" \
  --wandb_project "HALO_test" \
  --wandb_name "${RUN_NAME}" \
  --wandb_runid "1" \
  --wandb_offline True \
  --auto_resume False \
  --resume_model_only True \
  --finetune_from_ema True \
  --finetune_from_pretrained True \
  --log_every "${LOG_EVERY}" \
  --save_every "${SAVE_EVERY}" \
  --total_steps "${TOTAL_STEPS}" \
  --expected_num_tokens 24576 \
  --use_flex False \
  --sharding_strategy FULL_SHARD \
  --num_shard 1 \
  --num_replicate 1 \
  --lr 5e-5 \
  --warmup_steps 10
