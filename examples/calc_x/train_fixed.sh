#!/bin/bash

set -e

export N_GPUS=2
export BASE_MODEL=Qwen/Qwen2.5-1.5B-Instruct
export DATA_DIR=data
export ROLLOUT_TP_SIZE=1
export EXPERIMENT_NAME=calc_x
export PROJECT_NAME=AgentLightning

# Set environment variable to prevent duplicate registration
export TRANSFORMERS_VERBOSITY=error

echo "Starting training script..."

# Find and backup the problematic vLLM file
VLLM_OVIS_FILE="/home/bk478/miniconda3/envs/mslight/lib/python3.11/site-packages/vllm/transformers_utils/configs/ovis.py"
BACKUP_FILE="${VLLM_OVIS_FILE}.backup"

if [ -f "$VLLM_OVIS_FILE" ]; then
    echo "Found vLLM ovis.py file, creating backup and patching..."
    cp "$VLLM_OVIS_FILE" "$BACKUP_FILE"
    
    # Comment out the problematic registration line
    sed -i 's/AutoConfig\.register("aimv2", AIMv2Config)/# AutoConfig.register("aimv2", AIMv2Config) # Commented out to fix duplicate registration/' "$VLLM_OVIS_FILE"
    echo "Patched vLLM ovis.py file"
fi

# Now run the main training command directly
python -m agentlightning.verl \
    algorithm.adv_estimator=grpo \
    data.train_files=${DATA_DIR}/train.parquet \
    data.val_files=${DATA_DIR}/test.parquet \
    actor_rollout_ref.rollout.tensor_model_parallel_size=$ROLLOUT_TP_SIZE \
    trainer.n_gpus_per_node=${N_GPUS} \
    data.train_batch_size=32 \
    actor_rollout_ref.rollout.n=4 \
    actor_rollout_ref.actor.ppo_mini_batch_size=32 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=4 \
    actor_rollout_ref.rollout.multi_turn.format=hermes \
    actor_rollout_ref.model.path=${BASE_MODEL} \
    data.max_prompt_length=4096 \
    data.max_response_length=2048 \
    data.truncation=error \
    trainer.val_before_train=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.000 \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.clip_ratio_low=0.2 \
    actor_rollout_ref.actor.clip_ratio_high=0.3 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.8 \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger=[console,wandb] \
    trainer.project_name=${PROJECT_NAME} \
    trainer.experiment_name=${EXPERIMENT_NAME} \
    trainer.nnodes=1 \
    trainer.save_freq=256 \
    trainer.test_freq=32 \
    trainer.total_epochs=2

# Restore the backup after training completes
if [ -f "$BACKUP_FILE" ]; then
    echo "Restoring vLLM ovis.py file from backup..."
    mv "$BACKUP_FILE" "$VLLM_OVIS_FILE"
fi
