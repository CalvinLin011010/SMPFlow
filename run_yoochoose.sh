#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
cd "$ROOT_DIR"

PYTHON=${PYTHON:-python3}
GPU=${GPU:-0}
SEED=${SEED:-3407}
EPOCHS=${EPOCHS:-800}
OUTPUT_DIR=${OUTPUT_DIR:-outputs/yoochoose_seed${SEED}}

exec env CUDA_VISIBLE_DEVICES="$GPU" "$PYTHON" SMPFlow.py \
    --model SMPFlow-YooChoose \
    --data yoochoose \
    --epoch "$EPOCHS" \
    --random_seed "$SEED" \
    --batch_size 256 \
    --eval_batch_size 100 \
    --hidden_size 64 \
    --device 0 \
    --dropout_rate 0.1 \
    --p 0.1 \
    --lr 0.00007 \
    --sigma 0.30 \
    --z 3 \
    --eps_train 0.00001 \
    --eps_test 0.0001 \
    --rtol 0.001 \
    --atol 0.0001 \
    --diffuser_type mlp1 \
    --num_head 1 \
    --InfoNCE False \
    --alpha 0.9 \
    --temperature 0.1 \
    --l2_decay 0.00000001 \
    --optimizer adamw \
    --padding_value 9514 \
    --early_stop True \
    --early_stop_patience 300 \
    --early_stop_metric HR@20 \
    --early_stop_min_delta 0.0 \
    --sampler heun \
    --sampler_steps 20 \
    --freq_source attn \
    --time_sampler beta \
    --time_beta_alpha 2.0 \
    --time_beta_beta 5.0 \
    --time_logit_mean -1.0 \
    --time_logit_std 1.0 \
    --flow_detach_prior True \
    --flow_prior_mse_weight 0.05 \
    --flow_prior_rank_weight 0.10 \
    --flow_prior_noise_scale 0.0 \
    --flow_eval_prior_noise_scale 0.0 \
    --flow_k_candidates 4 \
    --flow_k_scale 0.08 \
    --flow_k_include_base True \
    --flow_k_train_strategy softmin \
    --flow_k_softmin_temperature 0.10 \
    --flow_k_aggregate logsumexp \
    --flow_k_div_weight 0.003 \
    --loss_log_interval 1 \
    --logdir "$OUTPUT_DIR" \
    --save_checkpoint True \
    --save_best_metrics HR@5,HR@10,HR@20,HR@50 \
    --save_interval 40 \
    --mask_padding True
